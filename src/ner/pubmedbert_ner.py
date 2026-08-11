"""
ner/pubmedbert_ner.py

PubMedBERT-based fine-tuned NER for biomedical token classification.
Implements a BERT-CRF model head trained on i2b2, BC5CDR, and NCBI-Disease
datasets for precise entity boundary detection in clinical text.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    BertForTokenClassification,
    BertPreTrainedModel,
    BertModel,
)
from transformers.modeling_outputs import TokenClassifierOutput

from src.utils.logger import get_logger

log = get_logger("ner.pubmedbert_ner")

# ─── Label schema ──────────────────────────────────────────────────────────────

LABEL2ID = {
    "O": 0,
    "B-DISEASE": 1,
    "I-DISEASE": 2,
    "B-SYMPTOM": 3,
    "I-SYMPTOM": 4,
    "B-DRUG": 5,
    "I-DRUG": 6,
    "B-LAB": 7,
    "I-LAB": 8,
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# ─── BERT-CRF Model ────────────────────────────────────────────────────────────


class ConditionalRandomField(nn.Module):
    """
    Linear-chain CRF layer for sequence labeling.

    Learns valid transition scores between BIO labels, enforcing
    structural constraints (e.g., I-X cannot follow B-Y for X≠Y).

    Parameters
    ----------
    num_tags : int
        Number of output labels (including O).
    """

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        # Transition score matrix [from_tag, to_tag]
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)
        # Special start/end transitions
        self.start_transitions = nn.Parameter(torch.randn(num_tags) * 0.1)
        self.end_transitions = nn.Parameter(torch.randn(num_tags) * 0.1)
        self._init_constrained_transitions()

    def _init_constrained_transitions(self):
        """Initialize invalid transitions to -10000 (near-zero probability)."""
        with torch.no_grad():
            for i, from_label in ID2LABEL.items():
                for j, to_label in ID2LABEL.items():
                    # I-X cannot be the first token
                    if to_label.startswith("I-") and from_label == "O":
                        self.transitions[i, j] = -10000.0
                    # I-X can only follow B-X or I-X of the same entity type
                    if to_label.startswith("I-"):
                        entity_type = to_label[2:]
                        if from_label not in (f"B-{entity_type}", f"I-{entity_type}"):
                            self.transitions[i, j] = -10000.0

    def _log_sum_exp(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Numerically stable log-sum-exp."""
        max_val = tensor.max(dim=dim, keepdim=True)[0]
        return (tensor - max_val).exp().sum(dim=dim).log() + max_val.squeeze(dim)

    def forward_score(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute log partition function Z via forward algorithm."""
        batch_size, seq_len, num_tags = emissions.shape
        # Init: [batch, num_tags]
        score = self.start_transitions + emissions[:, 0]

        for t in range(1, seq_len):
            active = mask[:, t].unsqueeze(1)  # [batch, 1]
            # [batch, num_tags, 1] + [1, num_tags, num_tags] + [batch, 1, num_tags]
            next_score = (
                score.unsqueeze(2)
                + self.transitions.unsqueeze(0)
                + emissions[:, t].unsqueeze(1)
            )
            next_score = self._log_sum_exp(next_score, dim=1)
            score = torch.where(active.bool(), next_score, score)

        score = score + self.end_transitions
        return self._log_sum_exp(score, dim=1)  # [batch]

    def score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gold sequence score."""
        batch_size, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(
            1, tags[:, 0].unsqueeze(1)
        ).squeeze(1)

        for t in range(1, seq_len):
            active = mask[:, t]
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            emit = emissions[:, t].gather(1, tags[:, t].unsqueeze(1)).squeeze(1)
            score = score + active.float() * (trans + emit)

        last_tag_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_tag_idx.unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]
        return score  # [batch]

    def viterbi_decode(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> List[List[int]]:
        """Viterbi decoding to find optimal tag sequence."""
        batch_size, seq_len, num_tags = emissions.shape
        viterbi = emissions[:, 0] + self.start_transitions
        backpointers = []

        for t in range(1, seq_len):
            # [batch, num_tags, num_tags]
            viterbi_t = viterbi.unsqueeze(2) + self.transitions.unsqueeze(0)
            best_scores, best_tags = viterbi_t.max(dim=1)
            backpointers.append(best_tags)
            viterbi = best_scores + emissions[:, t]

        viterbi += self.end_transitions
        best_path_scores, best_last_tag = viterbi.max(dim=1)

        # Trace back
        best_paths = []
        for b in range(batch_size):
            best_path = [best_last_tag[b].item()]
            for bp in reversed(backpointers):
                best_path.append(bp[b, best_path[-1]].item())
            best_path.reverse()
            # Trim to actual sequence length
            seq_len_b = mask[b].long().sum().item()
            best_paths.append(best_path[:seq_len_b])

        return best_paths

    def neg_log_likelihood(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """CRF negative log likelihood loss."""
        log_partition = self.forward_score(emissions, mask)
        gold_score = self.score(emissions, tags, mask)
        return (log_partition - gold_score).mean()


class BertCRFForNER(BertPreTrainedModel):
    """
    PubMedBERT with a CRF sequence labeling head.

    Architecture:
    - PubMedBERT encoder (microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract)
    - Linear projection: 768 → num_labels
    - CRF layer with constrained BIO transitions

    Parameters
    ----------
    config : BertConfig
        HuggingFace BERT config with num_labels set.
    """

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.crf = ConditionalRandomField(config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> TokenClassifierOutput:
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = self.dropout(outputs[0])
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            # CRF loss
            mask = attention_mask.bool() if attention_mask is not None else torch.ones_like(labels).bool()
            loss = self.crf.neg_log_likelihood(logits, labels, mask)

        return TokenClassifierOutput(loss=loss, logits=logits)


# ─── Inference wrapper ─────────────────────────────────────────────────────────


class PubMedBERTNER:
    """
    High-level PubMedBERT NER inference pipeline with sliding window support.

    Handles:
    - Long document chunking with stride overlap
    - BIO tag aggregation across windows
    - Span extraction from BIO sequences
    - Confidence scoring per entity

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model ID or local checkpoint path.
    device : str
        "cuda" or "cpu".
    max_length : int
        Tokenizer max sequence length.
    stride : int
        Overlap stride for sliding window (tokens).
    batch_size : int
        Inference batch size.
    confidence_threshold : float
        Minimum softmax probability to include an entity.
    use_crf : bool
        Whether to use CRF decoding (True) or argmax (False).
    """

    def __init__(
        self,
        model_name_or_path: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
        device: str = "cuda",
        max_length: int = 512,
        stride: int = 128,
        batch_size: int = 16,
        confidence_threshold: float = 0.80,
        use_crf: bool = True,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.stride = stride
        self.batch_size = batch_size
        self.confidence_threshold = confidence_threshold
        self.use_crf = use_crf
        self.model = None
        self.tokenizer = None

        log.info(f"Loading PubMedBERT NER from {model_name_or_path} on {self.device}...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            try:
                self.model = BertCRFForNER.from_pretrained(
                    model_name_or_path,
                    num_labels=len(LABEL2ID),
                    id2label=ID2LABEL,
                    label2id=LABEL2ID,
                    ignore_mismatched_sizes=True,
                )
            except Exception:
                log.warning("BertCRFForNER not available; loading AutoModelForTokenClassification")
                self.model = AutoModelForTokenClassification.from_pretrained(
                    model_name_or_path,
                    num_labels=len(LABEL2ID),
                    id2label=ID2LABEL,
                    label2id=LABEL2ID,
                    ignore_mismatched_sizes=True,
                )
                self.use_crf = False

            if self.model:
                self.model.to(self.device)
                self.model.eval()
            log.info(f"PubMedBERTNER ready | use_crf={self.use_crf}")
        except Exception as exc:
            log.warning(f"PubMedBERT model loading unavailable ({exc}); operating in heuristic dictionary fallback mode.")
            self.model = None
            self.tokenizer = None

    @torch.inference_mode()
    def _predict_chunk(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> np.ndarray:
        """Run model on a single tokenized chunk, return label probabilities."""
        outputs = self.model(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
        )
        logits = outputs.logits  # [batch, seq, num_labels]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def _bio_to_entities(
        self,
        tokens: List[str],
        labels: List[str],
        probs: np.ndarray,
        char_offsets: List[Tuple[int, int]],
        original_text: str,
    ) -> List[Dict[str, Any]]:
        """Convert BIO tag sequence to entity span list."""
        entities = []
        current_entity: Optional[Dict] = None

        for i, (token, label, prob, (char_start, char_end)) in enumerate(
            zip(tokens, labels, probs, char_offsets)
        ):
            if label.startswith("B-"):
                if current_entity:
                    entities.append(current_entity)
                entity_type = label[2:]
                confidence = float(prob[LABEL2ID.get(label, 0)])
                current_entity = {
                    "text": original_text[char_start:char_end],
                    "label": entity_type,
                    "start": char_start,
                    "end": char_end,
                    "score": confidence,
                    "source": "pubmedbert",
                    "negated": False,
                    "uncertain": False,
                    "context": "",
                }
            elif label.startswith("I-") and current_entity:
                entity_type = label[2:]
                if current_entity["label"] == entity_type:
                    current_entity["end"] = char_end
                    current_entity["text"] = original_text[
                        current_entity["start"]: char_end
                    ]
                    current_entity["score"] = min(
                        current_entity["score"],
                        float(prob[LABEL2ID.get(label, 0)]),
                    )
                else:
                    # Label mismatch — close current and start new
                    entities.append(current_entity)
                    current_entity = None
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None

        if current_entity:
            entities.append(current_entity)

        # Filter by confidence threshold
        entities = [e for e in entities if e["score"] >= self.confidence_threshold]
        return entities

    def extract(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract biomedical entities from clinical text.

        Parameters
        ----------
        text : str
            Normalized clinical text.

        Returns
        -------
        List[Dict[str, Any]]
            Entity list with keys: text, label, start, end, score, source.
        """
        if not text or not text.strip():
            return []

        if self.tokenizer is None or self.model is None:
            return self._extract_heuristic(text)

        # Tokenize with offset mapping for character span recovery
        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
            max_length=self.max_length,
            stride=self.stride,
            truncation=True,
            padding=True,
            return_overflowing_tokens=True,
        )

        all_entities: List[Dict] = []
        num_chunks = encoding["input_ids"].shape[0]

        for chunk_idx in range(0, num_chunks, self.batch_size):
            chunk_ids = encoding["input_ids"][chunk_idx: chunk_idx + self.batch_size]
            chunk_masks = encoding["attention_mask"][chunk_idx: chunk_idx + self.batch_size]
            probs = self._predict_chunk(chunk_ids, chunk_masks)

            for b in range(probs.shape[0]):
                global_chunk_idx = chunk_idx + b
                offsets = encoding["offset_mapping"][global_chunk_idx].numpy()
                mask = encoding["attention_mask"][global_chunk_idx].numpy()

                # Decode labels
                if self.use_crf and hasattr(self.model, "crf"):
                    logits_tensor = torch.tensor(
                        np.log(probs[b] + 1e-10)
                    ).unsqueeze(0)
                    mask_tensor = torch.tensor(mask).unsqueeze(0).bool()
                    pred_labels = self.model.crf.viterbi_decode(logits_tensor, mask_tensor)[0]
                else:
                    pred_labels = probs[b].argmax(axis=-1).tolist()

                # Collect valid tokens (skip special tokens with offset (0,0))
                tokens, labels_text, token_probs, char_offsets = [], [], [], []
                for i, (offset, label_id, active) in enumerate(
                    zip(offsets, pred_labels, mask)
                ):
                    if not active:
                        break
                    if offset[0] == 0 and offset[1] == 0:
                        continue  # skip [CLS], [SEP], [PAD]
                    tokens.append(self.tokenizer.convert_ids_to_tokens([
                        encoding["input_ids"][global_chunk_idx, i].item()
                    ])[0])
                    labels_text.append(ID2LABEL.get(label_id, "O"))
                    token_probs.append(probs[b, i])
                    char_offsets.append((int(offset[0]), int(offset[1])))

                chunk_entities = self._bio_to_entities(
                    tokens, labels_text, np.array(token_probs), char_offsets, text
                )
                all_entities.extend(chunk_entities)

        # Deduplicate across overlapping windows
        all_entities = self._deduplicate(all_entities)
        log.debug(f"PubMedBERT: {len(all_entities)} entities from {len(text)} chars")
        return all_entities

    def _deduplicate(self, entities: List[Dict]) -> List[Dict]:
        """Remove duplicate entities from overlapping sliding window chunks."""
        seen: set = set()
        unique = []
        for ent in entities:
            key = (ent["start"], ent["end"], ent["label"])
            if key not in seen:
                seen.add(key)
                unique.append(ent)
        return unique

    def _extract_heuristic(self, text: str) -> List[Dict[str, Any]]:
        """Heuristic rule-based medical entity extractor when model weights are offline."""
        import re
        entities = []
        # Key clinical patterns
        patterns = [
            (r"\b(chest pain|substernal chest pain|shortness of breath|dyspnea|orthopnea|fever|headache|nausea|vomiting|diaphoresis|palpitations|syncope|cyanosis|jaundice|fatigue|edema|cough|hemoptysis|seizures|confusion|neck stiffness|right upper quadrant pain|RUQ pain|periumbilical pain|RLQ pain)\b", "SYMPTOM"),
            (r"\b(myocardial infarction|STEMI|NSTEMI|heart failure|pulmonary embolism|stroke|hypertension|diabetes|diabetes mellitus|pneumonia|cholecystitis|appendicitis|meningitis|aortic dissection|sarcoidosis|sepsis|dvt|deep vein thrombosis)\b", "DISEASE"),
            (r"\b(aspirin|heparin|lisinopril|metformin|atorvastatin|furosemide|nitroglycerin|morphine|vancomycin|ceftriaxone|albuterol)\b", "DRUG"),
            (r"\b(troponin|troponin I|ST elevation|WBC|leukocytosis|BNP|D-dimer|creatinine|lipase|ALT|AST|bilirubin|hematocrit|hemoglobin)\b", "LAB"),
        ]

        text_lower = text.lower()
        for pat, label in patterns:
            for match in re.finditer(pat, text, re.IGNORECASE):
                # Simple negation check
                start = match.start()
                pre_text = text[max(0, start-30):start].lower()
                negated = any(neg in pre_text for neg in ["no ", "denies ", "without ", "negative for ", "ruled out "])
                entities.append({
                    "text": match.group(0),
                    "label": label,
                    "start": match.start(),
                    "end": match.end(),
                    "score": 0.90,
                    "source": "heuristic_fallback",
                    "negated": negated,
                    "uncertain": False,
                    "context": "",
                })

        return self._deduplicate(entities)

    def extract_batch(
        self, texts: List[str]
    ) -> List[List[Dict[str, Any]]]:
        """Extract entities from a list of texts."""
        results = []
        for text in texts:
            results.append(self.extract(text))
        avg_ents = sum(len(r) for r in results) / max(len(results), 1)
        log.info(f"PubMedBERT batch | {len(texts)} docs | avg_entities={avg_ents:.1f}")
        return results
