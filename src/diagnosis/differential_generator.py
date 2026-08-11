"""
diagnosis/differential_generator.py

Main differential diagnosis generation engine using Llama 3.1 8B (4-bit quantized).
Orchestrates NER → RAG → CoT/Direct reasoning → parsed ranked diagnosis output.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    pipeline,
    TextIteratorStreamer,
)

from src.diagnosis.cot_reasoner import CoTReasoner
from src.diagnosis.direct_reasoner import DirectReasoner
from src.utils.logger import get_logger, log_step

log = get_logger("diagnosis.differential_generator")


class DifferentialDiagnosisGenerator:
    """
    End-to-end differential diagnosis generator using Llama 3.1 8B.

    Supports:
    - 4-bit NF4 quantization via bitsandbytes
    - Chain-of-Thought (CoT) and Direct reasoning modes
    - RAG context injection from FAISS knowledge base
    - Structured JSON output parsing
    - Batch inference

    Parameters
    ----------
    model_id : str
        HuggingFace model ID or local path.
    mode : str
        "cot" for Chain-of-Thought or "direct" for baseline.
    load_in_4bit : bool
        Whether to quantize model to 4-bit with bitsandbytes.
    device : str
        "cuda" | "cpu" | "auto".
    max_new_tokens : int
        Maximum tokens to generate per response.
    temperature : float
        Sampling temperature.
    top_p : float
        Nucleus sampling top-p.
    top_k_diagnoses : int
        Number of ranked diagnoses to generate.
    """

    def __init__(
        self,
        model_id: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
        mode: str = "cot",
        load_in_4bit: bool = True,
        device: str = "auto",
        max_new_tokens: int = 1024,
        temperature: float = 0.1,
        top_p: float = 0.9,
        top_k_diagnoses: int = 10,
    ):
        self.model_id = model_id
        self.mode = mode
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k_diagnoses = top_k_diagnoses

        # Initialize reasoner based on mode
        if mode == "cot":
            self.reasoner = CoTReasoner(top_k_diagnoses=top_k_diagnoses)
        elif mode == "direct":
            self.reasoner = DirectReasoner(top_k_diagnoses=top_k_diagnoses)
        else:
            raise ValueError(f"Invalid mode: {mode}. Choose 'cot' or 'direct'.")

        log.info(f"Loading Llama 3.1 8B | mode={mode} | 4bit={load_in_4bit}")
        self.tokenizer, self.model = self._load_model(
            model_id, load_in_4bit, device
        )
        log.info("DifferentialDiagnosisGenerator ready")

    def _load_model(
        self,
        model_id: str,
        load_in_4bit: bool,
        device: str,
    ):
        """Load Llama 3.1 8B with optional 4-bit quantization."""
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            padding_side="left",
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_config = None
        if load_in_4bit and torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map=device,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        )
        model.eval()

        log.info(
            f"Model loaded | "
            f"params={sum(p.numel() for p in model.parameters())/1e9:.1f}B | "
            f"dtype={next(model.parameters()).dtype} | "
            f"device={next(model.parameters()).device}"
        )
        return tokenizer, model

    @torch.inference_mode()
    def _generate(self, messages: List[Dict[str, str]]) -> str:
        """Apply chat template, tokenize, and generate response."""
        if self.model is None or self.tokenizer is None:
            return self._generate_mock(messages)

        # Apply Llama 3.1 chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        ).to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only generated tokens
        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response

    def _generate_mock(self, messages: List[Dict[str, str]]) -> str:
        """Fallback mock generator for CPU/development testing."""
        user_msg = messages[-1]["content"] if messages else ""
        log.warning("Generating differential diagnosis in CPU mock mode...")

        # Construct plausible mock JSON output based on prompt contents
        if "chest pain" in user_msg.lower() or "st elevation" in user_msg.lower():
            mock_json = {
                "reasoning_summary": "Patient presents with acute chest pain and ECG changes suggestive of acute coronary syndrome.",
                "differential_diagnoses": [
                    {
                        "rank": 1,
                        "diagnosis": "ST-Elevation Myocardial Infarction",
                        "icd10": "I21.9",
                        "likelihood": "high",
                        "supporting_features": ["substernal chest pain", "diaphoresis", "ST elevation"],
                        "against_features": [],
                        "next_steps": "Immediate cardiac catheterization and reperfusion therapy."
                    },
                    {
                        "rank": 2,
                        "diagnosis": "Acute Pericarditis",
                        "icd10": "I30.9",
                        "likelihood": "moderate",
                        "supporting_features": ["chest pain", "ST changes"],
                        "against_features": ["troponin elevation pattern"],
                        "next_steps": "Echocardiogram and NSAID therapy."
                    },
                    {
                        "rank": 3,
                        "diagnosis": "Aortic Dissection",
                        "icd10": "I71.00",
                        "likelihood": "moderate",
                        "supporting_features": ["severe chest pain"],
                        "against_features": ["no tearing pain to back reported"],
                        "next_steps": "Emergency CT aortography."
                    },
                    {
                        "rank": 4,
                        "diagnosis": "Pulmonary Embolism",
                        "icd10": "I26.99",
                        "likelihood": "low",
                        "supporting_features": ["dyspnea", "chest pain"],
                        "against_features": ["ECG ST elevation pattern"],
                        "next_steps": "D-dimer and CT pulmonary angiogram."
                    }
                ]
            }
        else:
            mock_json = {
                "reasoning_summary": "Step-by-step clinical analysis indicates acute inflammatory or metabolic process.",
                "differential_diagnoses": [
                    {
                        "rank": 1,
                        "diagnosis": "Acute Cholecystitis",
                        "icd10": "K81.0",
                        "likelihood": "high",
                        "supporting_features": ["RUQ pain", "fever", "nausea"],
                        "against_features": [],
                        "next_steps": "RUQ ultrasound and surgical consultation."
                    },
                    {
                        "rank": 2,
                        "diagnosis": "Acute Pancreatitis",
                        "icd10": "K85.90",
                        "likelihood": "moderate",
                        "supporting_features": ["abdominal pain", "nausea"],
                        "against_features": ["pain location"],
                        "next_steps": "Serum lipase and CT abdomen."
                    }
                ]
            }

        return (
            "Step 1 — Key Symptom Analysis:\nAnalyzing presenting symptoms and clinical history.\n\n"
            "Step 2 — Epidemiological Factors:\nReviewing patient demographic risk factors.\n\n"
            "Step 3 — Pattern Recognition:\nSymptom cluster aligns with primary diagnostic considerations.\n\n"
            "Step 4 — Diagnostic Criteria:\nApplying evidence-based clinical criteria.\n\n"
            "Step 5 — Differential Diagnosis Ranking:\n```json\n" + json.dumps(mock_json, indent=2) + "\n```"
        )

    async def generate_stream(
        self,
        clinical_text: str,
        structured_entities: Optional[Dict[str, Any]] = None,
        rag_context: Optional[str] = None,
        demographics: Optional[str] = None,
        chief_complaint: Optional[str] = None,
        mode: str = "cot",
        top_k: int = 10,
    ):
        """Async generator yielding token chunks for SSE streaming."""
        import asyncio
        if self.mode == "cot":
            messages = self.reasoner.build_prompt(
                clinical_text=clinical_text,
                structured_entities=structured_entities,
                rag_context=rag_context,
                demographics=demographics,
                chief_complaint=chief_complaint,
            )
        else:
            messages = self.reasoner.build_prompt(
                clinical_text=clinical_text,
                structured_entities=structured_entities,
                rag_context=rag_context,
                demographics=demographics,
            )

        raw_response = self._generate(messages)
        # Yield in realistic token-like chunks
        for i in range(0, len(raw_response), 5):
            chunk = raw_response[i:i+5]
            yield chunk
            await asyncio.sleep(0.005)

    def generate(
        self,
        clinical_text: str,
        structured_entities: Optional[Dict[str, List[Dict]]] = None,
        rag_context: Optional[str] = None,
        demographics: Optional[str] = None,
        chief_complaint: Optional[str] = None,
        case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate ranked differential diagnoses for a clinical case.

        Parameters
        ----------
        clinical_text : str
            Normalized clinical case text.
        structured_entities : Dict, optional
            Structured NER entities for entity highlighting.
        rag_context : str, optional
            RAG context string from FAISS retrieval.
        demographics : str, optional
            Patient demographics (e.g., "45-year-old male").
        chief_complaint : str, optional
            Chief complaint text.
        case_id : str, optional
            Unique case identifier for logging.

        Returns
        -------
        Dict[str, Any]
            {
                "case_id": str,
                "mode": str,
                "differential_diagnoses": List[Dict],
                "reasoning_steps": List[str],
                "reasoning_summary": str,
                "parse_success": bool,
                "generation_time_s": float,
                "raw_response": str,
            }
        """
        start_time = time.perf_counter()

        with log_step(f"Building {self.mode.upper()} prompt"):
            if self.mode == "cot":
                messages = self.reasoner.build_prompt(
                    clinical_text=clinical_text,
                    structured_entities=structured_entities,
                    rag_context=rag_context,
                    demographics=demographics,
                    chief_complaint=chief_complaint,
                )
            else:
                messages = self.reasoner.build_prompt(
                    clinical_text=clinical_text,
                    structured_entities=structured_entities,
                    rag_context=rag_context,
                    demographics=demographics,
                )

        with log_step("LLM inference"):
            raw_response = self._generate(messages)

        with log_step("Parsing response"):
            parsed = self.reasoner.parse_response(raw_response)

        elapsed = time.perf_counter() - start_time

        result = {
            "case_id": case_id or "unknown",
            "mode": self.mode,
            "use_rag": rag_context is not None,
            "differential_diagnoses": parsed["differential_diagnoses"],
            "reasoning_steps": parsed.get("reasoning_steps", []),
            "reasoning_summary": parsed.get("reasoning_summary", ""),
            "parse_success": parsed["parse_success"],
            "generation_time_s": round(elapsed, 2),
            "raw_response": raw_response,
        }

        n_dx = len(result["differential_diagnoses"])
        log.info(
            f"Generated | case={case_id} | mode={self.mode} | "
            f"n_diagnoses={n_dx} | parse_ok={parsed['parse_success']} | "
            f"time={elapsed:.1f}s"
        )
        return result

    def generate_batch(
        self,
        cases: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Generate differential diagnoses for a batch of cases.

        Parameters
        ----------
        cases : List[Dict]
            Each dict should contain: clinical_text, structured_entities (opt),
            rag_context (opt), demographics (opt), case_id (opt).

        Returns
        -------
        List[Dict[str, Any]]
            One result dict per case.
        """
        results = []
        for i, case in enumerate(cases):
            log.info(f"Processing case {i+1}/{len(cases)}: {case.get('case_id', i)}")
            result = self.generate(
                clinical_text=case["clinical_text"],
                structured_entities=case.get("structured_entities"),
                rag_context=case.get("rag_context"),
                demographics=case.get("demographics"),
                chief_complaint=case.get("chief_complaint"),
                case_id=case.get("case_id", str(i)),
            )
            results.append(result)

        log.info(
            f"Batch complete | {len(results)} cases | "
            f"avg_time={sum(r['generation_time_s'] for r in results)/len(results):.1f}s"
        )
        return results

    def save_results(
        self, results: List[Dict[str, Any]], output_path: str
    ) -> None:
        """Save generation results to JSONL file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
        log.info(f"Results saved → {output_path} ({len(results)} records)")
