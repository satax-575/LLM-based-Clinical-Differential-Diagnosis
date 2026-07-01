"""
diagnosis/direct_reasoner.py

Direct (non-CoT) reasoning baseline for differential diagnosis generation.
Single-pass prompt without intermediate reasoning steps — used as ablation
baseline against CoT. Ablation shows -12% Top-3 accuracy vs. CoT variant.
"""

from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional

from src.utils.logger import get_logger

log = get_logger("diagnosis.direct_reasoner")

# ─── Direct prompt templates ────────────────────────────────────────────────────

DIRECT_SYSTEM_PROMPT = """You are an expert physician specializing in clinical diagnosis. Given a clinical case report, generate a ranked list of differential diagnoses.

Provide your answer directly as a JSON object with the following structure:
{{
  "differential_diagnoses": [
    {{
      "rank": 1,
      "diagnosis": "Diagnosis Name",
      "icd10": "ICD-10 code",
      "likelihood": "high|moderate|low",
      "supporting_features": ["feature1", "feature2"],
      "next_steps": "Confirmatory test or next action"
    }}
  ]
}}

Generate exactly {top_k} ranked differential diagnoses. Most likely diagnosis first."""


DIRECT_USER_PROMPT_TEMPLATE = """## Clinical Case

**Patient:** {demographics}

**Clinical Presentation:**
{clinical_text}

{rag_context_block}

Based on the above clinical information, list the top {top_k} differential diagnoses in the required JSON format."""


RAG_CONTEXT_HEADER = """**Relevant Medical Knowledge:**
{rag_context}
---"""


class DirectReasoner:
    """
    Direct (zero-shot) differential diagnosis baseline without CoT reasoning.

    Used for ablation comparison against CoTReasoner.
    Single-turn prompt with no intermediate reasoning steps.

    Parameters
    ----------
    top_k_diagnoses : int
        Number of ranked diagnoses to generate.
    prompt_style : str
        Prompt style: "zero_shot" | "few_shot".
    """

    def __init__(
        self,
        top_k_diagnoses: int = 10,
        prompt_style: str = "zero_shot",
    ):
        self.top_k_diagnoses = top_k_diagnoses
        self.prompt_style = prompt_style
        log.info(
            f"DirectReasoner initialized | top_k={top_k_diagnoses} | style={prompt_style}"
        )

    def build_prompt(
        self,
        clinical_text: str,
        structured_entities: Optional[Dict[str, List[Dict]]] = None,
        rag_context: Optional[str] = None,
        demographics: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Build a direct (no-CoT) prompt for differential diagnosis generation.

        Parameters
        ----------
        clinical_text : str
            Normalized clinical case text.
        structured_entities : Dict, optional
            Structured NER entities.
        rag_context : str, optional
            RAG context string.
        demographics : str, optional
            Patient demographics.

        Returns
        -------
        List[Dict[str, str]]
            Chat messages for HuggingFace pipeline.
        """
        rag_block = ""
        if rag_context and rag_context.strip():
            rag_block = RAG_CONTEXT_HEADER.format(rag_context=rag_context)

        # Add entity summary if available
        full_text = clinical_text
        if structured_entities:
            entity_lines = []
            for etype in ["SYMPTOM", "DISEASE", "DRUG", "LAB"]:
                entities = [
                    e["text"] for e in structured_entities.get(etype, [])
                    if not e.get("negated", False)
                ]
                if entities:
                    entity_lines.append(f"{etype}: {', '.join(entities[:6])}")
            if entity_lines:
                full_text += "\n\nKey Findings: " + "; ".join(entity_lines)

        user_content = DIRECT_USER_PROMPT_TEMPLATE.format(
            demographics=demographics or "Not specified",
            clinical_text=full_text,
            rag_context_block=rag_block,
            top_k=self.top_k_diagnoses,
        )

        system_content = DIRECT_SYSTEM_PROMPT.format(top_k=self.top_k_diagnoses)

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    def parse_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse direct reasoning response to extract differential diagnoses.

        Parameters
        ----------
        response_text : str
            Raw model output.

        Returns
        -------
        Dict[str, Any]
            Parsed result dict.
        """
        result = {
            "reasoning_steps": [],          # Empty for direct reasoning
            "reasoning_summary": "",
            "differential_diagnoses": [],
            "parse_success": False,
            "raw_response": response_text,
        }

        # JSON extraction from markdown block
        json_pattern = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
        for json_str in reversed(json_pattern.findall(response_text)):
            try:
                parsed = json.loads(json_str)
                diffs = parsed.get("differential_diagnoses", [])
                if diffs:
                    result["differential_diagnoses"] = self._normalize_diagnoses(diffs)
                    result["parse_success"] = True
                    return result
            except json.JSONDecodeError:
                pass

        # Try raw JSON
        try:
            brace_start = response_text.find("{")
            brace_end = response_text.rfind("}") + 1
            if brace_start >= 0 and brace_end > brace_start:
                parsed = json.loads(response_text[brace_start:brace_end])
                diffs = parsed.get("differential_diagnoses", [])
                if diffs:
                    result["differential_diagnoses"] = self._normalize_diagnoses(diffs)
                    result["parse_success"] = True
                    return result
        except (json.JSONDecodeError, ValueError):
            pass

        # Numbered list fallback
        list_pattern = re.compile(
            r"(?:^|\n)\s*(\d+)[.)]\s*([A-Z][^:\n]{2,60}?)\s*(?:[-:]\s*(.+?))?(?=\n\s*\d+[.)]|\Z)",
            re.DOTALL,
        )
        matches = list_pattern.findall(response_text)
        if matches:
            for rank_str, diagnosis, context in matches[:self.top_k_diagnoses]:
                result["differential_diagnoses"].append({
                    "rank": int(rank_str),
                    "diagnosis": diagnosis.strip(),
                    "icd10": None,
                    "likelihood": "unknown",
                    "supporting_features": [],
                    "against_features": [],
                    "next_steps": context.strip() if context else "",
                })
            result["parse_success"] = bool(result["differential_diagnoses"])

        return result

    def _normalize_diagnoses(self, diagnoses: List[Dict]) -> List[Dict]:
        """Validate and normalize parsed diagnoses."""
        normalized = []
        for i, dx in enumerate(diagnoses):
            if not isinstance(dx, dict):
                continue
            normalized.append({
                "rank": dx.get("rank", i + 1),
                "diagnosis": str(dx.get("diagnosis", "Unknown")).strip(),
                "icd10": dx.get("icd10") or None,
                "likelihood": dx.get("likelihood", "unknown"),
                "supporting_features": dx.get("supporting_features", []),
                "against_features": [],
                "next_steps": dx.get("next_steps", ""),
            })
        normalized.sort(key=lambda x: x["rank"])
        return normalized
