"""
api/streaming.py

Server-Sent Events (SSE) token streaming handler for real-time differential
diagnosis generation and clinical reasoning output visualization.
"""

from __future__ import annotations

import json
import asyncio
import time
from typing import AsyncGenerator, Dict, Any, List, Optional
from src.utils.logger import get_logger

log = get_logger("api.streaming")


async def stream_diagnosis(
    generator: Any,
    clinical_text: str,
    structured_entities: Optional[Dict[str, Any]] = None,
    rag_context: Optional[str] = None,
    demographics: Optional[str] = None,
    chief_complaint: Optional[str] = None,
    case_id: Optional[str] = None,
    mode: str = "cot",
    top_k: int = 10,
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields SSE event lines for real-time token streaming.

    Yields SSE formatted string: "data: {json_payload}\n\n"
    """
    start_time = time.perf_counter()
    full_response_text = ""

    log.info(f"Starting SSE token stream | case_id={case_id} | mode={mode}")

    # Emit initial event: metadata & setup
    init_payload = {
        "event": "start",
        "case_id": case_id or "unknown",
        "mode": mode,
        "use_rag": rag_context is not None,
    }
    yield f"data: {json.dumps(init_payload)}\n\n"

    try:
        # Check if generator has stream generator method
        if hasattr(generator, "generate_stream"):
            async for token in generator.generate_stream(
                clinical_text=clinical_text,
                structured_entities=structured_entities,
                rag_context=rag_context,
                demographics=demographics,
                chief_complaint=chief_complaint,
                mode=mode,
                top_k=top_k,
            ):
                full_response_text += token
                event_payload = {
                    "event": "token",
                    "token": token,
                    "done": False,
                }
                yield f"data: {json.dumps(event_payload)}\n\n"
                await asyncio.sleep(0.001)
        else:
            # Fallback: full generation with simulated token chunking
            log.warning("Generator does not support native streaming; simulating token stream.")
            result = generator.generate(
                clinical_text=clinical_text,
                structured_entities=structured_entities,
                rag_context=rag_context,
                demographics=demographics,
                chief_complaint=chief_complaint,
                case_id=case_id,
            )
            raw = result.get("raw_response", "")
            # Chunk into pseudo-tokens
            chunks = [raw[i:i+4] for i in range(0, len(raw), 4)]
            for chunk in chunks:
                full_response_text += chunk
                event_payload = {
                    "event": "token",
                    "token": chunk,
                    "done": False,
                }
                yield f"data: {json.dumps(event_payload)}\n\n"
                await asyncio.sleep(0.01)

        # Parse accumulated response
        reasoner = generator.reasoner
        parsed = reasoner.parse_response(full_response_text)
        elapsed = time.perf_counter() - start_time

        final_payload = {
            "event": "complete",
            "token": "",
            "done": True,
            "case_id": case_id or "unknown",
            "mode": mode,
            "differential_diagnoses": parsed["differential_diagnoses"],
            "reasoning_steps": parsed.get("reasoning_steps", []),
            "reasoning_summary": parsed.get("reasoning_summary", ""),
            "parse_success": parsed["parse_success"],
            "latency_ms": round(elapsed * 1000, 2),
        }
        yield f"data: {json.dumps(final_payload)}\n\n"
        log.info(f"SSE token stream complete | latency={elapsed:.2f}s")

    except Exception as exc:
        log.error(f"Error during SSE token stream: {exc}")
        error_payload = {
            "event": "error",
            "error": str(exc),
            "done": True,
        }
        yield f"data: {json.dumps(error_payload)}\n\n"
