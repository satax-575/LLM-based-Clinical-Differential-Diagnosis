"""
Quick verification script for imports and pipeline logic.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

errors = []

# Test 1: src.api.schemas
try:
    from src.api.schemas import DiagnosisRequest, DiagnosisResponse
    req = DiagnosisRequest(clinical_text="Test case with chest pain.")
    assert req.mode == "cot"
    print("[OK] src.api.schemas")
except Exception as e:
    errors.append(f"[FAIL] src.api.schemas — {e}")

# Test 2: src.api.auth
try:
    from src.api.auth import APIKeyMiddleware
    print("[OK] src.api.auth")
except Exception as e:
    errors.append(f"[FAIL] src.api.auth — {e}")

# Test 3: src.api.metrics_exporter
try:
    from src.api.metrics_exporter import record_request, record_cache_hit, get_prometheus_output
    print("[OK] src.api.metrics_exporter")
except Exception as e:
    errors.append(f"[FAIL] src.api.metrics_exporter — {e}")

# Test 4: src.api.streaming
try:
    from src.api.streaming import stream_diagnosis
    print("[OK] src.api.streaming")
except Exception as e:
    errors.append(f"[FAIL] src.api.streaming — {e}")

# Test 5: src.api.cache
try:
    from src.api.cache import ResponseCache
    print("[OK] src.api.cache")
except Exception as e:
    errors.append(f"[FAIL] src.api.cache — {e}")

# Test 6: src.preprocessing.text_normalizer
try:
    from src.preprocessing.text_normalizer import TextNormalizer
    tn = TextNormalizer(expand_abbreviations=True)
    norm = tn.normalize("SOB and CP")
    assert "shortness of breath" in norm
    print("[OK] src.preprocessing.text_normalizer")
except Exception as e:
    errors.append(f"[FAIL] src.preprocessing.text_normalizer — {e}")

# Test 7: src.preprocessing.entity_structurer
try:
    from src.preprocessing.entity_structurer import EntityFuser
    ef = EntityFuser()
    fused = ef.fuse([{"text": "pain", "label": "B-SYMPTOM", "start": 0, "end": 4}], [])
    assert len(fused) == 1
    print("[OK] src.preprocessing.entity_structurer")
except Exception as e:
    errors.append(f"[FAIL] src.preprocessing.entity_structurer — {e}")

# Test 8: src.diagnosis.cot_reasoner
try:
    from src.diagnosis.cot_reasoner import CoTReasoner
    r = CoTReasoner()
    sample_out = 'Step 1: Pain.\n```json\n{"differential_diagnoses": [{"rank": 1, "diagnosis": "STEMI"}]}\n```'
    res = r.parse_response(sample_out)
    assert res["parse_success"] is True
    print("[OK] src.diagnosis.cot_reasoner")
except Exception as e:
    errors.append(f"[FAIL] src.diagnosis.cot_reasoner — {e}")

# Test 9: src.evaluation.metrics
try:
    from src.evaluation.metrics import top_k_accuracy, mean_reciprocal_rank
    acc = top_k_accuracy([["A", "B"]], ["A"], k=1)
    assert acc == 1.0
    print("[OK] src.evaluation.metrics")
except Exception as e:
    errors.append(f"[FAIL] src.evaluation.metrics — {e}")

# Test 10: src.evaluation.error_taxonomy
try:
    from src.evaluation.error_taxonomy import ErrorTaxonomyAnalyzer
    eta = ErrorTaxonomyAnalyzer()
    print("[OK] src.evaluation.error_taxonomy")
except Exception as e:
    errors.append(f"[FAIL] src.evaluation.error_taxonomy — {e}")

print()
if errors:
    for e in errors:
        print(f"  {e}")
    sys.exit(1)
else:
    print("All 10 validation checks passed successfully!")
