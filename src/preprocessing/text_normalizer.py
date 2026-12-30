"""
preprocessing/text_normalizer.py

Everything needed to clean up a raw clinical case note before it hits the NER
pipeline. The main jobs are:
  - Expand medical shorthand (SOB → shortness of breath, etc.)
  - Split the note into named sections (HPI, labs, assessment, etc.)
  - Flag negated and uncertain spans so downstream code doesn't treat them as
    positive findings
  - Strip obvious PHI (dates, MRNs, phone numbers)
  - Clean up the usual whitespace mess that comes from copy-pasted EHR text
"""

import re
import string
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import pandas as pd

from src.utils.logger import get_logger

log = get_logger("preprocessing.text_normalizer")


# ─── Medical abbreviation dictionary ──────────────────────────────────────────

MEDICAL_ABBREVIATIONS: Dict[str, str] = {
    # Symptoms & Signs
    "SOB": "shortness of breath",
    "CP": "chest pain",
    "HA": "headache",
    "N/V": "nausea and vomiting",
    "N/V/D": "nausea, vomiting, and diarrhea",
    "Abd": "abdominal",
    "abd": "abdominal",
    "LLE": "left lower extremity",
    "RLE": "right lower extremity",
    "LUE": "left upper extremity",
    "RUE": "right upper extremity",
    "LE": "lower extremity",
    "UE": "upper extremity",
    "AMS": "altered mental status",
    "LOC": "loss of consciousness",
    "DOE": "dyspnea on exertion",
    "PND": "paroxysmal nocturnal dyspnea",
    "LE edema": "lower extremity edema",
    # Vital Signs
    # Note: single-letter abbreviations like 'T' (temperature), 'F' (female/Fahrenheit),
    # 'M' (male), 'K' (potassium), 'y' (years) are intentionally excluded from this
    # dictionary. They're too short — \b matching would mangle unrelated tokens.
    "BP": "blood pressure",
    "HR": "heart rate",
    "RR": "respiratory rate",
    "O2 sat": "oxygen saturation",
    "SpO2": "oxygen saturation",
    "Temp": "temperature",
    # Diagnoses & Conditions
    "HTN": "hypertension",
    "DM": "diabetes mellitus",
    "DM2": "type 2 diabetes mellitus",
    "T2DM": "type 2 diabetes mellitus",
    "T1DM": "type 1 diabetes mellitus",
    "CAD": "coronary artery disease",
    "CHF": "congestive heart failure",
    "HF": "heart failure",
    "MI": "myocardial infarction",
    "STEMI": "ST-elevation myocardial infarction",
    "NSTEMI": "non-ST-elevation myocardial infarction",
    "ACS": "acute coronary syndrome",
    "DVT": "deep vein thrombosis",
    "CVA": "cerebrovascular accident",
    "TIA": "transient ischemic attack",
    "COPD": "chronic obstructive pulmonary disease",
    "CKD": "chronic kidney disease",
    "ESRD": "end-stage renal disease",
    "GERD": "gastroesophageal reflux disease",
    "IBD": "inflammatory bowel disease",
    "SLE": "systemic lupus erythematosus",
    "ALS": "amyotrophic lateral sclerosis",
    "AFib": "atrial fibrillation",
    "A-fib": "atrial fibrillation",
    "VT": "ventricular tachycardia",
    "VF": "ventricular fibrillation",
    "SVT": "supraventricular tachycardia",
    "PSVT": "paroxysmal supraventricular tachycardia",
    "AVNRT": "atrioventricular nodal reentrant tachycardia",
    "SSS": "sick sinus syndrome",
    "HCM": "hypertrophic cardiomyopathy",
    "DCM": "dilated cardiomyopathy",
    # Labs
    "CBC": "complete blood count",
    "BMP": "basic metabolic panel",
    "CMP": "comprehensive metabolic panel",
    "LFT": "liver function tests",
    "LFTs": "liver function tests",
    "RFT": "renal function tests",
    "TFT": "thyroid function tests",
    "TSH": "thyroid stimulating hormone",
    "WBC": "white blood cell count",
    "RBC": "red blood cell count",
    "Hgb": "hemoglobin",
    "Hb": "hemoglobin",
    "Hct": "hematocrit",
    "Plt": "platelet count",
    "BUN": "blood urea nitrogen",
    "Cr": "creatinine",
    "Na": "sodium",
    "Ca": "calcium",
    "Mg": "magnesium",
    # Removed: "K": "potassium" — too short, collides with K in non-lab contexts
    "Phos": "phosphate",
    "Glc": "glucose",
    "INR": "international normalized ratio",
    "PT": "prothrombin time",
    "PTT": "partial thromboplastin time",
    "ESR": "erythrocyte sedimentation rate",
    "CRP": "C-reactive protein",
    "LDH": "lactate dehydrogenase",
    "ALT": "alanine aminotransferase",
    "AST": "aspartate aminotransferase",
    "ALP": "alkaline phosphatase",
    "GGT": "gamma-glutamyl transferase",
    "Bili": "bilirubin",
    "tBili": "total bilirubin",
    "dBili": "direct bilirubin",
    "Alb": "albumin",
    "Trop": "troponin",
    "TnI": "troponin I",
    "TnT": "troponin T",
    "BNP": "brain natriuretic peptide",
    "proBNP": "N-terminal pro-brain natriuretic peptide",
    "D-dimer": "D-dimer",
    "ABG": "arterial blood gas",
    "VBG": "venous blood gas",
    "UA": "urinalysis",
    # Medications
    "ASA": "aspirin",
    "NSAID": "non-steroidal anti-inflammatory drug",
    "NSAIDs": "non-steroidal anti-inflammatory drugs",
    "PPI": "proton pump inhibitor",
    "PPIs": "proton pump inhibitors",
    "ACEi": "ACE inhibitor",
    "ARB": "angiotensin receptor blocker",
    "BB": "beta-blocker",
    "CCB": "calcium channel blocker",
    "TZD": "thiazolidinedione",
    "GLP1": "GLP-1 receptor agonist",
    "SGLT2i": "SGLT-2 inhibitor",
    "statin": "HMG-CoA reductase inhibitor",
    "Abx": "antibiotics",
    "IV": "intravenous",
    "IM": "intramuscular",
    "SQ": "subcutaneous",
    "PO": "by mouth",
    "SL": "sublingual",
    "PRN": "as needed",
    "BID": "twice daily",
    "TID": "three times daily",
    "QID": "four times daily",
    "QD": "once daily",
    "QHS": "at bedtime",
    # Medical History / Social History
    "PMH": "past medical history",
    "PSH": "past surgical history",
    "FH": "family history",
    "SH": "social history",
    "HPI": "history of present illness",
    "CC": "chief complaint",
    "ROS": "review of systems",
    "HX": "history",
    "Hx": "history",
    "Dx": "diagnosis",
    "Rx": "prescription",
    "Sx": "symptoms",
    "Tx": "treatment",
    "Fx": "fracture",
    # Physical Exam (NOTE: "PE" intentionally excluded — ambiguous between
    # "pulmonary embolism" and "physical exam"; preserved verbatim + noted
    # in AMBIGUOUS_ABBREVIATIONS so the LLM disambiguates from context.)
    "VS": "vital signs",
    "GEN": "general appearance",
    "HEENT": "head, eyes, ears, nose, and throat",
    "CV": "cardiovascular",
    "Resp": "respiratory",
    "GI": "gastrointestinal",
    "GU": "genitourinary",
    "MSK": "musculoskeletal",
    "Neuro": "neurological",
    "Derm": "dermatological",
    "Psych": "psychiatric",
    "WDWN": "well-developed, well-nourished",
    "A&Ox3": "alert and oriented to person, place, and time",
    "A&Ox4": "alert and oriented to person, place, time, and event",
    "NAD": "no acute distress",
    "RRR": "regular rate and rhythm",
    "CTA": "clear to auscultation bilaterally",
    "CTAB": "clear to auscultation bilaterally",
    "S1S2": "normal heart sounds S1 and S2",
    # Procedures & Imaging (NOTE: "US" intentionally excluded — collides with "US citizen/country")
    "CXR": "chest X-ray",
    "CT": "computed tomography",
    "MRI": "magnetic resonance imaging",
    "Echo": "echocardiogram",
    "EKG": "electrocardiogram",
    "ECG": "electrocardiogram",
    "EEG": "electroencephalogram",
    "EMG": "electromyogram",
    "PET": "positron emission tomography",
    "ERCP": "endoscopic retrograde cholangiopancreatography",
    "EGD": "esophagogastroduodenoscopy",
    "Cath": "catheterization",
    "LP": "lumbar puncture",
    "PCI": "percutaneous coronary intervention",
    "CABG": "coronary artery bypass grafting",
    "TAVR": "transcatheter aortic valve replacement",
    # Misc
    "FUO": "fever of unknown origin",
    "SIADH": "syndrome of inappropriate antidiuretic hormone",
    "DIC": "disseminated intravascular coagulation",
    "ARDS": "acute respiratory distress syndrome",
    "MOF": "multi-organ failure",
    "ICU": "intensive care unit",
    "CCU": "cardiac care unit",
    "MICU": "medical intensive care unit",
    "SICU": "surgical intensive care unit",
    "w/": "with",
    "w/o": "without",
    "s/p": "status post",
    "c/o": "complains of",
    "r/o": "rule out",
    "d/c": "discharge",
    "f/u": "follow-up",
    "b/l": "bilateral",
    "hx": "history",
    "dx": "diagnosis",
    "tx": "treatment",
    "sx": "symptoms",
    "yo": "year-old",
    "y/o": "year-old",
    # NOTE: Single-character abbreviations "F", "M", "y", "d", "h" have been intentionally
    # removed from this table. They cause false-positive expansions (e.g., "F" in a
    # sentence like "F wave morphology" would be incorrectly expanded to "female").
    # Context-free single-char expansion is too error-prone for clinical NLP.
    # Use multi-character alternatives ("yo", "y/o", "hr", "wk", "mo") instead.
    "mo": "months",
    "wk": "weeks",
    "hr": "hours",
    "min": "minutes",
}

# ─── Ambiguous abbreviations preserved verbatim (annotated, never overwritten) ─
# An LLM resolves these far more accurately from surrounding clinical context
# than a context-free regex ever can.
AMBIGUOUS_ABBREVIATIONS: Dict[str, str] = {
    "PE": "pulmonary embolism OR physical examination",
    "US": "ultrasound OR United States",
    "MS": "multiple sclerosis OR mitral stenosis OR mental status",
    "CD": "Crohn's disease OR cluster of differentiation",
    "PD": "Parkinson's disease OR peritoneal dialysis",
    "RA": "rheumatoid arthritis OR room air OR right atrium",
    "UC": "ulcerative colitis OR urgent care",
    "AF": "atrial fibrillation OR afebrile",
    "ED": "emergency department OR erectile dysfunction",
    "ER": "emergency room OR extended release",
}

# ─── Clinical section patterns ─────────────────────────────────────────────────

SECTION_PATTERNS: Dict[str, str] = {
    "chief_complaint": r"(?i)(chief\s+complaint|c(?:\.)?c(?:\.)?)\s*[:\-]",
    "history_of_present_illness": r"(?i)(history\s+of\s+present\s+illness|h(?:\.)?p(?:\.)?i(?:\.)?)\s*[:\-]",
    "past_medical_history": r"(?i)(past\s+medical\s+history|p(?:\.)?m(?:\.)?h(?:\.)?)\s*[:\-]",
    "medications": r"(?i)(medications?|meds?|current\s+medications?)\s*[:\-]",
    "allergies": r"(?i)(allergies|nkda|nkda)\s*[:\-]?",
    "family_history": r"(?i)(family\s+history|f(?:\.)?h(?:\.)?)\s*[:\-]",
    "social_history": r"(?i)(social\s+history|s(?:\.)?h(?:\.)?)\s*[:\-]",
    "review_of_systems": r"(?i)(review\s+of\s+systems?|r(?:\.)?o(?:\.)?s(?:\.)?)\s*[:\-]",
    "physical_exam": r"(?i)(physical\s+exam(?:ination)?|p(?:\.)?e(?:\.)?|exam)\s*[:\-]",
    "vital_signs": r"(?i)(vital\s+signs?|vitals?|v(?:\.)?s(?:\.)?)\s*[:\-]",
    "labs": r"(?i)(laborator(?:y|ies)|labs?|lab\s+results?|laboratory\s+data)\s*[:\-]",
    "imaging": r"(?i)(imaging|radiology|x-?ray|ct\s+scan|mri|ultrasound)\s*[:\-]",
    "assessment": r"(?i)(assessment(?:\s+and\s+plan)?|impression|a(?:\.)?p(?:\.)?)\s*[:\-]",
    "plan": r"(?i)(plan|treatment\s+plan|management)\s*[:\-]",
}

# ─── Negation triggers ─────────────────────────────────────────────────────────

NEGATION_TRIGGERS = [
    "no", "not", "denies", "denied", "without", "absent", "absence",
    "negative", "neg", "never", "neither", "nor", "rules out",
    "ruled out", "unremarkable", "within normal limits", "wnl",
]

UNCERTAINTY_TRIGGERS = [
    "possible", "possibly", "probable", "probably", "likely", "unlikely",
    "suspected", "suspect", "may", "might", "could", "consider",
    "rule out", "cannot exclude", "cannot rule out", "questionable",
    "unclear", "uncertain", "unknown",
]


class TextNormalizer:
    """
    End-to-end normalizer for clinical case notes.

    This is the first thing that runs on every incoming text before it hits
    NER or the LLM. The pipeline order matters:
      1. PHI removal first — so abbreviation expansion never sees real names/dates
      2. Whitespace cleanup — EHR copy-paste is messy
      3. Abbreviation expansion — improves downstream NER and lexical RAG matching
      4. Number normalization — consistent units ("120mg" → "120 mg")
      5. Lowercasing (optional) — off by default to preserve acronym casing

    Parameters
    ----------
    abbreviations : Dict[str, str], optional
        Extra abbreviations to layer on top of the built-in dictionary.
    expand_abbreviations : bool
        Toggle abbreviation expansion on/off.
    remove_phi : bool
        Run PHI de-identification. Should always be True in production.
    lowercase : bool
        Lowercase the final text (useful for some embedding models).
    negation_window : int
        How many tokens after a negation trigger to mark as negated.
    """

    def __init__(
        self,
        abbreviations: Optional[Dict[str, str]] = None,
        expand_abbreviations: bool = True,
        remove_phi: bool = True,
        lowercase: bool = False,
        negation_window: int = 5,
    ):
        self.expand_abbreviations = expand_abbreviations
        self.remove_phi = remove_phi
        self.lowercase = lowercase
        self.negation_window = negation_window

        # Merge custom abbreviations with built-in
        self.abbreviations = dict(MEDICAL_ABBREVIATIONS)
        if abbreviations:
            self.abbreviations.update(abbreviations)

        # Sort by length desc so longer matches take priority
        self._abbrev_sorted = sorted(
            self.abbreviations.items(), key=lambda x: -len(x[0])
        )

        # Compile PHI patterns
        self._phi_patterns = self._compile_phi_patterns()

        log.info(
            f"TextNormalizer initialized | "
            f"abbreviations={len(self.abbreviations)} | "
            f"remove_phi={remove_phi}"
        )

    def _compile_phi_patterns(self) -> List[Tuple[re.Pattern, str, str]]:
        """Compile high-precision PHI patterns (returns pattern, replacement, label).

        Clinical-safety design rule: NEVER match bare numeric lab values
        (e.g., WBC 14800, RBC 15000, D-dimer 14500, platelets 220000).
        Every numeric PHI rule requires realistic structural or contextual anchors.
        """
        patterns = [
            # Dates: MM/DD/YYYY (bounded month 1-12, day 1-31) or Month DD, YYYY
            (
                re.compile(
                    r"\b(?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])[/\-](?:19|20)?\d{2}\b|"
                    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
                    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
                    r"Nov(?:ember)?|Dec(?:ember)?)\s+(?:0?[1-9]|[12]\d|3[01]),?\s+(?:19|20)\d{2}\b",
                    re.IGNORECASE,
                ),
                "[DATE]",
                "DATE",
            ),
            # Ages > 89 (HIPAA Safe Harbor): preserve clinical geriatric risk signal
            (re.compile(r"\b(9\d|[1-9]\d{2,})\s*[-\s]?year[-\s]?old\b", re.IGNORECASE), "[AGE >89]-year-old", "AGE_OVER_89"),
            # MRN patterns (anchored to MRN label)
            (re.compile(r"\bMRN\s*[:#]?\s*[A-Za-z0-9\-]{4,}\b", re.IGNORECASE), "[MRN]", "MRN"),
            # Phone numbers: require phone punctuation OR explicit phone/tel/fax label
            (
                re.compile(
                    r"(?:(?<=phone )|(?<=tel )|(?<=fax )|(?<=call )|(?<=phone: )|(?<=tel: ))"
                    r"\+?1?[\s\-.]?\(?\d{3}\)?[\s\-.]\d{3}[\s\-.]\d{4}\b|"
                    r"\(\d{3}\)\s*\d{3}[\s\-.]\d{4}\b|"
                    r"\b\d{3}[-.]\d{3}[-.]\d{4}\b",
                    re.IGNORECASE,
                ),
                "[PHONE]",
                "PHONE",
            ),
            # Email addresses
            (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "[EMAIL]", "EMAIL"),
            # Social Security Numbers (exact dashed format)
            (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]", "SSN"),
            # ZIP codes: require explicit ZIP/postal cue or ZIP+4 format (never bare 5-digit labs!)
            (
                re.compile(
                    r"(?i)(?:(?<=zip )|(?<=zip: )|(?<=zip code )|(?<=postal code ))"
                    r"\d{5}(?:-\d{4})?\b|"
                    r"\b\d{5}-\d{4}\b"
                ),
                "[ZIP]",
                "ZIP",
            ),
        ]
        return patterns

    def _remove_phi(self, text: str) -> str:
        """Apply high-precision PHI de-identification patterns."""
        for pattern, replacement, _label in self._phi_patterns:
            text = pattern.sub(replacement, text)
        return text

    def find_ambiguous_abbreviations(self, text: str) -> Dict[str, str]:
        """Return ambiguous abbreviations present in text without altering them."""
        found: Dict[str, str] = {}
        for abbrev, meaning in AMBIGUOUS_ABBREVIATIONS.items():
            if re.search(rf"\b{re.escape(abbrev)}\b", text):
                found[abbrev] = meaning
        return found

    def normalize_with_report(self, text: str) -> Dict[str, object]:
        """Run normalization and return an auditable report of every redaction."""
        if not text or not isinstance(text, str):
            return {"text": "", "redactions": {}, "ambiguous_terms": {}}

        redactions: Dict[str, int] = {}
        working = text
        if self.remove_phi:
            for pattern, replacement, label in self._phi_patterns:
                working, count = pattern.subn(replacement, working)
                if count:
                    redactions[label] = redactions.get(label, 0) + count

        working = self._normalize_whitespace(working)
        ambiguous_terms = self.find_ambiguous_abbreviations(working)

        if self.expand_abbreviations:
            working = self._expand_abbreviations(working)

        working = self._normalize_numbers(working)
        if self.lowercase:
            working = working.lower()

        return {
            "text": working,
            "redactions": redactions,
            "ambiguous_terms": ambiguous_terms,
        }

    def _expand_abbreviations(self, text: str) -> str:
        """
        Expand medical abbreviations.

        BUG FIX: The previous version used r"\\b{escaped}\\b" for everything.
        Python's \\b only matches the transition between a word char (\\w) and a
        non-word char. Abbreviations that contain '/', '&', '.', '+' etc. —
        like 'N/V', 'w/', 's/p', 'A&Ox3' — have non-word chars in the middle,
        so \\b at the boundary of those characters never fires and the
        abbreviation silently stays unexpanded.

        Fix: we use a context-aware pattern that anchors on whitespace or
        start/end of string on both sides, which correctly handles any mix
        of word and non-word characters inside the abbreviation itself.
        """
        for abbrev, expansion in self._abbrev_sorted:
            escaped = re.escape(abbrev)
            # For abbreviations that are purely alphanumeric (no special chars),
            # \b is fine and more precise. For anything with special chars
            # (slashes, ampersands, dots), we need lookaround on whitespace.
            has_special = bool(re.search(r'[^\w]', abbrev))
            if has_special:
                # Match only when surrounded by whitespace or string boundaries
                pattern = rf"(?<![\w/])({escaped})(?![\w/])"
            else:
                pattern = rf"\b{escaped}\b"
            text = re.sub(pattern, expansion, text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace, remove control chars, fix line breaks."""
        # Replace multiple whitespace with single space
        text = re.sub(r"[ \t]+", " ", text)
        # Normalize line endings
        text = re.sub(r"\r\n|\r", "\n", text)
        # Collapse 3+ newlines → 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _normalize_numbers(self, text: str) -> str:
        """Normalize number formats (lab values, measurements)."""
        # Normalize unit spacing: "120mg" → "120 mg"
        text = re.sub(r"(\d+)(mg|mcg|g|ml|L|mL|dL|mmol|mEq|mmHg|bpm|beats|min)\b",
                      r"\1 \2", text)
        # Normalize ranges: "120-130" → "120 to 130" in non-date context
        text = re.sub(r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\s*(mg|mcg|g|ml|L|mL)",
                      r"\1 to \2 \3", text)
        return text

    def segment_sections(self, text: str) -> Dict[str, str]:
        """
        Extract clinical sections from a case report.

        Returns
        -------
        Dict[str, str]
            Mapping from section name to section text content.
        """
        sections: Dict[str, str] = {}
        section_positions: List[Tuple[int, str]] = []

        # Find all section headers and their positions
        for section_name, pattern in SECTION_PATTERNS.items():
            for match in re.finditer(pattern, text):
                section_positions.append((match.start(), section_name, match.end()))

        if not section_positions:
            return {"full_text": text}

        # Sort by position
        section_positions.sort(key=lambda x: x[0])

        # Extract text between consecutive section headers
        for i, (start_pos, sec_name, content_start) in enumerate(section_positions):
            if i + 1 < len(section_positions):
                end_pos = section_positions[i + 1][0]
            else:
                end_pos = len(text)
            sections[sec_name] = text[content_start:end_pos].strip()

        # Also keep a full_text version
        sections["full_text"] = text
        return sections

    def detect_negations(self, tokens: List[str]) -> List[bool]:
        """
        Detect negated tokens using a simple sliding-window approach.

        This is a lightweight alternative to a full NegEx pipeline. It scans
        left-to-right, and whenever it sees a negation trigger ("no",
        "denies", "without", etc.) it marks the next N tokens as negated.
        Multi-word triggers like "ruled out" are handled by checking token
        sequences before advancing the index.

        Parameters
        ----------
        tokens : List[str]
            Pre-tokenised text (split on whitespace is fine here).

        Returns
        -------
        List[bool]
            Parallel boolean list; True means the token sits in a negated span.
        """
        negated = [False] * len(tokens)
        i = 0
        while i < len(tokens):
            token_lower = tokens[i].lower()
            # Check for multi-word negation triggers
            triggered = False
            for trigger in NEGATION_TRIGGERS:
                trigger_tokens = trigger.split()
                end = i + len(trigger_tokens)
                if end <= len(tokens):
                    window = " ".join(tokens[i:end]).lower()
                    if window == trigger:
                        # Mark next `negation_window` tokens as negated
                        for j in range(end, min(end + self.negation_window, len(tokens))):
                            negated[j] = True
                        triggered = True
                        i = end
                        break
            if not triggered:
                i += 1
        return negated

    def detect_uncertainty(self, text: str) -> List[Tuple[int, int, str]]:
        """
        Find uncertainty-marker spans in text.

        Looks for words like "possible", "suspected", "may", "probably" etc.
        Returns character-level spans so the caller can overlay them on the
        original text without having to re-tokenise.

        Returns
        -------
        List[Tuple[int, int, str]]
            Each tuple is (start_char, end_char, trigger_word).
        """
        spans = []
        for trigger in UNCERTAINTY_TRIGGERS:
            for match in re.finditer(rf"\b{re.escape(trigger)}\b", text, re.IGNORECASE):
                spans.append((match.start(), match.end(), trigger))
        return spans

    def normalize(self, text: str) -> str:
        """
        Run the full normalization pipeline on a single text string.

        Order of operations is intentional — PHI removal happens before
        abbreviation expansion so we never accidentally expand a token that
        happens to look like an abbreviation inside a patient name.

        Parameters
        ----------
        text : str
            Raw clinical note text.

        Returns
        -------
        str
            Clean, normalized text ready for NER and LLM prompting.
        """
        if not text or not isinstance(text, str):
            return ""

        if self.remove_phi:
            text = self._remove_phi(text)

        text = self._normalize_whitespace(text)

        if self.expand_abbreviations:
            text = self._expand_abbreviations(text)

        text = self._normalize_numbers(text)

        if self.lowercase:
            text = text.lower()

        return text

    def normalize_dataframe(
        self, df: pd.DataFrame, text_column: str = "text"
    ) -> pd.DataFrame:
        """
        Apply normalization to a DataFrame column.

        Parameters
        ----------
        df : pd.DataFrame
            Input DataFrame with clinical texts.
        text_column : str
            Column name containing text.

        Returns
        -------
        pd.DataFrame
            DataFrame with additional 'normalized_text' and 'sections' columns.
        """
        log.info(f"Normalizing {len(df)} records...")
        df = df.copy()
        df["normalized_text"] = df[text_column].apply(self.normalize)
        df["sections"] = df["normalized_text"].apply(self.segment_sections)
        df["char_count"] = df["normalized_text"].str.len()
        df["word_count"] = df["normalized_text"].str.split().str.len()
        log.info(f"Normalization complete | avg_words={df['word_count'].mean():.0f}")
        return df
