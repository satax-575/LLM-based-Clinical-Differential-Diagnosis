"""
preprocessing/text_normalizer.py

Medical text normalization for clinical case reports.
Handles abbreviation expansion, section segmentation, negation detection,
de-identification, and whitespace normalization.
"""

import re
import string
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from pathlib import Path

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
    "BP": "blood pressure",
    "HR": "heart rate",
    "RR": "respiratory rate",
    "O2 sat": "oxygen saturation",
    "SpO2": "oxygen saturation",
    "Temp": "temperature",
    "T": "temperature",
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
    "PE": "pulmonary embolism",
    "DVT": "deep vein thrombosis",
    "CVA": "cerebrovascular accident",
    "TIA": "transient ischemic attack",
    "COPD": "chronic obstructive pulmonary disease",
    "CKD": "chronic kidney disease",
    "ESRD": "end-stage renal disease",
    "GERD": "gastroesophageal reflux disease",
    "IBD": "inflammatory bowel disease",
    "UC": "ulcerative colitis",
    "CD": "Crohn's disease",
    "RA": "rheumatoid arthritis",
    "SLE": "systemic lupus erythematosus",
    "MS": "multiple sclerosis",
    "ALS": "amyotrophic lateral sclerosis",
    "PD": "Parkinson's disease",
    "AFib": "atrial fibrillation",
    "A-fib": "atrial fibrillation",
    "AF": "atrial fibrillation",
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
    "K": "potassium",
    "Na": "sodium",
    "Ca": "calcium",
    "Mg": "magnesium",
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
    # Physical Exam
    "PE": "physical examination",  # also pulmonary embolism — context-dependent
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
    # Procedures & Imaging
    "CXR": "chest X-ray",
    "CT": "computed tomography",
    "MRI": "magnetic resonance imaging",
    "US": "ultrasound",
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
    "ED": "emergency department",
    "ER": "emergency room",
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
    "F": "female",
    "M": "male",
    "y": "years",
    "mo": "months",
    "wk": "weeks",
    "d": "days",
    "h": "hours",
    "hr": "hours",
    "min": "minutes",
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
    End-to-end medical text normalization for clinical case reports.

    Performs:
    - Abbreviation expansion using curated medical dictionary
    - Clinical section segmentation
    - Negation and uncertainty span detection
    - PHI de-identification (names, dates, MRNs)
    - Whitespace and punctuation normalization

    Parameters
    ----------
    abbreviations : Dict[str, str], optional
        Custom abbreviation map (merged with built-in).
    expand_abbreviations : bool
        Whether to expand medical abbreviations.
    remove_phi : bool
        Whether to apply PHI de-identification.
    lowercase : bool
        Whether to lowercase the final output.
    negation_window : int
        Number of tokens to mark as negated after a negation trigger.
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

    def _compile_phi_patterns(self) -> List[Tuple[re.Pattern, str]]:
        """Compile PHI de-identification regex patterns."""
        patterns = [
            # Dates: MM/DD/YYYY, MM-DD-YYYY, Month DD YYYY
            (
                re.compile(
                    r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b|"
                    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
                    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
                    r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
                    re.IGNORECASE,
                ),
                "[DATE]",
            ),
            # Ages (as potential PHI for elderly): over 89
            (re.compile(r"\b(9\d|[1-9]\d{2,})\s*[-\s]?year[-\s]?old\b", re.IGNORECASE), "[AGE]"),
            # MRN patterns
            (re.compile(r"\bMRN\s*[:#]?\s*\d+\b", re.IGNORECASE), "[MRN]"),
            # Phone numbers
            (re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"), "[PHONE]"),
            # Email addresses
            (re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL]"),
            # Social Security Numbers
            (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
            # ZIP codes
            (re.compile(r"\b\d{5}(?:-\d{4})?\b"), "[ZIP]"),
        ]
        return patterns

    def _remove_phi(self, text: str) -> str:
        """Apply PHI de-identification patterns."""
        for pattern, replacement in self._phi_patterns:
            text = pattern.sub(replacement, text)
        return text

    def _expand_abbreviations(self, text: str) -> str:
        """Expand medical abbreviations using word-boundary matching."""
        for abbrev, expansion in self._abbrev_sorted:
            # Use word boundaries; handle special chars in abbreviation
            escaped = re.escape(abbrev)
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
        Detect negated tokens using a simple window-based approach.

        Parameters
        ----------
        tokens : List[str]
            Tokenized text.

        Returns
        -------
        List[bool]
            Boolean mask; True = token is in negated context.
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
        Detect uncertainty spans in text.

        Returns
        -------
        List[Tuple[int, int, str]]
            List of (start, end, trigger_word) tuples.
        """
        spans = []
        for trigger in UNCERTAINTY_TRIGGERS:
            for match in re.finditer(rf"\b{re.escape(trigger)}\b", text, re.IGNORECASE):
                spans.append((match.start(), match.end(), trigger))
        return spans

    def normalize(self, text: str) -> str:
        """
        Apply full normalization pipeline to a single text.

        Steps:
        1. PHI de-identification
        2. Whitespace normalization
        3. Abbreviation expansion
        4. Number normalization
        5. Optional lowercasing

        Parameters
        ----------
        text : str
            Raw clinical text.

        Returns
        -------
        str
            Normalized text.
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
