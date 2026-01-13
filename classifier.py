# classifier.py
import os
import re
from functools import lru_cache
from typing import List, Optional, Dict

from transformers import pipeline
from dotenv import load_dotenv

load_dotenv()

# Config via environment
MODEL_NAME = os.getenv("MODEL_NAME", "facebook/bart-large-mnli")
DEVICE = int(os.getenv("DEVICE", "-1"))  # -1 CPU, >=0 GPU
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.55"))
CACHE_MAXSIZE = int(os.getenv("CACHE_MAXSIZE", "1024"))

# Labels for your app - edit/extend as needed
LABELS: List[str] = [
    "Food",
    "Transport",
    "Utilities",
    "School",
    "Entertainment",
    "Shopping",
    "Health",
    "Others"
]

# Load pipeline once (global)
classifier = pipeline(
    "zero-shot-classification",
    model=MODEL_NAME,
    device=DEVICE
)

# --- Preprocessing / Taglish normalization ---
TAGLISH_MAP = {
    # Tagalog/Taglish -> English keywords that are clearer for model
    r"\bpamasahe\b": "fare",
    r"\bpamasahe\b": "fare",
    r"\bpamasahe\b": "fare",
    r"\bpasahe\b": "fare",
    r"\bpamasahe\b": "fare",
    r"\bpamasahe\b": "fare",
    r"\bpamasahe\b": "fare",
    r"\bpamasahe\b": "fare",
    # common words
    r"\bpagkain\b": "food",
    r"\bpambili\b": "purchase",
    r"\bbayad\b": "payment",
    r"\bkuryente\b": "electricity",
    r"\btubig\b": "water",
    r"\bload\b": "mobile load",
    r"\btuition\b": "tuition",
    r"\bschool\b": "school",
    r"\bproj\b": "project",
    r"\badyu\b": "fare"
}

# Simple keyword fallback rules (fast)
FALLBACK_RULES: Dict[str, List[str]] = {
    "Food": ["jollibee", "mcdo", "burger", "kape", "coffee", "meal", "lunch", "dinner", "pagkain", "sari-sari"],
    "Transport": ["jeep", "jeepney", "bus", "taxi", "grab", "angkas", "fare", "pamasahe"],
    "Utilities": ["wifi", "internet", "electricity", "kuryente", "water", "tubig", "bill", "bayad"],
    "School": ["tuition", "exam", "book", "notebook", "printing", "project", "school", "enrollment"],
    "Health": ["clinic", "medicine", "hospital", "doctor", "pharmacy"],
    "Entertainment": ["movie", "concert", "subscription", "netflix", "spotify"],
    "Shopping": ["shoes", "clothes", "lazada", "shopee", "purchase"]
}

def preprocess(text: str) -> str:
    t = text.lower().strip()
    # Normalize punctuation to spaces
    t = re.sub(r"[^\w\s]", " ", t)
    # Replace Taglish keywords
    for pat, repl in TAGLISH_MAP.items():
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)
    # collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t

def rule_based_category(text: str) -> Optional[str]:
    t = text.lower()
    for cat, keywords in FALLBACK_RULES.items():
        for kw in keywords:
            if kw in t:
                return cat
    return None

@lru_cache(maxsize=CACHE_MAXSIZE)
def predict_zero_shot(text: str, candidate_labels: tuple) -> Dict:
    # wrapper to call classifier; cacheable because arguments are hashable
    return classifier(text, list(candidate_labels))

def classify_expense(text: str) -> Dict:
    """
    Returns:
      {
        "category": <str>,
        "confidence": <float>,
        "method": "rule"|"zero-shot"|"fallback"
      }
    """
    pre = preprocess(text)

    # 1) quick rule-based check (very fast)
    rule_cat = rule_based_category(pre)
    if rule_cat:
        return {"category": rule_cat, "confidence": 0.99, "method": "rule"}

    # 2) zero-shot classification
    result = predict_zero_shot(pre, tuple(LABELS))
    top_label = result["labels"][0]
    top_score = float(result["scores"][0])

    if top_score >= CONFIDENCE_THRESHOLD:
        return {"category": top_label, "confidence": top_score, "method": "zero-shot"}
    # 3) low-confidence fallback check (another rule-based pass)
    fallback = rule_based_category(pre)
    if fallback:
        return {"category": fallback, "confidence": top_score, "method": "fallback"}
    # 4) last resort: Others
    return {"category": "Others", "confidence": top_score, "method": "zero-shot-lowconf"}
