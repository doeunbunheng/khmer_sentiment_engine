"""Aspect analysis: business aspects (keyword rules) + emotions (songhieng).

- `detect_business_aspects()` — multi-label topic detection for the 5 business
  aspects (Price / Service / Product Quality / Authenticity / Delivery) using
  Khmer + English keyword rules. No model, instant, explainable.
- `predict_emotions()` — songhieng/khmer-xlmr-base-sentimental-multi-label,
  8 emotions, lazy-loaded (first call downloads/caches the ~1.2GB model).
- `predict()` — combined output; every failure degrades to empty dicts so the
  sentiment pipeline never breaks because of aspects.
"""

import re
from functools import lru_cache

import torch
import torch.nn.functional as F

from src.common.config import ASPECT, ASPECT_MODEL_DIR

THRESHOLD = float(ASPECT["emotion_threshold"])

_FALLBACK_LABELS = (
    "Anger",
    "Anticipation",
    "Disgust",
    "Fear",
    "Joy",
    "Optimism",
    "Sadness",
    "Surprise",
)

_BUSINESS_ASPECTS = {
    "Price": {
        "khmer": (
            "ថ្លៃ",
            "តម្លៃ",
            "ថោក",
            "បញ្ចុះតម្លៃ",
            "កាត់បន្ថយ",
            "ចំណាយ",
            "សន្សំ",
            "បង់",
            "ប្រូម៉ូសិន",
        ),
        "english": (
            "price",
            "cost",
            "cheap",
            "expensive",
            "discount",
            "affordable",
            "fee",
            "worth",
            "pay",
            "deal",
            "sale",
        ),
    },
    "Service": {
        "khmer": (
            "សេវា",
            "បុគ្គលិក",
            "បម្រើ",
            "ជំនួយ",
            "គួរសម",
            "ទទួលភ្ញៀវ",
            "អតិថិជន",
            "អ្នកលក់",
            "ម្ចាស់ហាង",
            "គិតលុយ",
        ),
        "english": (
            "service",
            "staff",
            "support",
            "employee",
            "help",
            "waiter",
            "cashier",
            "courteous",
            "seller",
            "owner",
            "customer",
            "friendly",
        ),
    },
    "Product Quality": {
        "khmer": (
            "គុណភាព",
            "ផលិតផល",
            "ទំនិញ",
            "អាយុកាល",
            "ប្រើបានយូរ",
            "របស់ល្អ",
            "ប្រើប្រាស់",
            "ខូច",
            "នាំចូល",
            "រឹងមាំ",
        ),
        "english": (
            "quality",
            "product",
            "material",
            "durable",
            "reliable",
            "item",
            "function",
            "broken",
            "defective",
            "sturdy",
            "defect",
        ),
    },
    "Authenticity": {
        "khmer": (
            "ដើម",
            "ក្លែងក្លាយ",
            "ក្លែង",
            "ពិត",
            "ដើមពិត",
            "បញ្ឆោត",
            "ចម្លង",
            "ត្រាប់",
            "ក្លែងបន្លំ",
            "ហ្វូឡឹប",
            "ថតចម្លង",
        ),
        "english": (
            "authentic",
            "fake",
            "original",
            "counterfeit",
            "genuine",
            "real",
            "replica",
            "scam",
            "copy",
            "imitation",
            "knockoff",
            "dupe",
        ),
    },
    "Delivery": {
        "khmer": (
            "ដឹកជញ្ជូន",
            "ចែកចាយ",
            "បញ្ជូន",
            "ដឹក",
            "ក្រេត",
            "លឿនពេក",
            "យឺត",
            "បញ្ជា",
            "មកដល់",
            "ដល់ផ្ទះ",
            "អូឌ័រ",
            "ពន្លា",
        ),
        "english": (
            "delivery",
            "shipping",
            "ship",
            "courier",
            "parcel",
            "package",
            "arrive",
            "delivered",
            "order",
            "tracking",
            "shipment",
            "dispatch",
        ),
    },
}

_EN_RE = re.compile(r"[a-z0-9']+", re.IGNORECASE)


def _tokens(text):
    """Lowercased alphanumeric tokens (English matching)."""
    return {m.group(0).lower() for m in _EN_RE.finditer(text)}


def _matches(text, keywords, words):
    """Khmer -> substring match; English -> token match."""
    hits = []
    for kw in keywords:
        if _EN_RE.fullmatch(kw):
            if kw in words:
                hits.append(kw)
        elif kw in text:
            hits.append(kw)
    return hits


def detect_business_aspects(text):
    """Multi-label business aspect detection. Never raises.

    Returns {aspect: {"hit": bool, "keywords": [matched]}} for the 5 aspects.
    """
    if text is None or not text.strip():
        return {aspect: {"hit": False, "keywords": []} for aspect in _BUSINESS_ASPECTS}
    words = _tokens(text)
    out = {}
    for aspect, spec in _BUSINESS_ASPECTS.items():
        keywords = sorted(
            set(
                _matches(text, spec["khmer"], words)
                + _matches(text, spec["english"], words)
            )
        )
        out[aspect] = {"hit": bool(keywords), "keywords": keywords}
    return out


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if ASPECT_MODEL_DIR.exists():
        tokenizer = AutoTokenizer.from_pretrained(str(ASPECT_MODEL_DIR))
        model = AutoModelForSequenceClassification.from_pretrained(str(ASPECT_MODEL_DIR))
    else:
        tokenizer = AutoTokenizer.from_pretrained(ASPECT["hf_model"])
        model = AutoModelForSequenceClassification.from_pretrained(ASPECT["hf_model"])
        ASPECT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ASPECT_MODEL_DIR)
        tokenizer.save_pretrained(ASPECT_MODEL_DIR)
    model.eval()
    labels = tuple(ASPECT["labels"] or _FALLBACK_LABELS)
    if len(labels) != model.config.num_labels:
        raise ValueError(
            f"aspect labels ({len(labels)}) != model num_labels "
            f"({model.config.num_labels})"
        )
    return tokenizer, model, labels


def predict_emotions(text):
    """Songhieng 8-emotion multi-label prediction.

    Returns {"scores": {label: prob}, "active": [labels with prob >= THRESHOLD]}.
    """
    if text is None or not text.strip():
        return {"scores": {}, "active": []}
    tokenizer, model, labels = _load()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = F.sigmoid(logits).squeeze().tolist()
    if isinstance(probs, float):
        probs = [probs]
    scores = {label: round(float(p), 4) for label, p in zip(labels, probs)}
    active = [label for label, p in zip(labels, probs) if p >= THRESHOLD]
    return {"scores": scores, "active": active}


def predict(text):
    """Combined aspect output. Every failure degrades to empty dicts.

    Returns {"business_aspects": {...}, "emotions": {"scores": {...}, "active": [...]}}.
    """
    try:
        business = detect_business_aspects(text)
    except Exception:
        business = {aspect: {"hit": False, "keywords": []} for aspect in _BUSINESS_ASPECTS}
    try:
        emotions = predict_emotions(text)
    except Exception:
        emotions = {"scores": {}, "active": []}
    return {"business_aspects": business, "emotions": emotions}
