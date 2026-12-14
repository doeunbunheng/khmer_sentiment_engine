"""Local transformers inference — production 3-class model and tykea fallback.

- `_load()`           -> tykea 2-class model (config `hf_model`), used by the
                         HF API fallback chain and baseline evaluation.
- `_load_production()` -> fine-tuned 3-class model (config `local_model_path`),
                         used by src.predict (the production path).
"""

from functools import lru_cache

import torch

from src.common.config import MODEL, MODEL_DIR

_FALLBACK_LABELS = ("negative", "positive")


@lru_cache(maxsize=1)
def _load():
    name = MODEL["hf_model"]
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name)
    model.eval()
    id2label = getattr(model.config, "id2label", None)
    if id2label and any(
        v.lower() in ("positive", "negative") for v in id2label.values()
    ):
        labels = tuple(
            id2label.get(i, "").lower() for i in sorted(int(k) for k in id2label)
        )
    else:
        labels = _FALLBACK_LABELS
    return tokenizer, model, labels


@lru_cache(maxsize=1)
def _load_production():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()
    id2label = getattr(model.config, "id2label", None)
    labels = tuple(
        id2label.get(i, "").lower()
        for i in sorted(int(k) for k in (id2label or {}))
    )
    return tokenizer, model, labels


def _predict_with(loader, text, max_length=None):
    max_length = max_length if max_length is not None else int(MODEL["local_max_length"])
    tokenizer, model, labels = loader()
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_length
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    idx = int(logits.argmax(dim=-1)[0])
    return labels[idx], float(probs[idx])


def predict(text, max_length=None):
    """Production prediction with the fine-tuned 3-class model."""
    return _predict_with(_load_production, text, max_length)


def predict_fallback(text, max_length=None):
    """tykea 2-class prediction (HF API fallback path)."""
    return _predict_with(_load, text, max_length)
