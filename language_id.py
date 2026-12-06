"""Reusable inference helpers for the language identification project."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "language_classifier.pkl"
VECTORIZER_PATH = ROOT / "models" / "vectorizer.pkl"

SCRIPT_RANGES = {
    "Devanagari": ((0x0900, 0x097F),),
    "Gujarati": ((0x0A80, 0x0AFF),),
    "Telugu": ((0x0C00, 0x0C7F),),
    "Latin": ((0x0041, 0x007A),),
}


def preprocess_text(text: str) -> str:
    """Normalize text while preserving Unicode letters and combining marks."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[\u200c\u200d]", "", text)
    chars = []
    for char in text:
        category = unicodedata.category(char)
        if char.isspace():
            chars.append(" ")
        elif category[0] in {"L", "M", "N"}:
            chars.append(char)
        else:
            chars.append(" ")
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def detect_script(text: str) -> str:
    """Return the script(s) present; Latin text can be Romanized or English."""
    found = set()
    for char in str(text):
        if not char.isalpha():
            continue
        codepoint = ord(char)
        for script, ranges in SCRIPT_RANGES.items():
            if any(start <= codepoint <= end for start, end in ranges):
                found.add(script)
                break
        else:
            found.add("Other")
    if not found:
        return "Unknown"
    if len(found) > 1:
        return "Mixed"
    return next(iter(found))


def load_model(model_path: Path = MODEL_PATH, vectorizer_path: Path = VECTORIZER_PATH):
    if not model_path.is_file() or not vectorizer_path.is_file():
        raise FileNotFoundError("Model files are missing. Run `python train.py` first.")
    return joblib.load(vectorizer_path), joblib.load(model_path)


def predict(text: str, vectorizer=None, classifier=None, top_k: int = 3) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a non-empty sentence.")
    if vectorizer is None or classifier is None:
        vectorizer, classifier = load_model()
    clean_text = preprocess_text(text)
    probabilities = classifier.predict_proba(vectorizer.transform([clean_text]))[0]
    ranked = probabilities.argsort()[::-1][:max(1, top_k)]
    best = int(ranked[0])
    return {
        "input": text,
        "language": str(classifier.classes_[best]),
        "script": detect_script(text),
        "confidence": float(probabilities[best]),
        "top_predictions": [
            {"language": str(classifier.classes_[i]), "probability": float(probabilities[i])}
            for i in ranked
        ],
    }
