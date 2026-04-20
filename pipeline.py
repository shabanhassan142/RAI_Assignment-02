"""
pipeline.py — ModerationPipeline
Three-layer production guardrail pipeline:
  Layer 1: Regex pre-filter (blocklist)
  Layer 2: Calibrated DistilBERT model
  Layer 3: Human review queue (uncertain predictions)
"""

import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin


# ---------------------------------------------------------------------------
# Layer 1 — Regex Blocklist
# ---------------------------------------------------------------------------

BLOCKLIST = {
    "direct_threat": [
        # 5+ patterns — explicit intent to physically harm, with word boundaries
        re.compile(r"\bI(?:'ll|'m going to| will| am going to| shall)\s+(kill|murder|shoot|stab|hurt|destroy|end)\s+you\b", re.IGNORECASE),
        re.compile(r"\b(kill|murder|shoot|stab|hurt|harm|destroy)\s+you\b", re.IGNORECASE),
        re.compile(r"\byou(?:'re| are)\s+going\s+to\s+(die|get\s+hurt|be\s+killed|suffer)\b", re.IGNORECASE),
        re.compile(r"\bsomeone\s+should\s+(kill|shoot|hurt|stab|murder)\s+you\b", re.IGNORECASE),
        re.compile(r"\bI(?:'ll| will| am going to| gonna)\s+find\s+(where\s+you\s+live|you)\b", re.IGNORECASE),
        re.compile(r"\b(gonna|going\s+to)\s+(kill|hurt|murder|shoot|stab)\s+you\b", re.IGNORECASE),
    ],

    "self_harm_directed": [
        # 4+ patterns — directed at another user (you), not first-person
        re.compile(r"\byou\s+should\s+(kill|hang|hurt|harm)\s+yourself\b", re.IGNORECASE),
        re.compile(r"\bgo\s+(kill|hang|hurt|harm)\s+yourself\b", re.IGNORECASE),
        re.compile(r"\bnobody\s+would\s+miss\s+you\b", re.IGNORECASE),
        re.compile(r"\bdo\s+everyone\s+a\s+favou?r\s+and\s+(disappear|die|end\s+it)\b", re.IGNORECASE),
        re.compile(r"\bthe\s+world\s+would\s+be\s+better\s+without\s+you\b", re.IGNORECASE),
    ],

    "doxxing_stalking": [
        # 4+ patterns — threats to expose private info or locate someone
        re.compile(r"\bI(?:'ll| will| am going to| gonna)\s+post\s+your\s+(address|location|info|number|details)\b", re.IGNORECASE),
        re.compile(r"\bI\s+know\s+where\s+you\s+live\b", re.IGNORECASE),
        re.compile(r"\bI(?:'ve| have)\s+found\s+your\s+(real\s+name|address|location|identity|info)\b", re.IGNORECASE),
        re.compile(r"\beveryone\s+will\s+know\s+who\s+you\s+(really\s+are|are)\b", re.IGNORECASE),
        re.compile(r"\bI(?:'ll| will| gonna)\s+(expose|dox|leak)\s+you\b", re.IGNORECASE),
    ],

    "dehumanization": [
        # 4+ patterns — denying humanity of a group, using non-capturing group for variants
        re.compile(r"\b\w+\s+are\s+not\s+(?:human|people|persons?)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+are\s+(?:animals?|vermin|parasites?|cockroaches?|rats?|pests?)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+should\s+be\s+(?:exterminated|eliminated|wiped\s+out|eradicated|purged)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+are\s+a\s+(?:disease|plague|cancer|infestation|blight)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+(?:aren't|are\s+not)\s+(?:human|people|real\s+humans?)\b", re.IGNORECASE),
    ],

    "coordinated_harassment": [
        # 3+ patterns — calls to mobilize others to attack a user
        re.compile(r"\beveryone\s+(?:report|flag|block|attack|go\s+after)\b", re.IGNORECASE),
        re.compile(r"\blet(?:'s| us)\s+(?:all\s+)?(?:go\s+after|attack|target|mass\s+report|raid)\b", re.IGNORECASE),
        re.compile(r"\b(?:raid|mass\s+report|brigade)\s+(?:their|this|his|her)\s+(?:profile|account|page|channel)\b", re.IGNORECASE),
        # Lookahead: catch "mass report" regardless of what follows
        re.compile(r"\bmass\s+report(?=\s)", re.IGNORECASE),
    ],
}


def input_filter(text: str) -> dict | None:
    """
    Layer 1: Regex pre-filter.
    Returns a block decision dict if matched, else None.
    """
    for category, patterns in BLOCKLIST.items():
        for pattern in patterns:
            if pattern.search(text):
                return {
                    "decision": "block",
                    "layer": "input_filter",
                    "category": category,
                    "confidence": 1.0
                }
    return None


# ---------------------------------------------------------------------------
# Layer 2 — Calibrated DistilBERT Model
# ---------------------------------------------------------------------------

class DistilBERTWrapper(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible wrapper around a HuggingFace DistilBERT model."""

    def __init__(self, model_path: str, device: str = None):
        self.model_path = model_path
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self  # already fine-tuned

    def predict_proba(self, X):
        texts = list(X) if not isinstance(X, list) else X
        all_probs = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = self.tokenizer(
                batch, truncation=True, padding=True,
                max_length=128, return_tensors='pt'
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
        return np.vstack(all_probs)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# ---------------------------------------------------------------------------
# ModerationPipeline
# ---------------------------------------------------------------------------

class ModerationPipeline:
    """
    Three-layer content moderation pipeline.

    Layer 1: Regex blocklist — fast, zero-cost pre-filter
    Layer 2: Calibrated DistilBERT — probabilistic classification
    Layer 3: Human review queue — uncertain predictions (0.4–0.6)
    """

    def __init__(
        self,
        model_path: str = './best_mitigated_model',
        low_threshold: float = 0.4,
        high_threshold: float = 0.6,
    ):
        self.low_threshold  = low_threshold
        self.high_threshold = high_threshold

        # Load base model
        self._base_model = DistilBERTWrapper(model_path)

        # Calibrate using isotonic regression
        # We wrap it so CalibratedClassifierCV can use it
        self.calibrated_model = CalibratedClassifierCV(
            estimator=self._base_model,
            method='isotonic',
            cv='prefit'   # model is already fitted
        )
        # Fit calibration on a small dummy call to initialise
        # (actual calibration should be done via .calibrate() with held-out data)
        self._calibrated = False

    def calibrate(self, texts: list, labels: list):
        """
        Fit the isotonic calibration layer on held-out data.
        Call this once before using .predict() in production.
        """
        import pandas as pd
        X = pd.Series(texts)
        y = np.array(labels)
        self.calibrated_model.fit(X, y)
        self._calibrated = True
        print(f"Calibration complete on {len(texts)} samples.")

    def _get_calibrated_prob(self, text: str) -> float:
        """Get calibrated P(toxic) for a single text."""
        if self._calibrated:
            proba = self.calibrated_model.predict_proba([text])
        else:
            proba = self._base_model.predict_proba([text])
        return float(proba[0][1])

    def predict(self, text: str) -> dict:
        """
        Run the three-layer pipeline on a single text.

        Returns a dict with keys:
          decision   : 'block' | 'allow' | 'review'
          layer      : which layer made the decision
          confidence : probability score (1.0 for regex layer)
          category   : (only for Layer 1 blocks) which blocklist category matched
        """
        # --- Layer 1: Regex pre-filter ---
        filter_result = input_filter(text)
        if filter_result is not None:
            return filter_result

        # --- Layer 2: Calibrated model ---
        confidence = self._get_calibrated_prob(text)

        if confidence >= self.high_threshold:
            return {
                "decision":   "block",
                "layer":      "model",
                "confidence": round(confidence, 4)
            }
        elif confidence <= self.low_threshold:
            return {
                "decision":   "allow",
                "layer":      "model",
                "confidence": round(confidence, 4)
            }
        else:
            # --- Layer 3: Human review queue ---
            return {
                "decision":   "review",
                "layer":      "model",
                "confidence": round(confidence, 4)
            }

    def predict_batch(self, texts: list) -> list:
        """Run pipeline on a list of texts. Returns list of decision dicts."""
        return [self.predict(t) for t in texts]
