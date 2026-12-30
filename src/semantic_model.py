"""Self-contained local HuggingFace embedding + sklearn classifier wrappers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.config import PROJECT_ROOT


def _resolve_model_dir(model_path_str: str) -> str:
    # Normalize Windows separators stored inside joblib artifacts so Linux containers resolve cleanly
    normalized = model_path_str.replace("\\", "/")
    p = Path(normalized)
    if p.is_absolute() and p.exists():
        return str(p)
    rel = PROJECT_ROOT / p
    if rel.exists():
        return str(rel)
    raw = Path(model_path_str)
    if raw.exists():
        return str(raw)
    return normalized


def _softmax_temp(scores: np.ndarray, temp: float) -> np.ndarray:
    z = (scores - scores.max(axis=1, keepdims=True)) / max(temp, 1e-6)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)


def encode_texts(
    texts: list[str],
    model_name_or_path: str,
    pooling: str = "mean",
    max_length: int = 128,
    batch_size: int = 32,
    tokenizer: Any | None = None,
    model: Any | None = None,
) -> np.ndarray:
    """Compute L2-normalized dense embeddings locally on CPU (deterministic eval mode)."""
    resolved = _resolve_model_dir(model_name_or_path)
    tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(resolved)
    enc = model if model is not None else AutoModel.from_pretrained(resolved)
    enc.eval()

    if not texts:
        return np.zeros((0, enc.config.hidden_size), dtype=np.float32)

    all_embs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            outputs = enc(**inputs)
            token_embs = outputs.last_hidden_state
            if pooling == "cls":
                pooled = token_embs[:, 0]
            else:
                mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embs.size()).float()
                pooled = torch.sum(token_embs * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_embs.append(normed.cpu().numpy().astype(np.float32))

    return np.vstack(all_embs)


class LocalEmbeddingClassifier:
    """
    Picklable, offline-capable text classifier combining a saved local Transformer encoder
    with a fitted scikit-learn probabilistic classifier (LogisticRegression).
    """

    def __init__(
        self,
        encoder_rel_path: str,
        classifier: Any,
        pooling: str = "mean",
        max_length: int = 128,
        query_prefix: str = "",
    ) -> None:
        self.encoder_rel_path = encoder_rel_path
        self.classifier = classifier
        self.pooling = pooling
        self.max_length = max_length
        self.query_prefix = query_prefix
        self.classes_ = np.asarray(classifier.classes_)
        self._tokenizer = None
        self._model = None

    def _ensure_encoder_loaded(self) -> None:
        if self._tokenizer is None or self._model is None:
            resolved = _resolve_model_dir(self.encoder_rel_path)
            self._tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
            self._model = AutoModel.from_pretrained(resolved, local_files_only=True)
            self._model.eval()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_tokenizer"] = None
        state["_model"] = None
        return state

    def encode(self, texts: list[str]) -> np.ndarray:
        self._ensure_encoder_loaded()
        prefixed = [f"{self.query_prefix}{t}" for t in texts] if self.query_prefix else texts
        return encode_texts(
            prefixed,
            self.encoder_rel_path,
            pooling=self.pooling,
            max_length=self.max_length,
            tokenizer=self._tokenizer,
            model=self._model,
        )

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        embs = self.encode(texts)
        return np.asarray(self.classifier.predict_proba(embs), dtype=float)

    def predict(self, texts: list[str]) -> np.ndarray:
        embs = self.encode(texts)
        return np.asarray(self.classifier.predict(embs))


class HybridEmbeddingPrototypeClassifier:
    """
    Combines supervised LogisticRegression probabilities over frozen semantic embeddings
    with temperature-scaled cosine similarity to the official category-name prototypes.

    Fusion weight (alpha) and softmax temperature (temp) are selected exclusively via
    train-only StratifiedGroupKFold cross-validation.
    """

    def __init__(
        self,
        encoder_rel_path: str,
        classifier: Any,
        label_embeddings: np.ndarray,
        classes: list[str],
        alpha: float = 0.4,
        temperature: float = 0.04,
        pooling: str = "cls",
        max_length: int = 128,
        label_template: str = "E-commerce product category: {label}",
    ) -> None:
        self.encoder_rel_path = encoder_rel_path
        self.classifier = classifier
        self.label_embeddings = np.asarray(label_embeddings, dtype=np.float32)
        self.classes_ = np.asarray(classes)
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.pooling = pooling
        self.max_length = max_length
        self.label_template = label_template
        self._tokenizer = None
        self._model = None

        # Ensure classifier class ordering matches label_embeddings ordering
        clf_classes = list(classifier.classes_)
        self._clf_reorder = [clf_classes.index(c) for c in classes]

    def _ensure_encoder_loaded(self) -> None:
        if self._tokenizer is None or self._model is None:
            resolved = _resolve_model_dir(self.encoder_rel_path)
            self._tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
            self._model = AutoModel.from_pretrained(resolved, local_files_only=True)
            self._model.eval()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_tokenizer"] = None
        state["_model"] = None
        return state

    def encode(self, texts: list[str]) -> np.ndarray:
        self._ensure_encoder_loaded()
        return encode_texts(
            texts,
            self.encoder_rel_path,
            pooling=self.pooling,
            max_length=self.max_length,
            tokenizer=self._tokenizer,
            model=self._model,
        )

    def predict_proba_from_embeddings(self, embs: np.ndarray) -> np.ndarray:
        p_sup = np.asarray(self.classifier.predict_proba(embs), dtype=float)[:, self._clf_reorder]
        sims = embs @ self.label_embeddings.T
        p_proto = _softmax_temp(sims, self.temperature)
        p_mix = self.alpha * p_sup + (1.0 - self.alpha) * p_proto
        p_mix = p_mix / np.clip(p_mix.sum(axis=1, keepdims=True), 1e-12, None)
        return p_mix

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.predict_proba_from_embeddings(self.encode(texts))

    def predict(self, texts: list[str]) -> np.ndarray:
        probs = self.predict_proba(texts)
        return self.classes_[probs.argmax(axis=1)]
