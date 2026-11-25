"""Embedding and reranking models.

The protocols are synchronous: the service always calls them through ``asyncio.to_thread``.
sentence-transformers / torch are imported lazily, so importing this module (and running
the fast test suite with fake models) never needs them.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from app.integrations.base import IntegrationError

logger = logging.getLogger(__name__)


@runtime_checkable
class Embedder(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one L2-normalised vector per text."""
        ...


@runtime_checkable
class Reranker(Protocol):
    model_name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one relevance probability in [0, 1] per passage."""
        ...


class _LazyModel:
    """Loads a model once, on first use or from a background preload thread."""

    def __init__(self, label: str, loader: Callable[[], Any]) -> None:
        self._label = label
        self._loader = loader
        self._lock = threading.Lock()
        self._model: Any = None

    def get(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                logger.info("Loading %s", self._label)
                try:
                    self._model = self._loader()
                except Exception as exc:  # network, disk, incompatible weights, ...
                    logger.exception("Could not load %s", self._label)
                    raise IntegrationError(f"Could not load {self._label}") from exc
                logger.info("Loaded %s", self._label)
        return self._model

    def preload(self) -> None:
        def run() -> None:
            try:
                self.get()
            except IntegrationError:
                pass  # logged; the next real call retries and reports the error

        threading.Thread(target=run, name=f"preload-{self._label}", daemon=True).start()


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        cache_dir: str | None = None,
        max_seq_length: int = 2048,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size

        def load() -> Any:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device, cache_folder=cache_dir)
            model.max_seq_length = max_seq_length
            return model

        self._model = _LazyModel(f"embedding model {model_name}", load)

    def preload(self) -> None:
        self._model.preload()

    @property
    def dimension(self) -> int:
        return int(self._model.get().get_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._model.get()
        self._warn_on_truncation(model, texts)
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def _warn_on_truncation(self, model: Any, texts: Sequence[str]) -> None:
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return
        lengths = [len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]]
        too_long = [n for n in lengths if n > self.max_seq_length]
        if too_long:
            logger.warning(
                "%d of %d texts exceed %d tokens and are truncated (longest %d)",
                len(too_long),
                len(texts),
                self.max_seq_length,
                max(too_long),
            )


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        cache_dir: str | None = None,
        max_length: int = 1024,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

        def load() -> Any:
            from sentence_transformers import CrossEncoder

            return CrossEncoder(
                model_name, device=device, cache_folder=cache_dir, max_length=max_length
            )

        self._model = _LazyModel(f"reranker {model_name}", load)

    def preload(self) -> None:
        self._model.preload()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        import torch

        model = self._model.get()
        scores = model.predict(
            [(query, passage) for passage in passages],
            batch_size=self.batch_size,
            activation_fn=torch.nn.Sigmoid(),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]
