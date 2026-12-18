"""Pinned Contriever with single-threaded HNSW inner-product search.

Encoding runs on ``ROUTEBENCH_DEVICE`` (default: GPU if PyTorch sees one, which
covers both CUDA and ROCm builds; otherwise CPU). HNSW search stays on CPU.
Set ``ROUTEBENCH_ALLOW_DOWNLOAD=1`` once to fetch the pinned weights.
"""

import os
from collections.abc import Mapping, Sequence
from typing import Any

CONTRIEVER = "facebook/contriever"
REVISION = "2bd46a25019aeea091fd42d1f0fd4801675cf699"


def default_device() -> str:
    import torch

    return os.environ.get("ROUTEBENCH_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


def local_only() -> bool:
    return os.environ.get("ROUTEBENCH_ALLOW_DOWNLOAD") != "1"


class DenseIndex:
    def __init__(self, passages: Mapping[str, str], *, device: str | None = None,
                 batch_size: int = 8) -> None:
        import hnswlib
        import numpy as np
        from transformers import AutoModel, AutoTokenizer

        self.pids = tuple(passages)
        if len(self.pids) < 5:
            raise ValueError("Dense search requires at least five passages")
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONTRIEVER, revision=REVISION, local_files_only=local_only(),
        )
        self.device = device or default_device()
        self.model = AutoModel.from_pretrained(
            CONTRIEVER, revision=REVISION, local_files_only=local_only(),
        ).eval().to(self.device)
        texts = list(passages.values())
        self.vectors = np.concatenate(
            [self.encode(texts[index:index + batch_size])
             for index in range(0, len(texts), batch_size)],
        )
        self.index = hnswlib.Index(space="ip", dim=self.vectors.shape[1])
        self.index.init_index(max_elements=len(self.pids), ef_construction=200, M=32, random_seed=42)
        self.index.add_items(self.vectors, np.arange(len(self.pids)), num_threads=1)
        self.index.set_ef(64)

    def encode(self, texts: Sequence[str]) -> Any:
        import torch

        inputs = self.tokenizer(list(texts), padding=True, truncation=True,
                                max_length=512, return_tensors="pt")
        device = getattr(self, "device", "cpu")
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).bool()
            pooled = hidden.masked_fill(~mask, 0).sum(1) / mask.sum(1)
            return pooled.float().cpu().numpy()

    def search(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        indices, distances = self.index.knn_query(self.encode([text]), k=k, num_threads=1)
        return [(self.pids[index], 1 - float(distance))
                for index, distance in zip(indices[0], distances[0], strict=True)]
