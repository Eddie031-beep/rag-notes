"""Adaptador mínimo de FastEmbed para LlamaIndex.

FastEmbed corre en CPU con ONNX (sin torch), así que es ligero y no cuesta nada.
"""
from typing import Any, List

from fastembed import TextEmbedding
from llama_index.core.embeddings import BaseEmbedding
from pydantic import PrivateAttr


class FastEmbedEmbedding(BaseEmbedding):
    _model: Any = PrivateAttr()

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        super().__init__(model_name=model_name, **kwargs)
        self._model = TextEmbedding(model_name=model_name)

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)
