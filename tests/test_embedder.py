from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from simple_rag.embedder import DEFAULT_MODEL_NAME, SentenceTransformerEmbedder
from simple_rag.interfaces import Embedder


def test_sentence_transformer_embedder_satisfies_protocol():
    with patch("simple_rag.embedder.SentenceTransformer") as ctor:
        ctor.return_value = MagicMock()
        assert isinstance(SentenceTransformerEmbedder(), Embedder)


def test_embed_empty_list_returns_empty_without_calling_encode():
    model = MagicMock()
    with patch("simple_rag.embedder.SentenceTransformer", return_value=model):
        embedder = SentenceTransformerEmbedder()

    assert embedder.embed([]) == []
    model.encode.assert_not_called()


def test_embed_converts_numpy_output_to_list_of_float_lists_in_order():
    model = MagicMock()
    model.encode.return_value = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32
    )
    with patch("simple_rag.embedder.SentenceTransformer", return_value=model) as ctor:
        embedder = SentenceTransformerEmbedder("fake-model")

    texts = ["a", "b", "c"]
    vectors = embedder.embed(texts)

    ctor.assert_called_once_with("fake-model")
    model.encode.assert_called_once_with(texts)
    assert vectors == [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert all(isinstance(x, float) for vector in vectors for x in vector)


@pytest.mark.slow
def test_real_model_returns_equal_length_deterministic_vectors():
    embedder = SentenceTransformerEmbedder(DEFAULT_MODEL_NAME)
    texts = ["hello", "world"]

    first = embedder.embed(texts)
    second = embedder.embed(texts)

    assert len(first) == 2
    assert len(first[0]) == len(first[1]) > 0
    assert first == second
    assert first[0] != first[1]
