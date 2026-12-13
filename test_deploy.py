"""Tests for the Day 9 deployment changes.  Run with:  pytest -v"""
import sys
import types

import numpy as np

import semantic
from app import analyse, check_inputs
from samples import SAMPLE_JD, SAMPLE_RESUME


# ------------------------------------------------------------ sample texts
def test_samples_pass_the_input_checks():
    assert check_inputs(SAMPLE_RESUME, SAMPLE_JD) is None


def test_samples_give_an_interesting_demo():
    r = analyse(SAMPLE_RESUME, SAMPLE_JD)
    assert r["matched"], "the demo should show some matched skills"
    assert r["missing"], "the demo should show some missing skills"
    assert "deep learning" in r["missing"]      # lets semantic matching shine in the demo
    assert 20 <= r["score"] <= 80


# ------------------------------------------------------------ backend selection
def with_installed(modules, fn):
    """Run fn() while pretending that only `modules` are installed."""
    original = semantic.importlib.util.find_spec
    semantic.importlib.util.find_spec = lambda name: object() if name in modules else None
    try:
        return fn()
    finally:
        semantic.importlib.util.find_spec = original


def test_backend_prefers_sentence_transformers():
    assert with_installed({"sentence_transformers", "fastembed"},
                          semantic.backend_name) == "sentence-transformers"


def test_backend_falls_back_to_fastembed():
    assert with_installed({"fastembed"}, semantic.backend_name) == "fastembed"


def test_no_backend_means_semantic_is_unavailable():
    assert with_installed(set(), semantic.backend_name) is None
    assert with_installed(set(), semantic.is_available) is False


# ------------------------------------------------------------ fastembed wrapper
def test_fastembed_wrapper_returns_unit_length_vectors():
    class FakeTextEmbedding:
        def __init__(self, model_name):
            self.model_name = model_name

        def embed(self, texts):                       # a generator, like the real one
            for i, _ in enumerate(texts):
                yield np.array([3.0, 4.0, 0.0]) * (i + 1)

    fake_module = types.ModuleType("fastembed")
    fake_module.TextEmbedding = FakeTextEmbedding
    sys.modules["fastembed"] = fake_module
    try:
        model = semantic._FastEmbedModel()
        assert model._model.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        vecs = model.encode(["one", "two"], normalize_embeddings=True, show_progress_bar=False)
        assert vecs.shape == (2, 3)
        assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    finally:
        del sys.modules["fastembed"]


def test_fastembed_wrapper_handles_all_zero_vectors():
    class ZeroEmbedding:
        def __init__(self, model_name):
            pass

        def embed(self, texts):
            for _ in texts:
                yield np.zeros(3)

    fake_module = types.ModuleType("fastembed")
    fake_module.TextEmbedding = ZeroEmbedding
    sys.modules["fastembed"] = fake_module
    try:
        vecs = semantic._FastEmbedModel().encode(["x"])
        assert not np.isnan(vecs).any()
    finally:
        del sys.modules["fastembed"]


# ------------------------------------------------------------ validation data
def test_validation_data_loads_without_a_private_file():
    import validation_data
    assert len(validation_data.PAIRS) >= 9
    for jd_key, resume_key, label in validation_data.PAIRS:
        assert jd_key in validation_data.JDS and resume_key in validation_data.RESUMES
        assert label in {"good", "medium", "poor"}
