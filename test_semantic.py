"""Tests for semantic.py.

These tests use a FAKE encoder, so they run instantly and need no model download.
They test our logic (chunking, thresholds, scoring), not the quality of the real model.
Run with:  pytest -v
"""
import numpy as np

from app import analyse
from semantic import (
    add_semantic, find_semantic_matches, semantic_score, split_chunks,
)

# Each inner list is one "concept". Words in the same list mean the same thing.
CONCEPTS = [
    ["neural", "deep"],
    ["docker", "container", "containers", "containerized"],
    ["python"],
    ["menu", "kitchen"],
    ["sql", "queries"],
]


def fake_encode(texts):
    vectors = []
    for text in texts:
        words = text.lower().replace(",", " ").replace(".", " ").split()
        v = np.array([sum(w in c for w in words) for c in CONCEPTS] + [0.05], dtype=float)
        vectors.append(v / np.linalg.norm(v))
    return np.array(vectors)


# ------------------------------------------------------------ split_chunks
def test_split_on_newlines_and_sentences():
    text = "Built models with Python.\nManaged a small team\nWrote SQL queries daily."
    assert split_chunks(text) == [
        "Built models with Python.", "Managed a small team", "Wrote SQL queries daily."]


def test_split_drops_very_short_pieces():
    assert split_chunks("Skills\nPython\nBuilt models with Python every day") == [
        "Built models with Python every day"]


def test_split_caps_long_lines():
    long_line = " ".join(["word"] * 100)
    chunks = split_chunks(long_line, max_words=40)
    assert all(len(c.split()) <= 40 for c in chunks)
    assert len(chunks) == 3


def test_split_removes_bullet_characters():
    assert split_chunks("• Built models with Python") == ["Built models with Python"]


# ------------------------------------------------------------ find_semantic_matches
RESUME_CHUNKS = ["Built predictive models using neural networks",
                 "Managed weekly reports for the team"]


def test_similar_meaning_is_found_with_evidence():
    found = find_semantic_matches(["deep learning"], RESUME_CHUNKS, 0.45, fake_encode)
    assert "deep learning" in found
    assert found["deep learning"]["evidence"] == RESUME_CHUNKS[0]
    assert found["deep learning"]["similarity"] >= 0.45


def test_unrelated_skill_is_not_found():
    assert find_semantic_matches(["docker"], RESUME_CHUNKS, 0.45, fake_encode) == {}


def test_higher_threshold_is_stricter():
    # similarity here is close to 1, so only an impossible threshold rejects it
    assert find_semantic_matches(["deep learning"], RESUME_CHUNKS, 1.01, fake_encode) == {}


def test_empty_inputs_return_nothing():
    assert find_semantic_matches([], RESUME_CHUNKS, 0.45, fake_encode) == {}
    assert find_semantic_matches(["docker"], [], 0.45, fake_encode) == {}


# ------------------------------------------------------------ semantic_score
def test_related_resume_scores_higher_than_unrelated():
    jd = ["We need python and sql queries"]
    related = ["I wrote python and sql queries"]
    unrelated = ["I planned the kitchen menu"]
    assert (semantic_score(related, jd, fake_encode)
            > semantic_score(unrelated, jd, fake_encode))


def test_semantic_score_with_no_text_is_zero():
    assert semantic_score([], ["something here now"], fake_encode) == 0.0


# ------------------------------------------------------------ add_semantic
JD = "Requirements: deep learning and Python experience."
RESUME = "Built predictive models using neural networks. Also managed weekly reports for the team."


def test_add_semantic_rescues_synonym_and_raises_score():
    base = analyse(RESUME, JD)
    out = add_semantic(base, RESUME, JD, threshold=0.45, encode_fn=fake_encode)
    assert "deep learning" in base["missing"]
    assert "deep learning" in out["rescued"]
    assert "python" not in out["rescued"]
    assert out["adjusted_score"] > base["score"]


def test_add_semantic_does_not_change_the_original_result():
    base = analyse(RESUME, JD)
    before = dict(base)
    add_semantic(base, RESUME, JD, encode_fn=fake_encode)
    assert base == before


def test_adjusted_score_equals_base_when_jd_has_no_known_skills():
    resume = "I plan menus and manage kitchens every day."
    jd = "We need someone to plan menus and manage busy kitchens."
    base = analyse(resume, jd)
    out = add_semantic(base, resume, jd, encode_fn=fake_encode)
    assert out["adjusted_score"] == base["score"]
