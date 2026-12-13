"""Robustness tests (Day 8): messy PDF text, huge input, non-English text, caching.
Run with:  pytest -v
"""
import time

import numpy as np

import semantic
from app import (
    MAX_WORDS, analyse, check_inputs, clean, normalize_text, prepare_text,
    truncate_words,
)

JD = ("We need Python, SQL, Docker and AWS experience plus good communication skills, "
      "working in agile teams every single day on real products for real customers. "
      "You will build reliable services, review code with colleagues and help us "
      "improve our tools.")
HINDI = "मैं एक सॉफ्टवेयर इंजीनियर हूँ " * 10


# ------------------------------------------------------------ normalize_text
def test_ligatures_are_repaired():
    assert normalize_text("Experience in \ufb01nance and \ufb02ow") == "Experience in finance and flow"


def test_hyphenated_line_breaks_are_joined():
    assert normalize_text("Handled the deploy-\nment of services") == "Handled the deployment of services"


def test_real_hyphens_inside_a_line_are_kept():
    assert normalize_text("Used scikit-learn and tf-idf") == "Used scikit-learn and tf-idf"


def test_soft_hyphens_and_nbsp_are_cleaned():
    assert normalize_text("Py\u00adthon\u00a0\u00a0and   SQL") == "Python and SQL"


def test_windows_line_endings_become_newlines():
    assert normalize_text("line one\r\nline two") == "line one\nline two"


def test_many_blank_lines_are_collapsed():
    assert normalize_text("a b c\n\n\n\n\nd e f") == "a b c\n\nd e f"


# ------------------------------------------------------------ truncate_words
def test_short_text_is_not_truncated():
    text, cut = truncate_words("one two three", limit=10)
    assert (text, cut) == ("one two three", False)


def test_long_text_is_truncated_to_the_limit():
    text, cut = truncate_words(" ".join(["w"] * 100), limit=40)
    assert cut is True and len(text.split()) == 40


def test_truncation_keeps_line_breaks():
    text, _ = truncate_words("a b\nc d\ne f", limit=4)
    assert text == "a b\nc d"


def test_prepare_text_caps_a_huge_single_word():
    text, cut = prepare_text("a" * 500000)
    assert cut is True and len(text) <= 60000


# ------------------------------------------------------------ check_inputs
def test_check_inputs_accepts_normal_text():
    assert check_inputs(JD, JD) is None


def test_check_inputs_flags_short_resume():
    assert "resume is too short" in check_inputs("too short", JD)


def test_check_inputs_flags_short_job_description():
    assert "job description is too short" in check_inputs(JD, "too short")


def test_check_inputs_flags_non_english_text():
    message = check_inputs(HINDI, JD)
    assert message is not None and "English" in message


def test_check_inputs_flags_text_without_letters():
    numbers = " ".join(str(i) for i in range(60))
    assert "No readable words" in check_inputs(numbers, JD)


# ------------------------------------------------------------ analyse never crashes
def test_analyse_survives_two_texts_without_words():
    # Used to be at risk of "empty vocabulary" errors from scikit-learn
    result = analyse(HINDI, HINDI)
    assert result["similarity"] == 0.0 and 0 <= result["score"] <= 100


def test_analyse_survives_emoji_and_symbols():
    assert 0 <= analyse("🙂🚀 " * 40, JD)["score"] <= 100


def test_identical_text_scores_100():
    assert analyse(JD, JD)["score"] == 100


# ------------------------------------------------------------ speed
def test_clean_is_fast_on_long_text_without_spaces():
    # Regression test: an old regex took ~9 seconds here.
    start = time.time()
    clean("a" * 100000)
    assert time.time() - start < 1.0


def test_whole_pipeline_is_fast_on_hostile_input():
    text, _ = prepare_text("a" * 100000)
    start = time.time()
    analyse(text, JD)
    assert time.time() - start < 3.0


def test_clean_removes_emails_and_links():
    assert clean("Mail me@x.com see https://x.com/a and www.site.org Python") == "mail see and python"


# ------------------------------------------------------------ semantic caching
class CountingModel:
    """Pretends to be the embedding model and counts how much text it embeds."""
    def __init__(self):
        self.embedded = []

    def encode(self, texts, **kwargs):
        self.embedded.extend(texts)
        out = []
        for t in texts:
            v = np.zeros(semantic.EMBED_DIM)
            v[len(t) % semantic.EMBED_DIM] = 1.0
            out.append(v)
        return np.array(out)


def test_encode_embeds_each_text_only_once(monkeypatch=None):
    model = CountingModel()
    original_get_model, original_cache = semantic.get_model, dict(semantic._cache)
    semantic.get_model = lambda: model
    semantic._cache.clear()
    try:
        semantic.encode(["alpha beta", "gamma delta"])
        semantic.encode(["alpha beta", "gamma delta", "new text here"])
        assert model.embedded == ["alpha beta", "gamma delta", "new text here"]
    finally:
        semantic.get_model = original_get_model
        semantic._cache.clear()
        semantic._cache.update(original_cache)


def test_encode_of_nothing_returns_empty_array():
    assert semantic.encode([]).shape[0] == 0


def test_add_semantic_limits_how_many_lines_are_embedded():
    sizes = []

    def spy_encode(texts):
        sizes.append(len(texts))
        return np.ones((len(texts), 4)) / 2.0

    lots = "\n".join(f"line number {i} about python work" for i in range(1000))
    res = analyse("python " * 40, JD)
    semantic.add_semantic(res, lots, lots, encode_fn=spy_encode)
    assert max(sizes) <= semantic.MAX_CHUNKS
