"""Unit tests. Run with:  pytest -v"""
import pytest

from app import (
    MAX_MB, analyse, category_coverage, extract_text, find_skills,
    normalise_aliases, tfidf_similarity, tokenize,
)


# ------------------------------------------------------------ find_skills
def test_finds_basic_skills():
    assert find_skills("I know Python and SQL") == {"python", "sql"}


def test_is_case_insensitive():
    assert find_skills("PYTHON, Python, python") == {"python"}


def test_aliases_map_to_canonical_names():
    found = find_skills("I use ML, sklearn and Postgres")
    assert {"machine learning", "scikit-learn", "postgresql"} <= found


def test_java_is_not_found_inside_javascript():
    assert find_skills("I write JavaScript") == {"javascript"}


def test_node_js_is_not_rewritten_to_javascript():
    # Regression test for the bug fixed on Day 4
    assert find_skills("Backend in Node.js") == {"node.js"}


def test_symbols_in_skill_names():
    assert find_skills("C++ and C# developer") == {"c++", "c#"}


def test_go_and_r_need_capital_letters():
    assert find_skills("Experience with Go and R") == {"go", "r"}
    assert find_skills("go the extra mile") == set()


def test_r_and_d_is_not_the_r_language():
    assert find_skills("Worked in R&D on Python tools") == {"python"}


def test_excel_as_a_verb_is_ignored():
    assert find_skills("Candidates who excel in a fast-paced team") == set()
    assert find_skills("Advanced Excel skills") == {"excel"}


def test_empty_text_has_no_skills():
    assert find_skills("") == set()


# ------------------------------------------------------------ preprocessing
def test_js_alias_does_not_touch_node_js():
    assert "node.js" in normalise_aliases("Node.js developer")


def test_tokenize_removes_stopwords_and_keeps_symbols():
    tokens = tokenize("The C++ developer and the engineer")
    assert "the" not in tokens and "and" not in tokens
    assert any(t.startswith("c++") for t in tokens)


# ------------------------------------------------------------ similarity
def test_identical_texts_are_almost_identical():
    text = "python sql pandas machine learning data analysis"
    assert tfidf_similarity(text, text) > 0.99


def test_unrelated_texts_have_zero_similarity():
    a = "python sql pandas machine learning data analysis"
    b = "chef cooking restaurant kitchen menu"
    assert tfidf_similarity(a, b) == 0


def test_similarity_is_symmetric():
    a = "python sql pandas machine learning"
    b = "python docker kubernetes machine learning"
    assert abs(tfidf_similarity(a, b) - tfidf_similarity(b, a)) < 1e-9


# ------------------------------------------------------------ analyse
JD = "We need Python, SQL, Docker and AWS experience plus good communication skills."


def test_perfect_match_has_no_missing_skills():
    r = analyse("I know Python, SQL, Docker, AWS and have communication skills.", JD)
    assert r["missing"] == []
    assert r["coverage"] == 1.0


def test_missing_skills_are_reported():
    r = analyse("I know Python and SQL only.", JD)
    assert set(r["missing"]) == {"docker", "aws", "communication"}
    assert set(r["matched"]) == {"python", "sql"}


def test_extra_skills_are_reported():
    r = analyse("Python, SQL, Docker, AWS, communication and also Tableau.", JD)
    assert "tableau" in r["extra"]


def test_score_is_between_0_and_100():
    for resume in ["Python SQL Docker AWS communication", "chef kitchen menu", "x"]:
        assert 0 <= analyse(resume, JD)["score"] <= 100


def test_better_resume_scores_higher():
    good = analyse("Python, SQL, Docker, AWS and strong communication.", JD)["score"]
    poor = analyse("Restaurant manager who planned menus and managed kitchen staff.", JD)["score"]
    assert good > poor


def test_job_without_known_skills_falls_back_to_similarity():
    r = analyse("I plan menus and manage kitchens every day.",
                "We need someone to plan menus and manage busy kitchens.")
    assert r["coverage"] is None
    assert 0 <= r["score"] <= 100


# ------------------------------------------------------------ charts data
def test_category_coverage_percentages():
    cov = category_coverage({"python", "sql"}, {"aws", "docker", "kubernetes"})
    assert cov["Languages"] == 100
    assert cov["Cloud & DevOps"] == 0


def test_category_coverage_skips_unused_categories():
    cov = category_coverage({"python"}, set())
    assert list(cov.keys()) == ["Languages"]


# ------------------------------------------------------------ file reading
class FakeUpload:
    """Pretends to be a Streamlit uploaded file."""
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def getvalue(self):
        return self._data


def test_reads_txt_files():
    assert extract_text(FakeUpload("cv.txt", b"hello world")) == "hello world"


def test_rejects_files_that_are_too_large():
    big = FakeUpload("cv.txt", b"x" * (MAX_MB * 1024 * 1024 + 1))
    with pytest.raises(ValueError):
        extract_text(big)