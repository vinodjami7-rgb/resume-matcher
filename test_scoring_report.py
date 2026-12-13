"""Tests for scoring.py and report.py.  Run with:  pytest -v"""
import csv
from io import StringIO

from report import build_markdown_report, build_skills_csv
from scoring import SIM_FULL, W_COVERAGE, blend

GROUPS = {"python": "Languages", "sql": "Languages", "docker": "Cloud & DevOps",
          "deep learning": "Data & ML"}

RES = {
    "similarity": 0.31, "coverage": 0.5,
    "matched": ["python", "sql"], "missing": ["deep learning", "docker"],
    "extra": ["tableau"], "gap_terms": ["pipelin", "deploy"],
}
RESCUED = {"deep learning": {"evidence": "Built models using neural networks",
                             "similarity": 0.61}}


# ------------------------------------------------------------ blend
def test_default_weights_are_what_the_docs_say():
    assert W_COVERAGE == 0.6 and SIM_FULL == 0.5


def test_blend_perfect_inputs_give_one():
    assert blend(1.0, 0.9) == 1.0


def test_blend_zero_inputs_give_zero():
    assert blend(0.0, 0.0) == 0.0


def test_blend_uses_only_similarity_when_coverage_is_none():
    assert blend(None, 0.25) == 0.5


def test_blend_matches_the_original_formula():
    # 0.6 * coverage + 0.4 * min(sim / 0.5, 1)
    assert abs(blend(0.5, 0.2) - (0.6 * 0.5 + 0.4 * 0.4)) < 1e-9


def test_blend_respects_custom_weights():
    assert abs(blend(1.0, 0.0, w_coverage=0.8) - 0.8) < 1e-9


def test_blend_similarity_is_capped_at_one():
    assert blend(0.0, 5.0) == 0.4


# ------------------------------------------------------------ markdown report
def test_report_has_all_main_sections():
    md = build_markdown_report(RES, 64, GROUPS, today="2026-01-01")
    for heading in ["# Resume Match Report", "## Summary", "## Matched skills",
                    "## Missing skills"]:
        assert heading in md
    assert "**Overall match:** 64%" in md
    assert "2026-01-01" in md


def test_report_groups_skills_by_category():
    md = build_markdown_report(RES, 64, GROUPS)
    assert "**Languages:** python, sql" in md
    assert "**Cloud & DevOps:** docker" in md


def test_report_lists_possibly_covered_with_evidence():
    md = build_markdown_report(RES, 70, GROUPS, rescued=RESCUED, semantic_score=0.55)
    assert "## Possibly covered" in md
    assert "Built models using neural networks" in md
    assert "**Semantic match:** 0.55" in md


def test_report_does_not_list_rescued_skill_as_missing():
    md = build_markdown_report(RES, 70, GROUPS, rescued=RESCUED)
    missing_section = md.split("## Missing skills")[1].split("##")[0]
    assert "deep learning" not in missing_section
    assert "docker" in missing_section


def test_report_handles_no_skills_in_job():
    res = {"similarity": 0.2, "coverage": None, "matched": [], "missing": [],
           "extra": [], "gap_terms": []}
    md = build_markdown_report(res, 40, GROUPS)
    assert "**Skill coverage:** n/a" in md
    assert "None detected." in md and "Nothing missing." in md


def test_report_includes_disclaimer():
    assert "not a hiring decision" in build_markdown_report(RES, 64, GROUPS)


# ------------------------------------------------------------ csv
def _rows(text):
    return list(csv.DictReader(StringIO(text)))


def test_csv_has_one_row_per_required_skill():
    rows = _rows(build_skills_csv(RES, GROUPS, RESCUED))
    assert len(rows) == 4
    status = {r["skill"]: r["status"] for r in rows}
    assert status == {"python": "matched", "sql": "matched",
                      "deep learning": "possibly covered", "docker": "missing"}


def test_csv_stores_evidence_and_similarity():
    rows = _rows(build_skills_csv(RES, GROUPS, RESCUED))
    dl = next(r for r in rows if r["skill"] == "deep learning")
    assert dl["evidence"] == "Built models using neural networks"
    assert dl["similarity"] == "0.61"


def test_csv_works_without_semantic_results():
    rows = _rows(build_skills_csv(RES, GROUPS))
    assert {r["status"] for r in rows} == {"matched", "missing"}
