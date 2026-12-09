"""Checks that the score ranks good > medium > poor fits for every job description."""
from app import analyse
from validation_data import JDS, RESUMES, PAIRS

RANK = {"good": 3, "medium": 2, "poor": 1}


def scores_by_job():
    result = {}
    for jd_key, resume_key, label in PAIRS:
        score = analyse(RESUMES[resume_key], JDS[jd_key])["score"]
        result.setdefault(jd_key, []).append((RANK[label], score, label))
    return result


def test_scores_follow_labels_within_each_job():
    for jd_key, items in scores_by_job().items():
        items.sort(reverse=True)  # best label first
        scores = [score for _, score, _ in items]
        assert scores == sorted(scores, reverse=True), (
            f"Scores for job '{jd_key}' are not ordered good > medium > poor: {items}")


def test_good_fits_score_at_least_60():
    for jd_key, resume_key, label in PAIRS:
        if label == "good":
            assert analyse(RESUMES[resume_key], JDS[jd_key])["score"] >= 60


def test_poor_fits_score_below_30():
    for jd_key, resume_key, label in PAIRS:
        if label == "poor":
            assert analyse(RESUMES[resume_key], JDS[jd_key])["score"] < 30