"""The score formula, in one place (Day 7).

Both app.py and semantic.py use blend(), and tune_weights.py searches for better
values of the two settings below.
"""

# How much of the final score comes from skill coverage (the rest comes from text
# similarity). 0.6 means 60% skills, 40% text.
W_COVERAGE = 0.6

# TF-IDF cosine similarity between a resume and a job description is usually low
# (about 0.1 to 0.4 even for good matches). A similarity at or above SIM_FULL counts
# as a "perfect" text score of 1.0.
SIM_FULL = 0.5


def blend(coverage, similarity, w_coverage=W_COVERAGE, sim_full=SIM_FULL):
    """Combine skill coverage (0-1, or None) and text similarity (0-1) into a 0-1 score.

    coverage is None when the job description contains no known skills; in that case
    only the text similarity is used.
    """
    sim_scaled = min(similarity / sim_full, 1.0)
    if coverage is None:
        return sim_scaled
    return w_coverage * coverage + (1 - w_coverage) * sim_scaled
