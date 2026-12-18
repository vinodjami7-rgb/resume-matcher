"""Search for better score weights using your labeled validation pairs (Day 7).

Usage:  python tune_weights.py

It tries many values of the two settings in scoring.py:
    W_COVERAGE  how much of the score comes from skill coverage
    SIM_FULL    the text similarity that counts as a "perfect" text score

For each combination it checks:
    1. Within every job, do scores follow good > medium > poor?  (required)
    2. How big is the smallest gap between neighbouring labels? (bigger is better)

WARNING: with few pairs, a search like this can OVERFIT, meaning it finds weights that
suit your examples but not new ones. Use 15+ pairs, prefer round numbers close to the
current settings, and only change scoring.py if the improvement is clear.
"""
from collections import defaultdict

from app import analyse
from scoring import SIM_FULL, W_COVERAGE, blend
from validation_data import JDS, RESUMES, PAIRS

RANK = {"good": 3, "medium": 2, "poor": 1}
ORDER = ["good", "medium", "poor"]


def collect():
    """Run analyse() once per pair and keep only what the formula needs."""
    rows = []
    for jd_key, resume_key, label in PAIRS:
        r = analyse(RESUMES[resume_key], JDS[jd_key])
        rows.append((jd_key, label, r["coverage"], r["similarity"]))
    return rows


def evaluate(rows, w_coverage, sim_full):
    scored = [(jd, label, round(100 * blend(cov, sim, w_coverage, sim_full)))
              for jd, label, cov, sim in rows]

    # 1) ordering inside each job description
    by_job = defaultdict(list)
    for jd, label, score in scored:
        by_job[jd].append((RANK[label], score))
    violations = 0                       # count pairs where a better label does NOT score higher
    for items in by_job.values():
        for rank_hi, score_hi in items:
            for rank_lo, score_lo in items:
                if rank_hi > rank_lo and score_hi <= score_lo:
                    violations += 1

    # 2) gaps between label averages
    groups = defaultdict(list)
    for _, label, score in scored:
        groups[label].append(score)
    avg = {label: sum(v) / len(v) for label, v in groups.items()}
    gaps = [avg[a] - avg[b] for a, b in zip(ORDER, ORDER[1:]) if a in avg and b in avg]
    margin = min(gaps) if gaps else 0.0
    return violations, margin, avg


def main():
    rows = collect()
    print(f"Pairs: {len(rows)}   (current settings: W_COVERAGE={W_COVERAGE}, "
          f"SIM_FULL={SIM_FULL})\n")

    results = []
    for w in [x / 100 for x in range(30, 91, 5)]:
        for s in [x / 100 for x in range(30, 71, 5)]:
            violations, margin, avg = evaluate(rows, w, s)
            results.append((violations, -margin, w, s, avg))
    results.sort()                                     # fewest violations, then biggest margin

    def show(tag, violations, margin, w, s, avg):
        print(f"{w:>6.2f}{s:>10.2f}{violations:>12}{margin:>9.1f}"
              f"{avg.get('good', 0):>7.1f}{avg.get('medium', 0):>8.1f}{avg.get('poor', 0):>7.1f}  {tag}")

    print(f"{'W_COV':>6}{'SIM_FULL':>10}{'violations':>12}{'min gap':>9}"
          f"{'good':>7}{'medium':>8}{'poor':>7}")
    print("-" * 59)
    cur_violations, cur_margin, cur_avg = evaluate(rows, W_COVERAGE, SIM_FULL)
    show("<- current", cur_violations, cur_margin, W_COVERAGE, SIM_FULL, cur_avg)
    print("-" * 59)
    for violations, neg_margin, w, s, avg in results[:8]:
        show("", violations, -neg_margin, w, s, avg)

    best = results[0]
    if best[0] > 0:
        print("\nNo setting orders every job correctly. Your pairs may be mislabeled, or "
              "the skill list is missing important skills. Check those pairs first.")
    else:
        print("\nTip: compare the current row with the top rows. If the gain in 'min gap' "
              "is small, keep the current settings. Simple, round numbers generalise better.")


if __name__ == "__main__":
    main()
    