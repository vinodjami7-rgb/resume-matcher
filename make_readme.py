"""Create README.md with YOUR real numbers filled in.

Usage (from the project folder, with your venv active):

    python make_readme.py --link https://YOUR-APP.streamlit.app --repo https://github.com/YOUR-USERNAME/resume-matcher.git

It runs the validation, the timing and the weight comparison on your machine, counts your
tests, and writes README.md from README_template.md. Nothing is invented: every number
comes from running your code. Run it again whenever you change something.

Optional: save a screenshot as screenshot.png in this folder first and it is added too.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict

import tune_weights
import validate
from app import analyse
from scoring import SIM_FULL, W_COVERAGE
from validation_data import JDS, RESUMES

ORDER = ["good", "medium", "poor"]
RANK = {"good": 3, "medium": 2, "poor": 1}


# ---------------------------------------------------------------- measurements
def jobs_out_of_order(rows, key):
    """Return (number of jobs checked, list of jobs where a better label did not score higher)."""
    by_job = defaultdict(list)
    for row in rows:
        by_job[row["job"]].append((RANK[row["label"]], row[key]))
    bad = []
    for job, items in by_job.items():
        if any(r_hi > r_lo and s_hi <= s_lo
               for r_hi, s_hi in items for r_lo, s_lo in items):
            bad.append(job)
    return len(by_job), bad


def validation_section():
    """Returns (number of pairs, markdown table, sentence about ordering)."""
    try:
        rows = validate.run(use_semantic=True)
        with_semantic = True
    except Exception as err:                      # model missing, no internet, ...
        print(f"  (semantic matching could not run: {err})")
        rows = validate.run(use_semantic=False)
        with_semantic = False

    base = validate.averages(rows, "score")
    adjusted = validate.averages(rows, "adjusted") if with_semantic else {}
    counts = {label: sum(r["label"] == label for r in rows) for label in ORDER}

    if with_semantic:
        lines = ["| Label | Pairs | Average score | With semantic matching |",
                 "|-------|-------|---------------|------------------------|"]
    else:
        lines = ["| Label | Pairs | Average score |", "|-------|-------|---------------|"]
    for label in ORDER:
        if counts[label] == 0:
            continue
        row = f"| {label} | {counts[label]} | {base[label]:.0f} |"
        if with_semantic:
            row += f" {adjusted[label]:.0f} |"
        lines.append(row)
    table = "\n".join(lines)
    if not with_semantic:
        table += "\n\n*Semantic scores were not measured for this table.*"

    n_jobs, bad = jobs_out_of_order(rows, "score")
    if bad:
        sentence = (f"In {len(bad)} of {n_jobs} job descriptions the scores did **not** "
                    f"follow the labels ({', '.join(bad)}); see the limitations below.")
    else:
        sentence = f"Within each of the {n_jobs} job descriptions, scores followed the labels."
    if with_semantic:
        n_jobs2, bad2 = jobs_out_of_order(rows, "adjusted")
        if bad2:
            sentence += (f" With semantic matching, {len(bad2)} of {n_jobs2} job descriptions "
                         "were out of order.")
        else:
            sentence += " This also held with semantic matching."
    return len(rows), table, sentence


def timing_text():
    resume, jd = RESUMES["ml"], JDS["ml"]
    analyse(resume, jd)                            # warm-up
    runs = []
    for _ in range(7):
        start = time.perf_counter()
        analyse(resume, jd)
        runs.append((time.perf_counter() - start) * 1000)
    return f"about {statistics.median(runs):.0f} ms per analysis (keyword + TF-IDF part, median of 7 runs)"


def weights_text(n_pairs):
    rows = tune_weights.collect()
    ws = [x / 100 for x in range(30, 91, 5)]
    ss = [x / 100 for x in range(30, 71, 5)]
    results = []
    for w in ws:
        for s in ss:
            violations, margin, _ = tune_weights.evaluate(rows, w, s)
            results.append((violations, -margin, w, s))
    results.sort()
    best_v, best_neg, best_w, best_s = results[0]
    cur_v, cur_margin, _ = tune_weights.evaluate(rows, W_COVERAGE, SIM_FULL)

    text = (f"Final settings: {W_COVERAGE:.0%} skill coverage and {1 - W_COVERAGE:.0%} text "
            f"similarity, with a text similarity of {SIM_FULL} counting as a perfect text "
            f"score. I compared {len(results)} combinations with `tune_weights.py` on "
            f"{n_pairs} labeled pairs.")
    if (best_w, best_s) == (W_COVERAGE, SIM_FULL) or (
            cur_v == best_v and cur_margin >= -best_neg - 1e-9):
        text += " These settings were as good as any combination the search found."
    else:
        text += (f" The top combination (W_COVERAGE={best_w}, SIM_FULL={best_s}) had a "
                 f"smallest gap between label averages of {-best_neg:.1f} points versus "
                 f"{cur_margin:.1f} for the current settings. With only {n_pairs} pairs such "
                 "a difference may not generalise, so the current settings are kept.")
    return text


def count_tests():
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"],
                             capture_output=True, text=True, timeout=120).stdout
        match = re.search(r"(\d+) tests? collected", out) or re.search(r"(\d+) tests?", out)
        if match:
            return f"{match.group(1)} tests"
    except Exception:
        pass
    return "the full test suite"


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Generate README.md with real numbers.")
    parser.add_argument("--link", required=True, help="your live app URL")
    parser.add_argument("--repo", required=True, help="your GitHub clone URL (ends in .git)")
    parser.add_argument("--template", default="README_template.md")
    parser.add_argument("--output", default="README.md")
    args = parser.parse_args()

    print("Measuring (this can take a minute)...")
    n_pairs, table, order_sentence = validation_section()
    print("  validation done")
    timing = timing_text()
    weights = weights_text(n_pairs)
    n_tests = count_tests()
    print("  timing, weights and tests done")

    screenshot = ("![App screenshot](screenshot.png)" if os.path.exists("screenshot.png")
                  else "")
    repo_dir = os.path.basename(args.repo.rstrip("/")).removesuffix(".git") or "resume-matcher"

    values = {
        "LIVE_LINK": args.link, "SCREENSHOT": screenshot, "N_PAIRS": str(n_pairs),
        "VALIDATION_TABLE": table, "ORDER_SENTENCE": order_sentence, "TIMING": timing,
        "WEIGHTS": weights, "N_TESTS": n_tests, "CLONE_URL": args.repo, "REPO_DIR": repo_dir,
    }
    text = open(args.template, encoding="utf-8").read()
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    leftover = re.findall(r"\{\{[A-Z_]+\}\}", text)
    if leftover:
        sys.exit(f"Template placeholders left unfilled: {leftover}")
    text = re.sub(r"\n{3,}", "\n\n", text)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nWrote {args.output}. Open it and read it through.")
    if not screenshot:
        print("Tip: save a screenshot as screenshot.png here and run this again to add it.")


if __name__ == "__main__":
    main()
    