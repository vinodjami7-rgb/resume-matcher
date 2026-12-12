"""Run the matcher on every labeled pair and summarise the results.

Usage:
    python validate.py              keyword + TF-IDF scoring only
    python validate.py --semantic   also compute the semantic-adjusted score (Day 6)

Creates validation_results.csv, a table you can paste into your README.
"""
import csv
import sys
from collections import defaultdict

from app import analyse
from validation_data import JDS, RESUMES, PAIRS

ORDER = ["good", "medium", "poor"]


def run(use_semantic=False):
    if use_semantic:
        import semantic
    rows = []
    for jd_key, resume_key, label in PAIRS:
        resume, jd = RESUMES[resume_key], JDS[jd_key]
        r = analyse(resume, jd)
        row = {
            "job": jd_key, "resume": resume_key, "label": label,
            "score": r["score"],
            "coverage": "" if r["coverage"] is None else round(r["coverage"] * 100),
            "similarity": round(r["similarity"], 2),
            "missing": len(r["missing"]),
        }
        if use_semantic:
            s = semantic.add_semantic(r, resume, jd)
            row["adjusted"] = s["adjusted_score"]
            row["rescued"] = len(s["rescued"])
        rows.append(row)
    return rows


def averages(rows, key="score"):
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row[key])
    return {label: sum(v) / len(v) for label, v in groups.items()}


def ordered(avg):
    return all(avg[a] > avg[b] for a, b in zip(ORDER, ORDER[1:]) if a in avg and b in avg)


def main():
    use_semantic = "--semantic" in sys.argv
    rows = run(use_semantic)

    header = f"{'job':<9}{'resume':<9}{'label':<8}{'score':>6}{'cov%':>6}{'sim':>6}{'missing':>9}"
    if use_semantic:
        header += f"{'adjusted':>10}{'rescued':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        line = (f"{r['job']:<9}{r['resume']:<9}{r['label']:<8}{r['score']:>6}"
                f"{str(r['coverage']):>6}{r['similarity']:>6}{r['missing']:>9}")
        if use_semantic:
            line += f"{r['adjusted']:>10}{r['rescued']:>9}"
        print(line)

    for key, title in [("score", "base score")] + ([("adjusted", "adjusted (semantic)")]
                                                   if use_semantic else []):
        avg = averages(rows, key)
        print(f"\nAverage {title} by label:")
        for label in ORDER:
            if label in avg:
                print(f"  {label:<7} {avg[label]:.1f}")
        print(f"Ordering good > medium > poor ({title}):", "PASS" if ordered(avg) else "FAIL")

    with open("validation_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved validation_results.csv")


if __name__ == "__main__":
    main()