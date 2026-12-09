"""Run the matcher on every labeled pair and summarise the results.

Usage:  python validate.py
Creates validation_results.csv, a table you can paste into your README.
"""
import csv
from collections import defaultdict

from app import analyse
from validation_data import JDS, RESUMES, PAIRS

ORDER = ["good", "medium", "poor"]


def run():
    rows = []
    for jd_key, resume_key, label in PAIRS:
        r = analyse(RESUMES[resume_key], JDS[jd_key])
        rows.append({
            "job": jd_key, "resume": resume_key, "label": label,
            "score": r["score"],
            "coverage": "" if r["coverage"] is None else round(r["coverage"] * 100),
            "similarity": round(r["similarity"], 2),
            "missing": len(r["missing"]),
        })
    return rows


def averages(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row["score"])
    return {label: sum(v) / len(v) for label, v in groups.items()}


def main():
    rows = run()

    print(f"{'job':<9}{'resume':<9}{'label':<8}{'score':>6}{'cov%':>6}{'sim':>6}{'missing':>9}")
    print("-" * 53)
    for r in rows:
        print(f"{r['job']:<9}{r['resume']:<9}{r['label']:<8}{r['score']:>6}"
              f"{str(r['coverage']):>6}{r['similarity']:>6}{r['missing']:>9}")

    avg = averages(rows)
    print("\nAverage score by label:")
    for label in ORDER:
        if label in avg:
            print(f"  {label:<7} {avg[label]:.1f}")

    ok = all(avg[a] > avg[b] for a, b in zip(ORDER, ORDER[1:]) if a in avg and b in avg)
    print("\nOrdering good > medium > poor:", "PASS" if ok else "FAIL")

    with open("validation_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved validation_results.csv")


if __name__ == "__main__":
    main()
    