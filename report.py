"""Build a downloadable report from an analysis result (Day 7).

No Streamlit in here, so it is easy to test. app.py passes in the data.
"""
import csv
from datetime import date
from io import StringIO


def _by_category(skills, groups):
    """Group a list of skills by category, e.g. {'Languages': ['python', 'sql']}."""
    result = {}
    for skill in skills:
        result.setdefault(groups.get(skill, "Other"), []).append(skill)
    return dict(sorted(result.items()))


def build_markdown_report(res, score, groups, rescued=None, semantic_score=None,
                          today=None) -> str:
    """res: the dict from analyse(). score: the overall % to display.
    groups: {skill: category}. rescued: {skill: {"evidence", "similarity"}}."""
    rescued = rescued or {}
    still_missing = [s for s in res["missing"] if s not in rescued]
    coverage = "n/a" if res["coverage"] is None else f"{res['coverage'] * 100:.0f}%"

    lines = [
        "# Resume Match Report",
        f"_Generated {today or date.today().isoformat()}_",
        "",
        "## Summary",
        f"- **Overall match:** {score}%",
        f"- **Skill coverage:** {coverage}",
        f"- **Text similarity (TF-IDF cosine):** {res['similarity']:.2f}",
    ]
    if semantic_score is not None:
        lines.append(f"- **Semantic match:** {semantic_score:.2f}")

    lines += ["", "## Matched skills"]
    if res["matched"]:
        for cat, skills in _by_category(res["matched"], groups).items():
            lines.append(f"- **{cat}:** {', '.join(skills)}")
    else:
        lines.append("- None detected.")

    lines += ["", "## Missing skills (worth adding if you really have them, or learning)"]
    if still_missing:
        for cat, skills in _by_category(still_missing, groups).items():
            lines.append(f"- **{cat}:** {', '.join(skills)}")
    else:
        lines.append("- Nothing missing.")

    if rescued:
        lines += ["", "## Possibly covered (similar wording found)",
                  "_These are guesses based on meaning. Check them yourself._"]
        for skill, info in rescued.items():
            lines.append(f'- **{skill}**: "{info["evidence"]}" (similarity {info["similarity"]:.2f})')

    if res.get("gap_terms"):
        lines += ["", "## Other important job-description terms not in the resume",
                  ", ".join(res["gap_terms"])]

    if res.get("extra"):
        lines += ["", "## Skills on the resume that the job did not ask for",
                  ", ".join(res["extra"])]

    lines += ["", "---",
              "_Automated estimate based on keywords and text similarity. "
              "It is a guide for improving your resume, not a hiring decision._", ""]
    return "\n".join(lines)


def build_skills_csv(res, groups, rescued=None) -> str:
    """One row per skill the job asks for: matched, possibly covered, or missing."""
    rescued = rescued or {}
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(["skill", "category", "status", "evidence", "similarity"])
    for skill in res["matched"]:
        writer.writerow([skill, groups.get(skill, "Other"), "matched", "", ""])
    for skill in res["missing"]:
        if skill in rescued:
            info = rescued[skill]
            writer.writerow([skill, groups.get(skill, "Other"), "possibly covered",
                             info["evidence"], info["similarity"]])
        else:
            writer.writerow([skill, groups.get(skill, "Other"), "missing", "", ""])
    return out.getvalue()

