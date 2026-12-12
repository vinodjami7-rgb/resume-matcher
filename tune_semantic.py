"""Find a good similarity threshold for semantic matching.

Usage:  python tune_semantic.py
Needs:  pip install sentence-transformers   (first run downloads the model, ~90 MB)

Each example is (skill, resume sentence, should_it_count_as_a_match).
Add your own examples from real resumes. 10-20 examples make the result more reliable.
"""
import semantic

EXAMPLES = [
    # clearly the same skill, different wording  -> True
    ("deep learning", "Built predictive models using neural networks", True),
    ("machine learning", "Trained classification models on customer data", True),
    ("sql", "Wrote queries to extract data from relational databases", True),
    ("docker", "Containerized services and deployed them to production", True),
    ("communication", "Presented findings to clients and senior stakeholders", True),
    ("project management", "Led a team of five and delivered the project on schedule", True),
    ("data visualization", "Created charts and dashboards to explain trends", True),
    # related technology but NOT the same skill     -> False
    ("kubernetes", "Packaged applications with Docker", False),
    ("aws", "Deployed services on Azure", False),
    ("tableau", "Wrote SQL queries for monthly reports", False),
    # unrelated                                      -> False
    ("python", "Managed kitchen staff and planned menus", False),
    ("react", "Negotiated contracts with suppliers", False),
    ("deep learning", "Organised team events and office parties", False),
]


def main():
    sims = []
    for skill, sentence, expected in EXAMPLES:
        s = float(semantic.encode([semantic.TEMPLATE.format(skill=skill)])[0]
                  @ semantic.encode([sentence])[0])
        sims.append((s, skill, sentence, expected))

    print(f"{'sim':>5}  {'expect':<7} skill  <-  sentence")
    print("-" * 78)
    for s, skill, sentence, expected in sorted(sims, reverse=True):
        print(f"{s:5.2f}  {str(expected):<7} {skill}  <-  {sentence}")

    best = None
    for t in [x / 100 for x in range(20, 81)]:
        correct = sum((s >= t) == expected for s, _, _, expected in sims)
        if best is None or correct > best[0]:
            best = (correct, [t])
        elif correct == best[0]:
            best[1].append(t)
    correct, ts = best
    print(f"\nBest accuracy: {correct}/{len(sims)} at thresholds {ts[0]:.2f} to {ts[-1]:.2f}")
    print(f"Suggested threshold: {ts[len(ts) // 2]:.2f}")
    print("Set it as DEFAULT_THRESHOLD in semantic.py (and re-run validate.py).")


if __name__ == "__main__":
    main()

