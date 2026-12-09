from app import analyse

JD = """We are hiring a Machine Learning Engineer. Requirements: strong Python and SQL
skills, experience with machine learning, deep learning, TensorFlow or PyTorch, and NLP.
Experience with AWS, Docker, and Kubernetes is required. Familiarity with pandas, numpy,
and scikit-learn. Knowledge of Git and CI/CD pipelines. Good communication skills and
ability to work in an agile team."""

STRONG = """ML engineer with 4 years of experience. Built NLP and deep learning models in
Python using PyTorch and TensorFlow. Strong SQL, pandas, numpy and scikit-learn. Deployed
models on AWS using Docker and Kubernetes with CI/CD pipelines in Jenkins. Daily use of Git.
Worked in an agile team with strong communication skills."""

MEDIUM = """Data analyst with 2 years of experience. Skills: Python, SQL, pandas, numpy,
Excel, Tableau, data visualization and statistics. Built dashboards for sales reporting and
automated reports using Python scripts. Used Git for version control. Completed a machine
learning project using scikit-learn to predict customer churn. Good communication and teamwork."""

WEAK = """Experienced restaurant manager with 8 years in hospitality. Managed kitchen staff,
planned menus, controlled food costs and improved customer satisfaction. Strong leadership
and communication skills. Handled scheduling, inventory and supplier negotiations."""

for name, resume in [("STRONG", STRONG), ("MEDIUM", MEDIUM), ("WEAK", WEAK)]:
    r = analyse(resume, JD)
    print(f"=== {name} ===")
    print("score      :", r["score"])
    print("similarity :", round(r["similarity"], 2))
    print("coverage   :", None if r["coverage"] is None else round(r["coverage"], 2))
    print("matched    :", r["matched"])
    print("missing    :", r["missing"])
    print()
    print("=== WEIGHT EXPERIMENT ===")
for w_cov in [0.4, 0.6, 0.8]:
    row = []
    for name, resume in [("STRONG", STRONG), ("MEDIUM", MEDIUM), ("WEAK", WEAK)]:
        r = analyse(resume, JD)
        sim_scaled = min(r["similarity"] / 0.5, 1.0)
        score = w_cov * r["coverage"] + (1 - w_cov) * sim_scaled
        row.append(f"{name}={round(score * 100)}")
    print(f"coverage weight {w_cov}:", "  ".join(row))