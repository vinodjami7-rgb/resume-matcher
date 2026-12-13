"""Labeled resume / job-description pairs used to validate the app.

Each pair has a label you decide: "good", "medium" or "poor" fit.
The starter labels below are a first draft. Re-label them with your OWN judgment,
and add real pairs (see PAIRS at the bottom).
"""

JDS = {
    "ml": """We are hiring a Machine Learning Engineer. Requirements: strong Python and SQL
skills, experience with machine learning, deep learning, TensorFlow or PyTorch, and NLP.
Experience with AWS, Docker, and Kubernetes is required. Familiarity with pandas, numpy,
and scikit-learn. Knowledge of Git and CI/CD pipelines. Good communication skills and
ability to work in an agile team.""",

    "web": """We are looking for a Full Stack Developer to build web applications. You will
work with JavaScript, TypeScript, React and Node.js to create responsive interfaces and
REST APIs. Experience with PostgreSQL, Docker and AWS is required. You should be
comfortable using Git, writing unit tests with Jest, and working in an agile team with
strong communication skills.""",

    "analyst": """We are hiring a Data Analyst to support our business teams. You will write
SQL queries, build dashboards in Tableau or Power BI, and analyze data with Excel and Python
using pandas. Knowledge of statistics and data visualization is required. You will present
findings to stakeholders, so strong communication and stakeholder management skills are
important.""",
}

RESUMES = {
    "ml": """ML engineer with 4 years of experience. Built NLP and deep learning models in
Python using PyTorch and TensorFlow. Strong SQL, pandas, numpy and scikit-learn. Deployed
models on AWS using Docker and Kubernetes with CI/CD pipelines in Jenkins. Daily use of Git.
Worked in an agile team with strong communication skills.""",

    "web": """Full stack developer with 3 years of experience building web apps. Proficient in
JavaScript, TypeScript, React and Node.js. Designed REST APIs, stored data in PostgreSQL and
deployed containers with Docker on AWS. Wrote unit tests with Jest and used Git daily.
Worked in an agile team and communicated progress to clients.""",

    "analyst": """Data analyst with 3 years of experience. Wrote complex SQL queries and built
dashboards in Tableau and Power BI for sales and marketing teams. Cleaned and analyzed data
using Excel and Python with pandas, applying statistics and data visualization. Presented
insights to stakeholders and showed strong communication and stakeholder management.""",

    "chef": """Experienced restaurant manager with 8 years in hospitality. Managed kitchen staff,
planned menus, controlled food costs and improved customer satisfaction. Strong leadership
and communication skills. Handled scheduling, inventory and supplier negotiations.""",
}

# (job description key, resume key, label)
PAIRS = [
    ("ml", "ml", "good"),
    ("ml", "analyst", "medium"),
    ("ml", "chef", "poor"),

    ("web", "web", "good"),
    ("web", "ml", "medium"),
    ("web", "chef", "poor"),

    ("analyst", "analyst", "good"),
    ("analyst", "ml", "medium"),
    ("analyst", "chef", "poor"),
]

# TODO (Day 5 homework): add 5+ REAL pairs here using real job postings and resumes
# (anonymised). Example:
#   JDS["my_jd_1"] = "...paste text..."
#   RESUMES["my_resume"] = "...paste text..."
#   PAIRS.append(("my_jd_1", "my_resume", "medium"))


# Your REAL resumes and job postings belong in a file called validation_private.py.
# That file is listed in .gitignore, so it is never uploaded to GitHub, and the public
# repository only contains the made-up pairs above. validation_private.py must define
# JDS (dict), RESUMES (dict) and PAIRS (list), exactly like this file does.
try:
    import validation_private
    JDS.update(validation_private.JDS)
    RESUMES.update(validation_private.RESUMES)
    PAIRS.extend(validation_private.PAIRS)
except ImportError:
    pass
