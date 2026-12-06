"""Resume Analyzer / Job Match App
Run with:  streamlit run app.py
"""
import re
from io import BytesIO

import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------- config
# Curated skill vocabulary. Extend this list for your target roles.
SKILLS = {
    "Languages": ["python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
                  "sql", "r", "scala", "bash", "html", "css"],
    "Data / ML": ["machine learning", "deep learning", "nlp", "natural language processing",
                  "computer vision", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
                  "keras", "spacy", "nltk", "tf-idf", "statistics", "data analysis",
                  "data visualization", "feature engineering", "llm", "transformers",
                  "xgboost", "a/b testing", "etl", "data engineering"],
    "Web / Backend": ["react", "node.js", "django", "flask", "fastapi", "streamlit",
                      "rest api", "graphql", "microservices", "spring boot"],
    "Cloud / DevOps": ["aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "terraform",
                       "jenkins", "git", "github", "linux", "airflow", "spark", "hadoop",
                       "kafka"],
    "Databases": ["postgresql", "mysql", "mongodb", "redis", "elasticsearch", "snowflake",
                  "bigquery"],
    "Tools / Soft": ["tableau", "power bi", "excel", "jira", "agile", "scrum",
                     "communication", "leadership", "teamwork", "problem solving",
                     "project management"],
}
ALL_SKILLS = sorted({s for group in SKILLS.values() for s in group}, key=len, reverse=True)
SKILL_TO_GROUP = {s: g for g, items in SKILLS.items() for s in items}

# Aliases so "ML" in a resume counts as "machine learning", etc.
ALIASES = {
    "ml": "machine learning", "dl": "deep learning",
    "natural language processing": "nlp", "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn", "nodejs": "node.js", "node js": "node.js",
    "postgres": "postgresql", "k8s": "kubernetes", "js": "javascript",
    "ts": "typescript", "cicd": "ci/cd", "restful": "rest api", "rest apis": "rest api",
    "large language model": "llm", "large language models": "llm",
}

stemmer = PorterStemmer()


# ---------------------------------------------------------------- file parsing
def extract_text(uploaded) -> str:
    name = uploaded.name.lower()
    data = uploaded.read()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    if name.endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------- NLP helpers
def get_stopwords():
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except LookupError:
        try:
            import nltk
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            return set(stopwords.words("english"))
        except Exception:
            return set(ENGLISH_STOP_WORDS)


STOP = get_stopwords()


def clean(text: str) -> str:
    """Lowercase, strip URLs/emails, normalise whitespace."""
    text = text.lower()
    text = re.sub(r"https?://\S+|\S+@\S+", " ", text)
    return re.sub(r"\s+", " ", text)


def tokenize(text: str):
    """Regex tokenise (keeps c++, c#, node.js style tokens), drop stopwords, stem."""
    tokens = re.findall(r"[a-z][a-z0-9+#.\-/]*[a-z0-9+#]|[a-z]", clean(text))
    return [stemmer.stem(t) for t in tokens if t not in STOP and len(t) > 1]


def normalise_aliases(text: str) -> str:
    text = clean(text)
    for alias, canon in sorted(ALIASES.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(?<![\w+#]){re.escape(alias)}(?![\w+#])", canon, text)
    return text


def find_skills(text: str) -> set:
    text = normalise_aliases(text)
    found = set()
    for skill in ALL_SKILLS:
        if re.search(rf"(?<![\w+#]){re.escape(skill)}(?![\w+#])", text):
            found.add(skill)
    return found


# ---------------------------------------------------------------- scoring
def tfidf_similarity(resume: str, jd: str) -> float:
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2),
                          sublinear_tf=True, token_pattern=None)
    matrix = vec.fit_transform([resume, jd])
    return float(cosine_similarity(matrix[0], matrix[1])[0, 0])


def top_jd_keywords(jd: str, resume: str, n: int = 15):
    """JD terms with high TF-IDF weight that never appear in the resume."""
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2),
                          sublinear_tf=True, token_pattern=None)
    matrix = vec.fit_transform([jd, resume])
    terms = vec.get_feature_names_out()
    jd_weights, resume_weights = matrix[0].toarray()[0], matrix[1].toarray()[0]
    ranked = sorted(range(len(terms)), key=lambda i: -jd_weights[i])
    return [terms[i] for i in ranked if jd_weights[i] > 0 and resume_weights[i] == 0][:n]


def analyse(resume: str, jd: str):
    sim = tfidf_similarity(resume, jd)
    r_sk, j_sk = find_skills(resume), find_skills(jd)
    matched, missing = j_sk & r_sk, j_sk - r_sk
    coverage = len(matched) / len(j_sk) if j_sk else None

    # Blend: skill coverage is the more interpretable signal, TF-IDF adds context.
    # TF-IDF cosine on long documents is usually low, so rescale it for display.
    sim_scaled = min(sim / 0.5, 1.0)
    score = 0.6 * coverage + 0.4 * sim_scaled if coverage is not None else sim_scaled
    return {
        "score": round(score * 100), "similarity": sim, "coverage": coverage,
        "matched": sorted(matched), "missing": sorted(missing),
        "extra": sorted(r_sk - j_sk),
        "gap_terms": top_jd_keywords(jd, resume),
    }


# ---------------------------------------------------------------- UI
st.set_page_config(page_title="Resume Matcher", page_icon="📄", layout="wide")
st.title("📄 Resume ↔ Job Match Analyzer")
st.caption("TF-IDF + cosine similarity + skill extraction. Upload a resume, paste a job description.")

left, right = st.columns(2)
with left:
    st.subheader("Resume")
    up = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    resume_text = extract_text(up) if up else ""
    resume_text = st.text_area("…or paste resume text", value=resume_text, height=280)
with right:
    st.subheader("Job description")
    jd_text = st.text_area("Paste the job description", height=370)

if st.button("Analyze match", type="primary", use_container_width=True):
    if len(resume_text.split()) < 30 or len(jd_text.split()) < 30:
        st.warning("Please provide a longer resume and job description (30+ words each).")
        st.stop()

    res = analyse(resume_text, jd_text)
    st.divider()

    c1, c2, c3 = st.columns(3)
    c1.metric("Overall match", f"{res['score']}%")
    c2.metric("Skill coverage",
              f"{res['coverage']*100:.0f}%" if res["coverage"] is not None else "n/a")
    c3.metric("Text similarity (cosine)", f"{res['similarity']:.2f}")
    st.progress(res["score"] / 100)

    if res["score"] >= 75:
        st.success("Strong match. Tailor a few bullets and apply.")
    elif res["score"] >= 50:
        st.info("Decent match. Closing the skill gaps below would help noticeably.")
    else:
        st.error("Weak match. Consider whether the role fits, or rework your resume.")

    a, b = st.columns(2)
    with a:
        st.subheader("✅ Matched skills")
        for s in res["matched"] or []:
            st.markdown(f"- **{s}** · _{SKILL_TO_GROUP[s]}_")
        if not res["matched"]:
            st.write("None detected.")
    with b:
        st.subheader("❌ Missing skills")
        for s in res["missing"] or []:
            st.markdown(f"- **{s}** · _{SKILL_TO_GROUP[s]}_")
        if not res["missing"]:
            st.write("Nothing missing. Nice.")

    if res["gap_terms"]:
        st.subheader("🔍 Other important JD terms not in your resume")
        st.write(", ".join(f"`{t}`" for t in res["gap_terms"]))
        st.caption("Stemmed keywords ranked by TF-IDF weight in the job description.")

    if res["extra"]:
        with st.expander("Skills on your resume the JD didn't ask for"):
            st.write(", ".join(res["extra"]))
