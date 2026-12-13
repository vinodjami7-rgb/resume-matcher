"""Resume Analyzer / Job Match App  (Day 4 version)
Run with:  streamlit run app.py
"""
import re
import unicodedata
from io import BytesIO

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

import report
from samples import SAMPLE_JD, SAMPLE_RESUME
from scoring import blend

# Semantic matching is optional: the app still works without sentence-transformers.
try:
    import semantic
    SEMANTIC_OK = semantic.is_available()
except Exception:
    semantic, SEMANTIC_OK = None, False

# ---------------------------------------------------------------- settings
MAX_MB = 5          # largest file we accept
MIN_WORDS = 30      # shortest text we accept
MAX_WORDS = 5000    # longer text is cut (keeps the app fast)
MAX_CHARS = 60000   # also cut by characters, in case there are no spaces

# ---------------------------------------------------------------- skills
# Each skill must appear in ONE category only.
# To target a new role, add skills here (lowercase).
SKILLS = {
    "Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "r", "rust",
        "scala", "kotlin", "swift", "php", "ruby", "bash", "sql", "matlab"],
    "Data & ML": [
        "machine learning", "deep learning", "nlp", "computer vision", "pandas", "numpy",
        "scikit-learn", "tensorflow", "pytorch", "keras", "spacy", "nltk", "tf-idf",
        "statistics", "data analysis", "data visualization", "feature engineering",
        "xgboost", "a/b testing", "etl", "data engineering", "data modeling",
        "time series", "matplotlib", "spark", "hadoop", "airflow", "kafka"],
    "GenAI": [
        "llm", "transformers", "generative ai", "prompt engineering", "langchain",
        "hugging face", "rag", "openai", "vector database"],
    "Frontend": [
        "html", "css", "react", "angular", "vue", "next.js", "tailwind", "redux",
        "bootstrap"],
    "Backend": [
        "node.js", "express.js", "django", "flask", "fastapi", "spring boot", "rest api",
        "graphql", "microservices", "streamlit"],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "terraform", "jenkins",
        "git", "github", "gitlab", "github actions", "linux", "ansible"],
    "Databases": [
        "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "snowflake",
        "bigquery", "sqlite", "oracle", "dynamodb", "nosql"],
    "BI & Analytics": [
        "tableau", "power bi", "excel", "looker", "google analytics", "spss"],
    "Testing": [
        "pytest", "unit testing", "selenium", "junit", "jest", "test automation", "tdd"],
    "Soft Skills & Process": [
        "communication", "leadership", "teamwork", "problem solving", "project management",
        "stakeholder management", "collaboration", "agile", "scrum", "jira"],
}
ALL_SKILLS = sorted({s for group in SKILLS.values() for s in group}, key=len, reverse=True)
SKILL_TO_GROUP = {s: g for g, items in SKILLS.items() for s in items}

# Other ways people write a skill -> the name used in SKILLS above.
ALIASES = {
    "ml": "machine learning", "dl": "deep learning",
    "natural language processing": "nlp", "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn", "nodejs": "node.js", "node js": "node.js",
    "postgres": "postgresql", "k8s": "kubernetes", "js": "javascript",
    "ts": "typescript", "cicd": "ci/cd", "ci cd": "ci/cd", "ci-cd": "ci/cd",
    "continuous integration": "ci/cd",
    "restful": "rest api", "rest apis": "rest api", "restful api": "rest api",
    "large language model": "llm", "large language models": "llm",
    "genai": "generative ai", "gen ai": "generative ai",
    "retrieval augmented generation": "rag", "retrieval-augmented generation": "rag",
    "huggingface": "hugging face", "reactjs": "react", "react.js": "react",
    "vue.js": "vue", "vuejs": "vue", "nextjs": "next.js", "expressjs": "express.js",
    "amazon web services": "aws", "google cloud platform": "gcp", "google cloud": "gcp",
    "powerbi": "power bi", "microsoft excel": "excel", "ms excel": "excel",
    "mongo": "mongodb", "pyspark": "spark", "apache spark": "spark",
    "data analytics": "data analysis", "unit tests": "unit testing",
    "test-driven development": "tdd", "scikitlearn": "scikit-learn",
}

# Words that are also everyday English need stricter rules.
CASE_SENSITIVE = {
    "r": r"(?<![\w.&])R(?![\w.&+#])",     # the language R, but not "R&D"
    "go": r"(?<![\w.&])Go(?![\w.&+#])",   # the language Go, not "go the extra mile"
}
EXTRA_AFTER = {
    "excel": r"(?!\s+(?:in|at|as|under)\b)",  # skip "excel in", "excel at"
}

stemmer = PorterStemmer()


# ---------------------------------------------------------------- file parsing
def extract_text(uploaded) -> str:
    """Return the text of an uploaded PDF/DOCX/TXT. Raises ValueError with a
    friendly message when the file can't be used."""
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if len(data) > MAX_MB * 1024 * 1024:
        raise ValueError(f"The file is larger than {MAX_MB} MB.")
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("This PDF is password-protected.")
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
    # Done word by word on purpose: a regex like \S+@\S+ becomes very slow
    # (quadratic) on long text with no spaces.
    words = [w for w in text.lower().split()
             if "@" not in w and "://" not in w and not w.startswith("www.")]
    return " ".join(words)


def tokenize(text: str):
    """Regex tokenise (keeps c++, c#, node.js style tokens), drop stopwords, stem."""
    tokens = re.findall(r"[a-z][a-z0-9+#.\-/]*[a-z0-9+#]|[a-z]", clean(text))
    return [stemmer.stem(t) for t in tokens if t not in STOP and len(t) > 1]


def normalise_aliases(text: str) -> str:
    text = clean(text)
    for alias, canon in sorted(ALIASES.items(), key=lambda kv: -len(kv[0])):
        # (?<![\w+#.]) also blocks a dot before the alias, so "js" inside
        # "node.js" is NOT rewritten to "javascript".
        text = re.sub(rf"(?<![\w+#.]){re.escape(alias)}(?![\w+#])", canon, text)
    return text


def find_skills(text: str) -> set:
    norm = normalise_aliases(text)
    found = set()
    for skill in ALL_SKILLS:
        if skill in CASE_SENSITIVE:
            # Search the ORIGINAL text, because capitalisation matters here
            if re.search(CASE_SENSITIVE[skill], text):
                found.add(skill)
        else:
            pattern = rf"(?<![\w+#]){re.escape(skill)}(?![\w+#]){EXTRA_AFTER.get(skill, '')}"
            if re.search(pattern, norm):
                found.add(skill)
    return found


# ---------------------------------------------------------------- input preparation
def normalize_text(text: str) -> str:
    """Repair common problems in text copied out of PDFs and Word files."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)           # ligatures: "\ufb01" -> "fi"
    text = text.replace("\u00ad", "")                    # invisible soft hyphens
    text = re.sub(r"(?<=[a-z])-[ \t]*\n[ \t]*(?=[a-z])", "", text)  # "deploy-\nment"
    text = re.sub(r"[ \t\u00a0]+", " ", text)            # runs of spaces
    text = re.sub(r"\n{3,}", "\n\n", text)                # many blank lines
    return text.strip()


def truncate_words(text: str, limit: int = MAX_WORDS):
    """Keep the first `limit` words (line breaks preserved). Returns (text, was_cut)."""
    count = 0
    for match in re.finditer(r"\S+", text):
        count += 1
        if count > limit:
            return text[:match.start()].rstrip(), True
    return text, False


def prepare_text(text: str):
    """normalize, then cap the length. Returns (clean_text, was_cut)."""
    text = normalize_text(text)
    cut = False
    if len(text) > MAX_CHARS:
        text, cut = text[:MAX_CHARS], True
    text, cut_words = truncate_words(text)
    return text, cut or cut_words


def check_inputs(resume_text: str, jd_text: str):
    """Return a message describing the first problem, or None if the inputs are fine."""
    for name, text in [("resume", resume_text), ("job description", jd_text)]:
        n = len(text.split())
        if n < MIN_WORDS:
            return f"The {name} is too short ({n} words). Please provide at least {MIN_WORDS}."
        if not tokenize(text):
            return (f"No readable words were found in the {name}. "
                    "This app currently supports English text only.")
    return None


# ---------------------------------------------------------------- scoring
def tfidf_similarity(resume: str, jd: str) -> float:
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2),
                          sublinear_tf=True, token_pattern=None)
    try:
        matrix = vec.fit_transform([resume, jd])
    except ValueError:        # "empty vocabulary": neither text has usable words
        return 0.0
    return float(cosine_similarity(matrix[0], matrix[1])[0, 0])


def top_jd_keywords(jd: str, resume: str, n: int = 15):
    """JD terms with high TF-IDF weight that never appear in the resume."""
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2),
                          sublinear_tf=True, token_pattern=None)
    try:
        matrix = vec.fit_transform([jd, resume])
    except ValueError:
        return []
    terms = vec.get_feature_names_out()
    jd_weights, resume_weights = matrix[0].toarray()[0], matrix[1].toarray()[0]
    ranked = sorted(range(len(terms)), key=lambda i: -jd_weights[i])
    return [terms[i] for i in ranked if jd_weights[i] > 0 and resume_weights[i] == 0][:n]


def analyse(resume: str, jd: str):
    sim = tfidf_similarity(resume, jd)
    r_sk, j_sk = find_skills(resume), find_skills(jd)
    matched, missing = j_sk & r_sk, j_sk - r_sk
    coverage = len(matched) / len(j_sk) if j_sk else None

    # Skill coverage is the more interpretable signal, TF-IDF adds context.
    # The weights live in scoring.py so they can be tuned in one place.
    score = blend(coverage, sim)
    return {
        "score": round(score * 100), "similarity": sim, "coverage": coverage,
        "matched": sorted(matched), "missing": sorted(missing),
        "extra": sorted(r_sk - j_sk),
        "gap_terms": top_jd_keywords(jd, resume),
    }


# ---------------------------------------------------------------- charts
def category_coverage(matched: set, missing: set) -> dict:
    """% of the JD's skills you cover, per category (only categories the JD uses)."""
    result = {}
    for group, items in SKILLS.items():
        needed = [s for s in items if s in matched or s in missing]
        if needed:
            hits = sum(1 for s in needed if s in matched)
            result[group] = round(100 * hits / len(needed))
    return result


def radar_chart(coverage: dict):
    cats, vals = list(coverage.keys()), list(coverage.values())
    fig = go.Figure(go.Scatterpolar(
        r=vals + vals[:1], theta=cats + cats[:1], fill="toself", name="Coverage"))
    fig.update_layout(
        polar=dict(radialaxis=dict(range=[0, 100], visible=True, ticksuffix="%")),
        showlegend=False, height=400, margin=dict(l=60, r=60, t=30, b=30))
    return fig


# ---------------------------------------------------------------- UI
def sidebar_settings():
    """Returns (use_semantic, threshold)."""
    st.sidebar.header("Settings")
    if not SEMANTIC_OK:
        st.sidebar.info("Semantic matching is off.\n\nTo enable it run:\n\n"
                        "`pip install sentence-transformers`")
        return False, 0.45
    st.sidebar.caption(f"Embedding library: {semantic.backend_name()}")
    use = st.sidebar.checkbox(
        "Semantic matching", value=True,
        help="Finds skills described in different words, e.g. 'neural networks' "
             "for 'deep learning'.")
    threshold = st.sidebar.slider(
        "Similarity threshold", 0.30, 0.80, float(semantic.DEFAULT_THRESHOLD), 0.01,
        help="Higher = stricter (fewer 'possibly covered' skills). "
             "Lower = more lenient (more false positives).")
    return use, threshold


def main():
    st.set_page_config(page_title="Resume Matcher", page_icon="📄", layout="wide")
    st.title("📄 Resume ↔ Job Match Analyzer")
    st.caption("TF-IDF + cosine similarity + skill extraction + semantic matching. "
               "Upload a resume, paste a job description.")
    use_sem, threshold = sidebar_settings()
    st.sidebar.divider()
    st.sidebar.caption("🔒 Files are processed in memory and are not saved by this app. "
                       "This is a public demo, so please avoid uploading sensitive "
                       "personal information.")
    use_sample = st.checkbox("Try it with a sample resume and job description")

    left, right = st.columns(2)
    with left:
        st.subheader("Resume")
        up = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
        resume_text = SAMPLE_RESUME if use_sample and not up else ""
        if up:
            try:
                resume_text = extract_text(up)
                if not resume_text.strip():
                    st.error("No text could be read from this file. It may be a scanned "
                             "image. Upload a text-based PDF, or paste the text below.")
            except Exception as err:
                st.error(f"Could not read this file: {err}")
        resume_text = st.text_area("…or paste resume text", value=resume_text, height=280)
    with right:
        st.subheader("Job description")
        jd_text = st.text_area("Paste the job description",
                               value=SAMPLE_JD if use_sample else "", height=370)

    if st.button("Analyze match", type="primary", use_container_width=True):
        resume_clean, cut_r = prepare_text(resume_text)
        jd_clean, cut_j = prepare_text(jd_text)
        problem = check_inputs(resume_clean, jd_clean)
        if problem:
            st.session_state.pop("snapshot", None)
            st.warning(problem)
            return
        st.session_state["snapshot"] = (resume_clean, jd_clean, cut_r or cut_j)

    # Streamlit re-runs this whole function whenever you touch any widget (even the
    # slider). st.button is only True on the click itself, so we remember the submitted
    # text in session_state; otherwise the results would vanish when you move the slider.
    snapshot = st.session_state.get("snapshot")
    if snapshot is None:
        return
    resume_text, jd_text, was_cut = snapshot
    if was_cut:
        st.warning(f"Very long text was shortened to the first {MAX_WORDS} words.")
    st.caption("Results are for the text you last submitted. "
               "Edit the text and click Analyze again to update them.")

    res = analyse(resume_text, jd_text)
    base_score = res["score"]

    sem = None
    if use_sem:
        try:
            with st.spinner("Running semantic matching "
                            "(the first run downloads a ~90 MB model)…"):
                sem = semantic.add_semantic(res, resume_text, jd_text, threshold=threshold)
        except Exception as err:
            st.warning(f"Semantic matching could not run ({err}). "
                       "Showing keyword results only.")

    score = sem["adjusted_score"] if sem else base_score
    rescued = sem["rescued"] if sem else {}
    still_missing = [s for s in res["missing"] if s not in rescued]
    st.divider()

    cols = st.columns(4 if sem else 3)
    delta = f"{score - base_score:+d} from semantic" if sem and score != base_score else None
    cols[0].metric("Overall match", f"{score}%", delta=delta)
    cols[1].metric("Skill coverage",
                   f"{res['coverage'] * 100:.0f}%" if res["coverage"] is not None else "n/a")
    cols[2].metric("Text similarity (cosine)", f"{res['similarity']:.2f}")
    if sem:
        cols[3].metric("Semantic match", f"{sem['semantic_score']:.2f}",
                       help="Average best-match similarity between each job-description "
                            "line and your resume lines (0 to 1).")
    st.progress(score / 100)

    if res["coverage"] is None:
        st.info("No known skills were found in the job description, so this score "
                "uses text similarity only. Add skills for this role to SKILLS in app.py.")
    elif score >= 75:
        st.success("Strong match. Tailor a few bullets and apply.")
    elif score >= 50:
        st.info("Decent match. Closing the skill gaps below would help noticeably.")
    else:
        st.error("Weak match. Consider whether the role fits, or rework your resume.")

    a, b = st.columns(2)
    with a:
        st.subheader("✅ Matched skills")
        for s in res["matched"]:
            st.markdown(f"- **{s}** · _{SKILL_TO_GROUP[s]}_")
        if not res["matched"]:
            st.write("None detected.")
    with b:
        st.subheader("❌ Missing skills")
        for s in still_missing:
            st.markdown(f"- **{s}** · _{SKILL_TO_GROUP[s]}_")
        if not still_missing:
            st.write("Nothing missing. Nice.")

    if rescued:
        st.subheader("🟡 Possibly covered (similar wording found)")
        st.caption("These are guesses based on meaning, not exact words, and count as "
                   "half a skill in the score. Check the evidence yourself.")
        for skill, info in rescued.items():
            st.markdown(f"- **{skill}** ← \"{info['evidence']}\" "
                        f"(similarity {info['similarity']:.2f})")

    cov = category_coverage(set(res["matched"]), set(res["missing"]))
    if len(cov) >= 3:
        st.subheader("📊 Coverage by skill category")
        st.plotly_chart(radar_chart(cov), use_container_width=True)
        st.caption("Based on exact skill matches only.")
    elif cov:
        st.subheader("📊 Coverage by skill category (%)")
        st.bar_chart(pd.Series(cov))

    if res["gap_terms"]:
        st.subheader("🔍 Other important JD terms not in your resume")
        st.write(", ".join(f"`{t}`" for t in res["gap_terms"]))
        st.caption("Stemmed keywords ranked by TF-IDF weight in the job description.")

    if res["extra"]:
        with st.expander("Skills on your resume the JD didn't ask for"):
            st.write(", ".join(res["extra"]))

    st.divider()
    st.subheader("⬇️ Download")
    md = report.build_markdown_report(
        res, score, SKILL_TO_GROUP, rescued=rescued,
        semantic_score=sem["semantic_score"] if sem else None)
    csv_text = report.build_skills_csv(res, SKILL_TO_GROUP, rescued)
    d1, d2 = st.columns(2)
    # on_click="ignore" stops Streamlit re-running the page (which would clear the
    # results) when a download button is pressed. Needs Streamlit 1.43 or newer.
    d1.download_button("Report (.md)", md, file_name="resume_match_report.md",
                       mime="text/markdown", on_click="ignore", use_container_width=True)
    d2.download_button("Skills table (.csv)", csv_text, file_name="skills.csv",
                       mime="text/csv", on_click="ignore", use_container_width=True)


if __name__ == "__main__":
    main()
