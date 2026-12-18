# Resume ↔ Job Match Analyzer

**Live demo:** https://vinodkumar-resume-matcher.streamlit.app
*(Tick "Try it with a sample resume and job description" to see it work without uploading anything.)*

Upload a resume and paste a job description. The app shows a **match score**, the skills
you **already have**, the skills you're **missing**, and skills you may have described in
different words. It is meant for job seekers who want to tailor a resume, not for screening
candidates.

## Features
- Upload a PDF, DOCX or TXT resume, or paste text
- Match score from skill coverage and TF-IDF cosine similarity
- **Semantic matching** (sentence embeddings) finds skills written in different words,
  e.g. "built models using neural networks" for "deep learning", and shows the evidence
- Adjustable similarity threshold
- Radar chart of coverage by skill category
- Download a Markdown report and a CSV skills table

## How it works
1. **Read:** extract text from PDF/DOCX/TXT and repair common problems (ligatures,
   hyphenated line breaks).
2. **Preprocess:** lowercase, tokenize, remove stopwords and stem (NLTK).
3. **Text similarity:** TF-IDF vectors (unigrams + bigrams) and cosine similarity.
4. **Skills:** a dictionary of about 100 skills in 10 categories, with aliases (ML, sklearn,
   K8s…), finds which skills the job asks for and which the resume contains.
5. **Semantic layer:** skills that are missing by keyword are compared by meaning to resume
   sentences using MiniLM embeddings. Matches above a threshold count as **half a skill**,
   because they are guesses.
6. **Score:** a weighted blend of skill coverage and scaled text similarity
   (weights live in `scoring.py`).

## Results
Validation set: **9** resume/job pairs, each labeled good, medium or poor fit by hand.

| Label | Pairs | Average score |
|-------|-------|---------------|
| good | 3 | 86 |
| medium | 3 | 29 |
| poor | 3 | 8 |

*Semantic scores were not measured for this table.*

Within each of the 3 job descriptions, scores followed the labels.
Typical analysis time: **about 10 ms per analysis (keyword + TF-IDF part, median of 7 runs)** (`python benchmark.py`).

**Honest caveat:** the dataset is small and the labels are subjective hand-assigned
judgments, so this shows the score can separate clear cases. It is not a claim of general
accuracy.

## Design decisions
- **Two signals, not one.** Skill coverage is precise and explainable but only knows my
  vocabulary; TF-IDF similarity sees all words but is noisy. Blending covers both weaknesses.
- **Weights.** Final settings: 60% skill coverage and 40% text similarity, with a text similarity of 0.5 counting as a perfect text score. I compared 117 combinations with `tune_weights.py` on 9 labeled pairs. The top combination (W_COVERAGE=0.85, SIM_FULL=0.3) had a smallest gap between label averages of 25.7 points versus 21.0 for the current settings. With only 9 pairs such a difference may not generalise, so the current settings are kept.
- **Semantic matches count as half a skill** and show their evidence sentence, so the user can
  judge them.
- **Embeddings run through fastembed (ONNX) when deployed** to fit the free tier's memory;
  `sentence-transformers` works locally too.
- **Text is split into short lines before embedding** because the model only reads about
  256 tokens at a time.

## Bugs found by testing (and fixed)
- A regex made one very long unbroken string take **26 seconds**; replaced it with linear-time
  code (about 0.2 s) and added a regression test.
- `Node.js` was rewritten to `node.javascript` by an alias rule, so the skill was missed.
- Everyday words (`go`, `excel`, `R&D`) produced false skill matches.
- Moving the threshold slider made results disappear (Streamlit re-runs the script on every
  interaction); fixed by keeping the submitted text in `st.session_state`.

## Limitations
- English only.
- The skill list is hand-built, so unknown skills are invisible (except in the "other
  keywords" list).
- Scanned PDFs need OCR, which is not supported. Two-column PDFs interleave text.
- Embeddings can rate related technologies (Docker/Kubernetes, AWS/Azure) as similar,
  which can produce false "possibly covered" matches.
- Automated scoring can encode bias. This tool is a guide for improving your own resume,
  not a hiring decision.

## Run locally
```bash
git clone https://github.com/vinodjami7-rgb/resume-matcher.git
cd resume-matcher
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```
Run the tests with `pytest -v` (89 tests).

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, file reading, skill extraction, TF-IDF scoring |
| `semantic.py` | Embedding-based matching (fastembed or sentence-transformers) |
| `scoring.py` | The score formula and its two weights |
| `report.py` | Markdown report and CSV builders |
| `samples.py` | Made-up demo resume and job description |
| `validation_data.py`, `validate.py` | Labeled pairs and the validation script |
| `tune_semantic.py`, `tune_weights.py` | Tune the similarity threshold and score weights |
| `benchmark.py` | Timing |
| `test_*.py` | Automated tests (pytest) |

## Tech stack
Python · Streamlit · scikit-learn (TF-IDF, cosine similarity) · NLTK · fastembed /
sentence-transformers (all-MiniLM-L6-v2) · Plotly · pypdf · python-docx · pytest

## Deployment
Hosted on Streamlit Community Cloud. `requirements.txt` is the deployment list;
`requirements-dev.txt` adds pytest for local work.

## Ideas for the future
- OCR for scanned PDFs
- A larger, automatically extracted skills taxonomy
- Suggest rewritten resume bullets for missing skills
- Multi-language support