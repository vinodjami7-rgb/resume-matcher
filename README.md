# Resume ↔ Job Match Analyzer

A Streamlit app that compares a resume with a job description. It shows a match
score, the skills you already have, and the skills you're missing.

## How it works
1. Upload a resume (PDF, DOCX or TXT) and paste a job description.
2. Text is cleaned, tokenized and stemmed with NLTK.
3. TF-IDF vectors and cosine similarity measure how similar the two texts are.
4. A skill dictionary finds which skills the job asks for and which the resume covers.
5. The final score blends skill coverage (60%) with text similarity (40%).

## Validation
I labeled 9 resume/job pairs as good, medium or poor fit **before** running the app,
then compared my labels with the app's scores.

| Label  | Pairs | Average score |
|--------|-------|---------------|
| good   |   3   |      86       |
| medium |   3   |      29       |
| poor   |   3   |      08       |

The scores separate the three groups in the correct order.

**Limitations:** the dataset is small and the labels are my own judgment.


| Label  | Base score | With semantic matching |
|--------|------------|------------------------|
| good   |    86      |          87            |
| medium |    34      |          41            |
| poor   |    08      |          13            |

## Features
- Upload PDF/DOCX/TXT resume, paste a job description
- Match score from skill coverage and TF-IDF cosine similarity
- Semantic matching (sentence embeddings) finds skills described in different words
- Radar chart of coverage by skill category
- Download a Markdown report and a CSV skills table

## Project structure
| File | Purpose |
|---|---|
| app.py | Streamlit UI, skill extraction, TF-IDF scoring |
| semantic.py | Embedding-based matching |
| scoring.py | Score formula and weights |
| report.py | Report and CSV builders |
| validation_data.py, validate.py | Labeled pairs and validation script |
| tune_semantic.py, tune_weights.py | Threshold and weight tuning |
| test_*.py | Automated tests (pytest) |

## Design decisions
- **Weights:** I tested alternatives with tune_weights.py on N pairs and
  (kept / changed) the 60/40 split because ...
- **Semantic threshold:** tuned with tune_semantic.py to X.
- **Rescued skills count as half a skill** because they are guesses.
## Robustness
- Handles messy PDF text (ligatures, hyphenated line breaks), scanned PDFs,
  password-protected files, and files over 5 MB with clear messages.
- Text is capped at 5,000 words; analysis of the maximum takes ~X ms.
- Non-English text is detected and rejected with a message.
- Semantic results are cached, so the threshold slider responds instantly.
- N automated tests (pytest) including regression tests for bugs found during testing.

**Known limitations:** English only; two-column PDFs interleave text; scanned
PDFs need OCR (not supported); related technologies (e.g. Docker/Kubernetes)
can look similar to the embedding model.
# Resume ↔ Job Match Analyzer
**Live demo:** https://yourname-resume-matcher.streamlit.app