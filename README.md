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