"""Semantic matching with sentence embeddings (Day 6).

Why: TF-IDF and the skill list only match exact words, so "built models using neural
networks" does not count as "deep learning". Embeddings turn text into vectors where
similar MEANING is close together, so this module can spot the overlap.

This file does not use Streamlit, so it is easy to test. The heavy model is loaded
lazily, only when it is first needed.
"""
import importlib.util
import re

import numpy as np

from scoring import blend

MODEL_NAME = "all-MiniLM-L6-v2"          # small (~90 MB), fast, good for short text
TEMPLATE = "experience with {skill}"     # turns a skill name into a short phrase
DEFAULT_THRESHOLD = 0.45                 # starting guess: tune it with tune_semantic.py

_model = None


# ---------------------------------------------------------------- model access
# Two libraries can run the same model. sentence-transformers needs PyTorch (heavy);
# fastembed runs it with ONNX (light), which suits free hosting. We use whichever is
# installed, preferring sentence-transformers.
def backend_name():
    """'sentence-transformers', 'fastembed', or None if neither is installed."""
    for name, module in [("sentence-transformers", "sentence_transformers"),
                         ("fastembed", "fastembed")]:
        if importlib.util.find_spec(module) is not None:   # checks without importing
            return name
    return None


def is_available() -> bool:
    return backend_name() is not None


class _FastEmbedModel:
    """Gives fastembed the same .encode() interface as sentence-transformers."""

    def __init__(self):
        from fastembed import TextEmbedding
        self._model = TextEmbedding(model_name=f"sentence-transformers/{MODEL_NAME}")

    def encode(self, texts, **kwargs):
        vecs = np.array(list(self._model.embed(list(texts))), dtype=float)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms                       # unit length, like normalize_embeddings=True


def get_model():
    global _model
    if _model is None:
        backend = backend_name()
        if backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(MODEL_NAME)
        elif backend == "fastembed":
            _model = _FastEmbedModel()
        else:
            raise RuntimeError("No embedding library installed. "
                               "Run: pip install fastembed")
    return _model


_cache = {}                 # text -> vector, so the same text is never embedded twice
MAX_CACHE = 5000
MAX_CHUNKS = 300            # at most this many lines per document are embedded
EMBED_DIM = 384             # size of the vectors made by all-MiniLM-L6-v2


def encode(texts):
    """List of strings -> 2D array of unit-length vectors.

    Results are cached. Moving the threshold slider re-runs the analysis, and with the
    cache the model only has to embed text it has not seen before."""
    texts = list(texts)
    if not texts:
        return np.zeros((0, EMBED_DIM))
    if len(_cache) > MAX_CACHE:
        _cache.clear()
    todo = [t for t in dict.fromkeys(texts) if t not in _cache]
    if todo:
        vecs = get_model().encode(todo, normalize_embeddings=True, show_progress_bar=False)
        for text, vec in zip(todo, vecs):
            _cache[text] = np.asarray(vec)
    return np.array([_cache[t] for t in texts])


# ---------------------------------------------------------------- chunking
_SPLIT = re.compile(r"[\r\n]+|(?<=[.!?;])\s+|[•●▪◦■▶►]")


def split_chunks(text: str, min_words: int = 3, max_words: int = 40):
    """Cut text into short lines/sentences. The model only reads ~256 tokens, so we
    embed small pieces instead of one long document."""
    chunks = []
    for part in _SPLIT.split(text):
        words = part.strip(" \t-–—*•·:").split()
        for i in range(0, len(words), max_words):
            piece = words[i:i + max_words]
            if len(piece) >= min_words:
                chunks.append(" ".join(piece))
    return chunks


# ---------------------------------------------------------------- scoring
def semantic_score(resume_chunks, jd_chunks, enc=encode) -> float:
    """For each job-description line, find the most similar resume line, then average.
    Result is roughly 0 (nothing alike) to 1 (every requirement has a close match)."""
    if not resume_chunks or not jd_chunks:
        return 0.0
    sims = enc(jd_chunks) @ enc(resume_chunks).T        # rows: JD lines, cols: resume lines
    return float(sims.max(axis=1).mean())


def find_semantic_matches(missing, resume_chunks, threshold=DEFAULT_THRESHOLD,
                          enc=encode, template=TEMPLATE) -> dict:
    """For skills the keyword search did NOT find, look for resume lines with similar
    meaning. Returns {skill: {"evidence": line, "similarity": value}}."""
    if not missing or not resume_chunks:
        return {}
    skill_vecs = enc([template.format(skill=s) for s in missing])
    chunk_vecs = enc(resume_chunks)
    sims = skill_vecs @ chunk_vecs.T
    found = {}
    for i, skill in enumerate(missing):
        j = int(sims[i].argmax())
        value = float(sims[i, j])
        if value >= threshold:
            found[skill] = {"evidence": resume_chunks[j], "similarity": round(value, 2)}
    return found


def add_semantic(res: dict, resume: str, jd: str, threshold=DEFAULT_THRESHOLD,
                 encode_fn=None) -> dict:
    """Take the result of app.analyse() and add semantic information to a copy of it.

    New keys: semantic_score, rescued, adjusted_score.
    adjusted_score uses the same formula as the base score, except each semantically
    matched skill counts as HALF a skill (it is a guess, not proof)."""
    enc = encode_fn or encode
    resume_chunks = split_chunks(resume)[:MAX_CHUNKS]
    jd_chunks = split_chunks(jd)[:MAX_CHUNKS]

    out = dict(res)
    out["semantic_score"] = semantic_score(resume_chunks, jd_chunks, enc)
    out["rescued"] = find_semantic_matches(res["missing"], resume_chunks, threshold, enc)

    needed = len(res["matched"]) + len(res["missing"])
    if res["coverage"] is None or needed == 0:
        out["adjusted_score"] = res["score"]
    else:
        coverage = (len(res["matched"]) + 0.5 * len(out["rescued"])) / needed
        out["adjusted_score"] = round(blend(coverage, res["similarity"]) * 100)
    return out
