"""Measure how fast the app's analysis is.   Usage:  python benchmark.py

Shows timings for a normal resume, a long one, and the maximum the app accepts.
If sentence-transformers is installed it also times semantic matching, first
without the cache ("cold") and then with it ("warm"), which is what happens
when you move the threshold slider.
"""
import time

from app import MAX_WORDS, analyse, prepare_text
from validation_data import JDS, RESUMES


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    resume, jd = RESUMES["ml"], JDS["ml"]
    sizes = [
        ("normal resume (~50 words)", resume, jd),
        ("long resume (~2,000 words)", (resume + "\n") * 40, jd),
        (f"maximum ({MAX_WORDS} words each)", (resume + "\n") * 100, (jd + "\n") * 100),
    ]

    print("Keyword + TF-IDF analysis")
    print("-" * 50)
    for name, r, j in sizes:
        r, _ = prepare_text(r)
        j, _ = prepare_text(j)
        _, seconds = timed(lambda: analyse(r, j))
        print(f"{name:<34}{seconds * 1000:>8.0f} ms")

    try:
        import semantic
        if not semantic.is_available():
            raise ImportError
    except ImportError:
        print("\n(sentence-transformers not installed, so semantic timing is skipped)")
        return

    print("\nSemantic matching")
    print("-" * 50)
    _, load = timed(semantic.get_model)
    print(f"{'model load (first time only)':<34}{load:>8.1f} s")
    r, j = prepare_text((resume + "\n") * 10)[0], prepare_text(jd)[0]
    res = analyse(r, j)
    _, cold = timed(lambda: semantic.add_semantic(res, r, j))
    _, warm = timed(lambda: semantic.add_semantic(res, r, j))
    print(f"{'analysis, cold cache':<34}{cold * 1000:>8.0f} ms")
    print(f"{'analysis, warm cache (slider)':<34}{warm * 1000:>8.0f} ms")


if __name__ == "__main__":
    main()

