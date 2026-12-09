import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = [
    "python sql python pandas",        # doc 0: a resume
    "python docker kubernetes",        # doc 1: job A
    "excel tableau",                   # doc 2: job B
]

vec = TfidfVectorizer()
matrix = vec.fit_transform(docs)

table = pd.DataFrame(matrix.toarray(),
                     columns=vec.get_feature_names_out(),
                     index=["resume", "job A", "job B"])
print(table.round(2))

print("\nCosine similarity between all pairs:")
print(cosine_similarity(matrix).round(2))