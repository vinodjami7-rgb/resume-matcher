from app import tokenize, find_skills, tfidf_similarity, analyse

print("--- tokenize ---")
print(tokenize("Built machine learning models using Python and scikit-learn"))

print("\n--- find_skills ---")
print(find_skills("I use ML, sklearn and Postgres every day"))

print("\n--- similarity ---")
a = "python sql pandas machine learning data analysis"
b = "python sql pandas machine learning data analysis"
c = "chef cooking restaurant kitchen menu"
print("same text :", round(tfidf_similarity(a, b), 2))
print("unrelated :", round(tfidf_similarity(a, c), 2))