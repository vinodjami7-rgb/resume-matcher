from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")   # downloads ~90 MB the first time

texts = [
    "deep learning",
    "Built predictive models using neural networks",
    "Managed kitchen staff and planned menus",
]
vecs = model.encode(texts, normalize_embeddings=True)
print(vecs.shape)                 # (3, 384)
print("deep learning vs neural networks:", float(vecs[0] @ vecs[1]))
print("deep learning vs kitchen        :", float(vecs[0] @ vecs[2]))