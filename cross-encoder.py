
from sentence_transformers import CrossEncoder

# 1. Load the pretrained Cross-Encoder
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# 2. Define a search query
query = "How does a piston convert pressure into motion?"

# 3. Define candidate documents
documents = [
    "A piston converts gas pressure into mechanical motion inside an engine.",
    "A computer processor performs calculations using transistors.",
    "A hydraulic cylinder uses a piston to generate linear movement.",
    "A vehicle battery stores electrical energy."
]

# 4. Create query-document pairs
pairs = [(query, doc) for doc in documents]

# 5. Calculate relevance scores
scores = model.predict(pairs)

# 6. Rank documents by relevance
ranked_results = sorted(
    zip(documents, scores),
    key=lambda x: x[1],
    reverse=True
)

# 7. Display results
for doc, score in ranked_results:
    print(f"Score: {score:.4f}")
    print(f"Document: {doc}")
    print("-" * 60)
