
from sentence_transformers import SentenceTransformer, util

# Step 1: Load pretrained Bi-Encoder model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Product description (Query)
query = """
Hydraulic piston with a sealing mechanism
to prevent fluid leakage.
"""

# Step 3: Patent documents
patents = [
    {
        "id": "Patent A",
        "claim": "A hydraulic piston comprising a sealing ring to prevent fluid leakage."
    },
    {
        "id": "Patent B",
        "claim": "An electric motor comprising a magnetic rotor and stator."
    },
    {
        "id": "Patent C",
        "claim": "A hydraulic cylinder comprising a piston and a fluid sealing assembly."
    },
    {
        "id": "Patent D",
        "claim": "A vehicle braking system with an electronic control unit."
    },
    {
        "id": "Patent E",
        "claim": "A fluid pump comprising a pressure regulation mechanism."
    }
]

# Step 4: Generate query embedding
query_embedding = model.encode(
    query,
    convert_to_tensor=True
)

# Step 5: Generate patent embeddings
patent_texts = [p["claim"] for p in patents]

patent_embeddings = model.encode(
    patent_texts,
    convert_to_tensor=True
)

# Step 6: Calculate cosine similarity
similarity_scores = util.cos_sim(
    query_embedding,
    patent_embeddings
)

# Step 7: Rank patents
ranked_indices = similarity_scores[0].argsort(
    descending=True
)

# Step 8: Display results
print("\n===== BI-ENCODER SEARCH RESULTS =====\n")

for index in ranked_indices:
    i = index.item()

    print(f"Patent: {patents[i]['id']}")
    print(f"Claim: {patents[i]['claim']}")
    print(f"Similarity: {similarity_scores[0][i].item():.4f}")
    print("-" * 60)
