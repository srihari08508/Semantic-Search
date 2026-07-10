from sentence_transformers import SentenceTransformer, util

print("=" * 60)
print("          AI SEMANTIC SEARCH")
print("=" * 60)

# Load Model
print("\nLoading Embedding Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model Loaded Successfully!\n")

# Sample Documents
documents = [
    "Python is used for Artificial Intelligence.",
    "Java is popular for Enterprise Applications.",
    "Machine Learning is a branch of AI.",
    "Football is a popular outdoor sport.",
    "Cricket is played in many countries.",
    "Data Science uses statistics and machine learning.",
    "Cloud Computing provides scalable resources.",
    "Cyber Security protects computer systems.",
    "Deep Learning is a subset of Machine Learning.",
    "Artificial Intelligence is transforming healthcare."
]

print("Documents Loaded Successfully!")

# Generate Document Embeddings Once
document_embeddings = model.encode(documents, convert_to_tensor=True)

while True:

    print("\n" + "-" * 60)

    query = input("Enter your search query (or type 'exit'): ")

    if query.lower() == "exit":
        print("\nThank You!")
        break

    # Generate Query Embedding
    query_embedding = model.encode(query, convert_to_tensor=True)

    # Compare Similarity
    scores = util.cos_sim(query_embedding, document_embeddings)

    # Find Best Match
    best_match = scores.argmax().item()

    print("\nBest Matching Document:")
    print(documents[best_match])

    print("\nSimilarity Score:")
    print(round(scores[0][best_match].item(), 4))