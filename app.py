from sentence_transformers import SentenceTransformer, util

print("=" * 60)
print("        AI Semantic Search")
print("=" * 60)

# Load embedding model
print("\nLoading Embedding Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample documents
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

print("\nDocuments Loaded Successfully!")

while True:

    print("\n-----------------------------------------")
    query = input("Enter your search query (or type 'exit'): ")

    if query.lower() == "exit":
        print("\nThank You!")
        break

    # Generate embeddings
    query_embedding = model.encode(query, convert_to_tensor=True)
    document_embeddings = model.encode(documents, convert_to_tensor=True)

    # Calculate similarity
    scores = util.cos_sim(query_embedding, document_embeddings)

    # Best match
    best_match = scores.argmax().item()

    print("\nBest Matching Document:")
    print(documents[best_match])

    print("\nSimilarity Score:")
    print(round(scores[0][best_match].item(), 4))