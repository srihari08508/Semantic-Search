from sentence_transformers import SentenceTransformer

print("=" * 60)
print("          EMBEDDINGS DEMO")
print("=" * 60)

# Load Model
print("\nLoading Embedding Model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model Loaded Successfully!\n")

while True:

    text = input("Enter a sentence (or type 'exit'): ")

    if text.lower() == "exit":
        print("\nThank You!")
        break

    # Generate Embedding
    embedding = model.encode(text)

    print("\nOriginal Text:")
    print(text)

    print("\nEmbedding Length:")
    print(len(embedding))

    print("\nFirst 10 Values of Embedding:")
    print(embedding[:10])

    print("\n" + "-" * 60)