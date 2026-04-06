from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')
sentences = [
    "Artificial Intelligence is transforming industries.",
    "Machine learning helps computers learn from data.",
    "I love playing football on weekends.",
    "Data science involves statistics and programming."
]
embeddings = model.encode(sentences)
print("🔹 Embeddings Generated\n")
for i, sentence in enumerate(sentences):
    print(f"Sentence {i+1}: {sentence}")
    print(f"Embedding length: {len(embeddings[i])}")
    print(f"First 5 values: {embeddings[i][:5]}\n")
print("\n🔹 Similarity Scores\n")
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        similarity = util.cos_sim(embeddings[i], embeddings[j])
        print(f"Similarity between Sentence {i+1} & {j+1}: {similarity.item():.4f}")