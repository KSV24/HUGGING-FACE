from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')
sentence1 = "Machine learning is transforming the world."
sentence2 = "Artificial intelligence is changing industries."
sentence3 = "I like playing cricket on weekends."
embeddings = model.encode([sentence1, sentence2, sentence3])
sim_1_2 = util.cos_sim(embeddings[0], embeddings[1])
sim_1_3 = util.cos_sim(embeddings[0], embeddings[2])
print("Sentence Similarity:\n")
print(f"Similarity (ML vs AI): {sim_1_2.item():.4f}") 
print(f"Similarity (ML vs Cricket): {sim_1_3.item():.4f}")