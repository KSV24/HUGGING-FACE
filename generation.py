from transformers import pipeline
generator = pipeline("text-generation", model="gpt2")
prompt = "In the future, artificial intelligence will"
result = generator(prompt, max_new_tokens=30, num_return_sequences=1)
print("Text Generation:\n", result[0]['generated_text'])