import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
from transformers import pipeline
extractor = pipeline("feature-extraction", model="bert-base-uncased")
text = "Hello India"
result = extractor(text)
print("Feature Extraction:")
print(f"Number of tokens: {len(result[0])}")
print(f"Vector dimensions per token: {len(result[0][0])}")