from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
model_name = "sshleifer/distilbart-cnn-12-6"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
long_text = """
Artificial Intelligence (AI) is rapidly transforming industries across the globe. 
From healthcare to finance, AI-powered systems are improving efficiency, accuracy, 
and decision-making. Machine learning models are used to analyze large datasets, 
identify patterns, and make predictions with minimal human intervention. 
In healthcare, AI helps in disease detection, drug discovery, and personalized treatment. 
In finance, it is used for fraud detection, risk assessment, and automated trading. 
Despite its advantages, AI also raises concerns related to job displacement, data privacy, 
and ethical decision-making. As AI continues to evolve, it is important to ensure 
responsible development and deployment.
"""
inputs = tokenizer(long_text, return_tensors="pt", max_length=1024, truncation=True)
outputs = model.generate(
    inputs.input_ids,
    max_length=60,
    min_length=20,
    do_sample=False
)summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Summarization:\n", summary)