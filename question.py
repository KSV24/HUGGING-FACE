import os
import logging
import warnings
from transformers import pipeline
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
qa_pipeline = pipeline(
    "question-answering",
    model="deepset/roberta-base-squad2"
)
context = "Google is a top company in technology."
question = "What is Google?"
result = qa_pipeline(question=question, context=context)
print("Answer:", result["answer"])