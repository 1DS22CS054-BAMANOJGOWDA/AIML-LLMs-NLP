from transformers import pipeline
_ = pipeline("text2text-generation", model="google/flan-t5-base")
