import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

text_input = "I love AI"
token = tokenizer(text_input, return_tensors="pt")

with torch.no_grad():
    output = model(**token)

print(output.logits)
