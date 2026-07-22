from openai import OpenAI
import dotenv
import os
import numpy as np

dotenv.load_dotenv()

openai_api_key = os.environ.get("OPENROUTER_API_KEY")
base_url = "https://openrouter.ai/api/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=base_url
)
text1 = 'Agentic AI'
text2 = 'Autonomous Software Agent'

response1 = client.embeddings.create(
    model = "text-embedding-3-small",
    input = text1
)
response2 = client.embeddings.create(
    model = "text-embedding-3-small",
    input = text2
)

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)

openAIResult1 = response1.data[0].embedding
openAIResult2 = response2.data[0].embedding

print("Embedding for text1:", openAIResult1)
print(openAIResult1)

print('---------------------------------------')

print("Embedding for text2:", openAIResult2)
print(openAIResult2)

print('---------------------------------------')

print('Cosine Similarity')
print(cosine_similarity(openAIResult1, openAIResult2))