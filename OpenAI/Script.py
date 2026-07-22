from openai import OpenAI
import os
import dotenv

dotenv.load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY
)

history = [
    {"role": "system", "content": "you are a helpful assistant"},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello! How can I assist you today?"},
    {"role": "user", "content": "what is openrouter?"}
]

response = client.chat.completions.create(
    model = "google/gemma-4-26b-a4b-it:free",
    messages = history,
    temperature = 0.2,
    top_p = .5,
    max_tokens = 500,
    stream = True
)

reply = ''

for chunk in response:
    reply += chunk.choices[0].delta.content
    print(chunk.choices[0].delta.content, end='')

history.append(
    {"role": "assistant", "content": reply}
)

# print(reply)