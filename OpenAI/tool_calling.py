from openai import OpenAI
import dotenv
import os
dotenv.load_dotenv()
import json

openai_api_key = os.environ.get("OPENROUTER_API_KEY")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=OPENROUTER_BASE_URL
)

def calculate(expression):
    result = eval(expression)
    return str(result)

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculates a mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                    }
                },
                "required": ["expression"]
            }
        }
    }
]

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 34 * 98 * 78?"},
]

response = client.chat.completions.create(
    model="google/gemma-4-31b-it:free",
    messages=messages,
    tools=tools,
)

message = response.choices[0].message

if message.tool_calls:
    print('tool used')

    tool_call = message.tool_calls[0]
    print(tool_call.function.name)
    args = json.loads(tool_call.function.arguments)
    result = calculate(args['expression'])
    print(result)

    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        }
    )

    follow_up_response = client.chat.completions.create(
        model="qwen/qwen-2.5-72b-instruct:free",
        messages=messages,
        tools=tools,
    )
    print(follow_up_response.choices[0].message.content)

else:
    print('tool not used')
    print(message.content)