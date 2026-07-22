# OpenAI / OpenRouter Chat Demo

This project demonstrates a basic chat-completions workflow using the OpenAI Python SDK with OpenRouter as the base URL.

## What it does

- Loads an API key from the environment
- Creates a chat history
- Streams a model response
- Appends the assistant reply back into history

## Main script

- `Script.py`

## Concepts practiced

- Chat completions
- Streaming responses
- Environment-based secrets
- API client setup

## Run it

Add your `OPENROUTER_API_KEY` to a `.env` file, then run:

```bash
python Script.py
```
