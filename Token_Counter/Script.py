import tiktoken

def countTokens(data: str, model_name: str) -> int:
    encoding = tiktoken.encoding_for_model(model_name)
    tokens = encoding.encode(data)
    return len(tokens)

def estimateCost(token_count: int, model_name: str) -> float:
    PRICE_PER_MILLION = 0.50 
    
    cost = (token_count / 1_000_000) * PRICE_PER_MILLION
    return cost

data = input("Enter a string: ")
model_name = "gpt-3.5-turbo"

token_count = countTokens(data, model_name)
estimated_cost = estimateCost(token_count, model_name)

print(f"Token count: {token_count}")
print(f"Estimated Input Cost: ${estimated_cost:.6f}")
