import requests
import json

base_url = "http://localhost:8087/api/analyze"
cases = [
    "This car is amazing and very fast!",
    "The steering failed and it is terrible.",
    "The weather is ordinary today.",
    "Sushma is crying."
]

for c in cases:
    try:
        res = requests.post(base_url, json={"text": c}, timeout=30).json()
        pos = res["probabilities"]["positive"]
        neg = res["probabilities"]["negative"]
        print(f"Text: {c} | Result: Positive: {pos:.2f}, Negative: {neg:.2f}")
    except Exception as e:
        print(f"Error testing '{c}': {e}")
