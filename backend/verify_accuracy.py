import requests
import json

base_url = "http://localhost:8087/api/analyze"

test_cases = [
    "the movie is good, but it is boring",
    "it is not bad actually good",
    "Sushma is crying.",
    "This Tesla is amazing!"
]

print("--- Final Accuracy Verification ---")
for text in test_cases:
    try:
        res = requests.post(base_url, json={"text": text})
        data = res.json()
        pos = data["probabilities"]["positive"]
        neg = data["probabilities"]["negative"]
        verdict = "POSITIVE" if pos > neg else "NEGATIVE"
        print(f"Text: '{text}'")
        print(f"  Pos: {pos*100:.1f}% | Neg: {neg*100:.1f}% | Verdict: {verdict}")
        print("-" * 30)
    except Exception as e:
        print(f"Error testing '{text}': {e}")
