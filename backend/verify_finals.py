import requests

base_url = "http://localhost:8087/api/analyze"
cases = [
    "the movie is good, but it is boring",
    "it is not bad actually good",
    "Sushma is crying.",
    "This Tesla is amazing and I love it!"
]

print("--- Hackathon Finals Verification ---")
for c in cases:
    try:
        res = requests.post(base_url, json={"text": c}).json()
        p = res['probabilities']
        verdict = "POSITIVE" if p['positive'] > p['negative'] else "NEGATIVE"
        print(f"Input: {c}")
        print(f"Probabilities: Pos={p['positive']:.4f}, Neg={p['negative']:.4f}")
        print(f"Verdict: {verdict}\n")
    except Exception as e:
        print(f"Error checking '{c}': {e}")
