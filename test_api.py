import requests
import json

url = "http://localhost:8081/api/analyze"
payload = {"text": "The service was disgusting."}
headers = {"Content-Type": "application/json"}

response = requests.post(url, json=payload, headers=headers)
if response.status_code == 200:
    data = response.json()
    print(json.dumps(data["density_matrices"][-1], indent=2))
else:
    print(f"Error: {response.status_code}")
    print(response.text)
