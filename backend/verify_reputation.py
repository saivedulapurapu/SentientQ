import requests
import json

try:
    res = requests.get('http://localhost:8087/api/reputation')
    print(f"Status: {res.status_code}")
    if res.status_code == 200:
        data = res.json()
        print(f"Brands Found: {[b['brand'] for b in data]}")
    else:
        print(f"Error Body: {res.text}")
except Exception as e:
    print(f"Caught Exception: {e}")
