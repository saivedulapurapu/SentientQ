from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
import os
import json
import numpy as np

from vqc_pipeline import VQCSentimentAnalyzer

app = FastAPI(title="SentientQ API")

# Standard CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Analyzer
print("Initializing VQC Sentiment Analyzer (Loading Trained Weights)...")
analyzer = VQCSentimentAnalyzer(n_qubits=2, n_layers=4)
analyzer.load_weights(os.path.join(os.path.dirname(__file__), "vqc_weights.pt"))
print("VQC Analyzer initialized!")

# Path to the frontend directory
backend_dir = os.path.dirname(__file__)
project_root = os.path.dirname(backend_dir)
frontend_dir = os.path.join(project_root, "frontend")

class AnalyzeRequest(BaseModel):
    text: str

# API ROUTES (Must be defined BEFORE the catch-all static mount)
@app.post("/api/analyze")
def analyze_text(req: AnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        result = analyzer.analyze(req.text)
        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/reputation")
def get_brand_reputation():
    reviews_path = os.path.join(os.path.dirname(__file__), "car_reviews.json")
    if not os.path.exists(reviews_path):
        raise HTTPException(status_code=404, detail="Car reviews dataset not found.")
    
    with open(reviews_path, "r") as f:
        reviews = json.load(f)
    
    brands = {}
    for r in reviews:
        brand = r["brand"]
        if brand not in brands: brands[brand] = []
        brands[brand].append(r["comment"])
    
    reputation_data = []
    # Simplified Pauli-Z for manual reputation calc if needed
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]])
    
    for brand, comments in brands.items():
        pos_scores = []
        neg_scores = []
        rhos = []
        
        # Analyze a representative sample of 10 reviews for speed
        for comment in comments[:10]:
            res = analyzer.analyze(comment)
            if "probabilities" in res:
                pos_scores.append(res["probabilities"]["positive"])
                neg_scores.append(res["probabilities"]["negative"])
            if "final_density_matrix" in res:
                rhos.append(np.array(res["final_density_matrix"]))
        
        if not pos_scores: continue
        
        avg_pos = np.mean(pos_scores)
        avg_neg = np.mean(neg_scores)
        
        # Stability = Tr(rho^2) - Measures how consistent the brand sentiment state is
        rho_brand = np.mean(rhos, axis=0)
        purity = float(np.real(np.trace(np.dot(rho_brand, rho_brand))))
        
        reputation_data.append({
            "brand": brand,
            "sentiment": {
                "positive": float(avg_pos),
                "negative": float(avg_neg)
            },
            "stability": float(purity),
            "review_count": int(len(comments)),
            "sample_reviews": [str(c) for c in comments[:20]],
            "density_matrix": [[float(val.real) for val in row] for row in rho_brand]
        })
    return reputation_data

# UI ROUTES
@app.get("/")
async def read_index():
    return FileResponse(os.path.join(frontend_dir, "index.html"))

@app.get("/reputation_ui")
async def read_reputation():
    return FileResponse(os.path.join(frontend_dir, "reputation.html"))

# CATCH-ALL STATIC MOUNT (Must be LAST)
app.mount("/", StaticFiles(directory=frontend_dir), name="static")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8087)
