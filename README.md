# SentientQ: Quantum-Powered Sentiment & Reputation Engine

SentientQ bridges quantum computing and sentiment analysis. It maps custom word embeddings into a 2-qubit Variational Quantum Circuit to evaluate text sentiment. Features a Python/FastAPI backend and a real-time glassmorphism frontend dashboard to visualize mathematical physics, brand stability (Trace-Purity), and latent sentiment patterns.

## Features
- **Variational Quantum Circuit Engine:** Uses PennyLane to encode word embeddings as rotation angles and learns sentiment patterns via variational layers.
- **Trace-Purity Measurement:** Calculates the stability of brand reputation based on real-world car reviews.
- **Real-Time Glassmorphism Dashboard:** Interactive visualizer displaying latent mapping, word/sentence density, and measurement collapse in real-time.
- **Custom Word Embeddings:** Custom Word2Vec model trained on 20,000 words specifically for this pipeline.

## Project Structure
- `backend/`: The computational "Brain" utilizing Python, FastAPI, NumPy, and PennyLane.
- `frontend/`: The visual "Face" built with HTML, CSS, and JS (Glassmorphism aesthetics).
- `PROJECT_LOGIC_EXPLAINED.txt`: Complete manual detailing the physics, math, and project architecture.

## Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd SentientQ
   ```

2. **Set up the Backend**
   Navigate to the `backend` directory and install dependencies:
   ```bash
   cd backend
   python -m venv venv
   # Activate virtual environment (Windows)
   venv\Scripts\activate
   # Activate virtual environment (Mac/Linux)
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

3. **Run the API Server**
   ```bash
   uvicorn main:app --reload
   ```

4. **Launch the Frontend**
   Simply open `frontend/index.html` or `frontend/reputation.html` in any web browser.

## Tech Stack
- **Backend:** Python, FastAPI, NumPy, PennyLane, Scikit-learn
- **Frontend:** Vanilla HTML5, CSS3 (Glassmorphism), JavaScript
- **Machine Learning:** Word2Vec (Word Embeddings), Variational Quantum Circuits (VQC)
