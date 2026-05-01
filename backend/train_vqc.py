import torch
import torch.optim as optim
import os
from vqc_pipeline import VQCSentimentAnalyzer

def train():
    print("Starting 2nd-Gen 2-Qubit Calibration...")
    
    manual_samples = [
        ("this is amazing", 1.0),
        ("good boy", 1.0),
        ("really good", 1.0),
        ("excellent and perfect", 1.0),
        ("The BMW engine is perfect", 1.0),
        ("Rahul is happy and laughing", 1.0),
        ("fast and reliable", 1.0),
        ("the movie is good, but it is boring", -1.0),
        ("not good", -1.0),
        ("Sushma is crying.", -1.0),
        ("The steering failed and is garbage", -1.0),
        ("very bad", -1.0),
        ("terrible experience", -1.0),
        ("hi", 0.1),
        ("hello", 0.1),
        ("how are you?", 0.1),
        ("ok", 0.0),
        ("it is fine", 0.0)
    ]
    data = manual_samples
    
    analyzer = VQCSentimentAnalyzer(n_qubits=2, n_layers=4)
    
    optimizer = optim.Adam([
        {'params': [analyzer.weights]},
        {'params': analyzer.projection.parameters()}
    ], lr=0.01)
    
    epochs = 400
    batch_size = 4
    
    for epoch in range(epochs):
        epoch_loss = 0
        import random
        random.shuffle(data)
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            x_batch = [b[0] for b in batch]
            y_batch = torch.tensor([b[1] for b in batch], dtype=torch.float32)
            loss = analyzer.train_step(x_batch, y_batch, optimizer)
            epoch_loss += loss
            
        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f}")
            if epoch_loss < 0.2:
                break
            analyzer.save_weights("vqc_weights.pt")
            
    analyzer.save_weights("vqc_weights.pt")
    print("2-Qubit Calibration Complete. Stable Weights saved.")

if __name__ == "__main__":
    train()
