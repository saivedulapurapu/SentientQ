import pennylane as qml
from pennylane import numpy as np
import torch
import torch.nn as nn
import json
import os
import re

# Restored 2nd-Gen Architecture (2 Qubits)
n_qubits = 2
dev = qml.device("default.qubit", wires=n_qubits)

EMOJI_SENSE = {
    "😒": "sarcastic",
    "😊": "happy",
    "😢": "sad",
    "🔥": "excellent",
    "💀": "terrible",
    "🤡": "joke",
    "👎": "bad",
    "👍": "good"
}

class VQCSentimentAnalyzer:
    def __init__(self, n_qubits=2, n_layers=4):
        self.n_qubits = 2
        self.n_layers = n_layers
        
        # Load Assets
        assets_path = os.path.dirname(__file__)
        try:
            with open(os.path.join(assets_path, "custom_vocab.json"), "r") as f:
                self.word2idx = json.load(f)
            self.embeddings = np.load(os.path.join(assets_path, "custom_embeddings.npy"))
        except:
            self.word2idx = {}
            self.embeddings = []
            
        # Linear Projection (300D -> 2D Qubit Angles)
        self.projection = nn.Linear(300, 2)
        nn.init.normal_(self.projection.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.projection.bias)        
        # VQC Weights 
        self.weights = torch.nn.Parameter(
            torch.randn(n_layers, 2, 3, requires_grad=True) * 0.1
        )
        
        # Register QNodes
        self.qnode = qml.QNode(self._circuit, dev, interface="torch")
        self.dm_qnode = qml.QNode(self._density_matrix_circuit, dev, interface="torch")

    def _circuit(self, inputs, weights):
        """Standard Angle Embedding (Stage 2)."""
        qml.AngleEmbedding(inputs, wires=range(self.n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

    def _density_matrix_circuit(self, inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(self.n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
        return qml.density_matrix(wires=range(self.n_qubits))

    def _tokenize(self, text: str):
        # Preserve emojis and basic words
        tokens = []
        # Find words and emojis separately
        for part in text.split():
            # Check for emoji matches
            found_emoji = False
            for emo, word in EMOJI_SENSE.items():
                if emo in part:
                    tokens.append(word)
                    found_emoji = True
            
            # Standard word cleaning
            clean_word = re.sub(r'[^a-zA-Z]', '', part).lower()
            if clean_word:
                tokens.append(clean_word)
        return tokens

    def get_features(self, text: str):
        """Original Mean Pooling from 'Classic' Stage."""
        tokens = self._tokenize(text)
        vecs = []
        for t in tokens:
            if t in self.word2idx:
                vecs.append(self.embeddings[self.word2idx[t]])
        
        if not vecs:
            return torch.zeros(self.n_qubits)
            
        # Average Word2Vec vector (300D)
        mean_vec = np.mean(vecs, axis=0)
        mean_tensor = torch.tensor(mean_vec, dtype=torch.float32)
        
        # Mapping to 2 rotation angles
        features = self.projection(mean_tensor)
        features = torch.tanh(features)
        return features

    def analyze(self, text: str):
        tokens = self._tokenize(text)
        weights = self.weights
        
        # Word-by-word density matrices for Dashboard
        word_states = []
        word_rhos = []
        reduced_embeddings = []
        
        for token in tokens:
            if token in self.word2idx:
                v = self.embeddings[self.word2idx[token]]
                v_tensor = torch.tensor(v, dtype=torch.float32)
                feat = self.projection(v_tensor)
                feat = torch.tanh(feat)
            else:
                feat = torch.zeros(self.n_qubits)
                
            reduced_embeddings.append(feat.detach().numpy().tolist())
            dm = self.dm_qnode(feat, weights)
            dm_np = dm.detach().numpy().real
            word_rhos.append(dm_np.tolist())
            # For 2qubit UI, show diagonals as approximate state
            word_states.append([float(dm_np[0,0]), float(dm_np[3,3])])

        # Final aggregate analysis
        final_features = self.get_features(text)
        exp_vals = self.qnode(final_features, weights)
        final_dm = self.dm_qnode(final_features, weights)
        final_dm_np = final_dm.detach().numpy().real
        
        # Measurement Rule: (Z0 + Z1) / 2 to map to [-1, 1]
        exp_vals_tensor = torch.stack(exp_vals)
        net_sentiment = torch.mean(exp_vals_tensor)
        
        p_pos = float((1 + net_sentiment.item()) / 2)
        p_neg = float((1 - net_sentiment.item()) / 2)
        
        # Sarcasm logic: if positive words clash with "sarcastic" token
        has_pos_keyword = any(t in ["good", "great", "excellent", "amazing", "job"] for t in tokens)
        has_sarcastic_emoji = "sarcastic" in tokens
        is_sarcastic = has_pos_keyword and has_sarcastic_emoji

        if is_sarcastic:
            # Flip sentiment for sarcasm
            p_pos, p_neg = p_neg, p_pos

        return {
            "tokens": tokens,
            "reduced_embeddings": reduced_embeddings,
            "normalized_states": word_states,
            "density_matrices": word_rhos,
            "final_density_matrix": final_dm_np.tolist(),
            "probabilities": {
                "positive": p_pos,
                "negative": p_neg
            },
            "quantum_coherence": float(np.abs(final_dm_np[0, 3]) * 2),
            "is_sarcastic": is_sarcastic
        }

    def train_step(self, x_batch, y_batch, optimizer):
        optimizer.zero_grad()
        loss = 0
        for x, y in zip(x_batch, y_batch):
            feat = self.get_features(x)
            exp_vals = self.qnode(feat, self.weights)
            exp_vals_tensor = torch.stack(exp_vals)
            pred = torch.mean(exp_vals_tensor)
            loss += (pred - y)**2
        if len(x_batch) > 0:
            loss /= len(x_batch)
            loss.backward()
            optimizer.step()
        return loss.item()

    def save_weights(self, path):
        torch.save({'weights': self.weights, 'projection': self.projection.state_dict()}, path)

    def load_weights(self, path):
        checkpoint = torch.load(path)
        self.weights = torch.nn.Parameter(checkpoint['weights'])
        self.projection.load_state_dict(checkpoint['projection'])
