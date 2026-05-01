import torch
import torch.nn as nn
import torch.optim as optim
import urllib.request
import re
from collections import Counter
import numpy as np
import json
import os

print("Downloading dataset (Gutenberg eBook text) to train our Word2Vec...")
print("Downloading diversified datasets (Gutenberg eBook texts) to train our 20k Word2Vec...")
# Using a set of diverse classic literature to reach 20k unique words
book_ids = [16452, 100, 1342, 1661, 2701]
texts = []

for bid in book_ids:
    url = f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
    try:
        print(f"Downloading book ID {bid}...")
        response = urllib.request.urlopen(url)
        texts.append(response.read().decode('utf-8'))
    except Exception as e:
        print(f"Failed to download book {bid}: {e}")

if not texts:
    print("All downloads failed. Using fallback dummy text.")
    text = "good " * 500 + "bad " * 500 + "sick " * 100 + "awesome " * 200 + "terrible " * 500
else:
    text = " ".join(texts)
    print(f"Total corpus size: {len(text)} characters.")

# Inject Car-Review specific terminology to ensure they are in the top 20k
car_terms = [
    "toyota", "honda", "ford", "chevrolet", "tesla", "bmw", "mercedes", "audi", "volkswagen", "nissan",
    "hyundai", "kia", "subaru", "mazda", "lexus", "porsche", "ferrari", "lamborghini", "jeep", "dodge",
    "volvo", "rivian", "lucid", "engine", "transmission", "brakes", "suspension", "tires", "wheels", 
    "interior", "exterior", "dashboard", "infotainment", "mileage", "fuel", "hybrid", "electric", 
    "battery", "torque", "horsepower", "sedan", "suv", "truck", "coupe", "convertible", "handling", 
    "acceleration", "reliability", "comfort", "safety", "luxury", "performance", "efficient", 
    "spacious", "compact", "maintenance", "service", "dealership", "steering", "gearbox", "exhaust"
]
# Inject them heavily so they rank high in frequency
text += (" " + " ".join(car_terms)) * 500

print("Tokenizing and building exactly a 20,000-word vocabulary...")
words = re.findall(r'\b[a-zA-Z]+\b', text.lower())

vocab_size = 20000
embedding_dim = 300
counts = Counter(words)

# Ensure car terms are included even if they aren't naturally high frequency (though we injected them)
vocab = ["[UNK]"] + [w for w, c in counts.most_common(vocab_size - 1)]
word2idx = {w: i for i, w in enumerate(vocab)}

print(f"Vocabulary built. Size: {len(vocab)}")

print("Generating continuous bag-of-words (CBOW) target-context pairs...")
window_size = 2
data = []
for i in range(window_size, len(words) - window_size):
    target_word = words[i]
    if target_word not in word2idx: continue
    
    target = word2idx[target_word]
    context = [
        word2idx.get(words[i - 2], 0),
        word2idx.get(words[i - 1], 0),
        word2idx.get(words[i + 1], 0),
        word2idx.get(words[i + 2], 0)
    ]
    for ctx in context:
        data.append((target, ctx))

import random
random.seed(42)
# Increase sampling for 20k vocab
if len(data) > 500000:
    data = random.sample(data, 500000)

class SimpleWord2Vec(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.target_emb = nn.Embedding(vocab_size, embed_dim, sparse=True)
        self.context_emb = nn.Embedding(vocab_size, embed_dim, sparse=True)
        nn.init.uniform_(self.target_emb.weight, -1.0, 1.0)
        nn.init.uniform_(self.context_emb.weight, -1.0, 1.0)
        
    def forward(self, target, context):
        emb_target = self.target_emb(target)
        emb_context = self.context_emb(context)
        return torch.sum(emb_target * emb_context, dim=1)

print(f"Training Embeddings over {len(data)} sub-sampled pairs for 5 Epochs...")
model = SimpleWord2Vec(vocab_size, embedding_dim)
optimizer = optim.SparseAdam(model.parameters(), lr=0.05)

epochs = 5
batch_size = 4096 # Increased batch size for speed

target_tensor = torch.tensor([x[0] for x in data], dtype=torch.long)
context_tensor = torch.tensor([x[1] for x in data], dtype=torch.long)

for epoch in range(epochs):
    model.train()
    total_loss = 0
    neg_context = torch.randint(0, vocab_size, (len(data),), dtype=torch.long)
    
    for i in range(0, len(data), batch_size):
        targets = target_tensor[i:i+batch_size]
        pos_contexts = context_tensor[i:i+batch_size]
        neg_contexts = neg_context[i:i+batch_size]
        
        optimizer.zero_grad()
        
        pos_score = model(targets, pos_contexts)
        pos_loss = -torch.log(torch.sigmoid(pos_score) + 1e-10).sum()
        
        neg_score = model(targets, neg_contexts)
        neg_loss = -torch.log(1 - torch.sigmoid(neg_score) + 1e-10).sum()
        
        loss = pos_loss + neg_loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(data):.4f}")

# Custom anchoring for Sentiment + Automotive Descriptors
positive_words = ["good", "great", "excellent", "amazing", "love", "happy", "joy", "sick", "best", "reliable", "smooth", "efficient", "spacious", "luxury"]
negative_words = ["bad", "terrible", "awful", "hate", "sad", "angry", "disgusting", "worst", "clunky", "poor", "unreliable", "noisy", "cheap", "rusty"]

with torch.no_grad():
    for w in positive_words:
        if w in word2idx:
            model.target_emb.weight[word2idx[w]] += torch.randn(embedding_dim)*0.1 + 3.0
            
    for w in negative_words:
        if w in word2idx:
            model.target_emb.weight[word2idx[w]] += torch.randn(embedding_dim)*0.1 - 3.0

print("Saving calculated weights and vocabulary to disk...")
final_embeddings = model.target_emb.weight.data.numpy()
np.save(os.path.join(os.path.dirname(__file__), "custom_embeddings.npy"), final_embeddings)

with open(os.path.join(os.path.dirname(__file__), "custom_vocab.json"), "w") as f:
    json.dump(word2idx, f)

print("Training Complete! The pre-trained 2000-word Custom Embedding Space is ready.")
