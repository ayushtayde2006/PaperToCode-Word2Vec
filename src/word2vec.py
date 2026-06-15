import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import numpy as np
import re
import urllib.request
import zipfile
import os

# ========================
# STEP 1 - Load text8 Dataset
# ========================

def load_text8():
    if not os.path.exists('text8'):
        print("Downloading text8 dataset...")
        urllib.request.urlretrieve(
            'http://mattmahoney.net/dc/text8.zip',
            'text8.zip'
        )
        with zipfile.ZipFile('text8.zip', 'r') as f:
            f.extractall('.')
        print("Download complete!")
    else:
        print("text8 already exists, loading...")
    
    with open('text8', 'r') as f:
        return f.read()[:5000000]  # First 1 million chars

# ========================
# STEP 2 - Prepare Data
# ========================

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    return words

def build_vocab(words, min_count=10):
    word_counts = Counter(words)
    vocab = [w for w, c in word_counts.items() if c >= min_count]
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for i, w in enumerate(vocab)}
    return word2idx, idx2word, vocab

def generate_skipgram_pairs(words, word2idx, window_size=2):
    pairs = []
    words = [w for w in words if w in word2idx]
    
    for i, target in enumerate(words):
        start = max(0, i - window_size)
        end = min(len(words), i + window_size + 1)
        for j in range(start, end):
            if i != j:
                context = words[j]
                pairs.append((word2idx[target], word2idx[context]))
    return pairs

# Load and prepare data
print("Loading text8 dataset...")
text = load_text8()
print(f"Text loaded: {len(text)} characters")

words = preprocess(text)
print(f"Total words: {len(words)}")

word2idx, idx2word, vocab = build_vocab(words, min_count=10)
print(f"Vocabulary size: {len(vocab)}")

pairs = generate_skipgram_pairs(words, word2idx, window_size=2)
print(f"Training pairs: {len(pairs)}")

# ========================
# STEP 3 - Skip-gram Model
# ========================

class Word2Vec(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(Word2Vec, self).__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size)
    
    def forward(self, target):
        embed = self.embeddings(target)
        out = self.output(embed)
        return out

# ========================
# STEP 4 - Training
# ========================

EMBED_DIM = 50
EPOCHS = 10          # Less epochs but much more data!
LEARNING_RATE = 0.01
BATCH_SIZE = 512    # Process in batches for speed

vocab_size = len(vocab)
model = Word2Vec(vocab_size, EMBED_DIM)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Convert to tensors
targets = torch.tensor([p[0] for p in pairs], dtype=torch.long)
contexts = torch.tensor([p[1] for p in pairs], dtype=torch.long)

print("\nTraining Word2Vec on text8...")
print("="*40)

for epoch in range(EPOCHS):
    total_loss = 0
    batches = 0
    
    # Train in batches
    for i in range(0, len(targets), BATCH_SIZE):
        batch_targets = targets[i:i+BATCH_SIZE]
        batch_contexts = contexts[i:i+BATCH_SIZE]
        
        outputs = model(batch_targets)
        loss = criterion(outputs, batch_contexts)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        batches += 1
    
    avg_loss = total_loss / batches
    print(f"Epoch {epoch+1}/{EPOCHS} - Average Loss: {avg_loss:.4f}")

print("="*40)
print("Training Complete!")

# ========================
# STEP 5 - Test Results
# ========================

def get_similar_words(word, word2idx, idx2word, model, top_n=5):
    if word not in word2idx:
        print(f"'{word}' not in vocabulary!")
        return
    
    word_idx = torch.tensor([word2idx[word]])
    word_embed = model.embeddings(word_idx).detach()
    
    similarities = {}
    for w, idx in word2idx.items():
        if w == word:
            continue
        other_idx = torch.tensor([idx])
        other_embed = model.embeddings(other_idx).detach()
        cos_sim = torch.nn.functional.cosine_similarity(
            word_embed, other_embed
        ).item()
        similarities[w] = cos_sim
    
    similar = sorted(similarities.items(),
                    key=lambda x: x[1], reverse=True)[:top_n]
    return similar

def word_analogy(word1, word2, word3, word2idx, idx2word, model):
    if any(w not in word2idx for w in [word1, word2, word3]):
        print(f"One or more words not in vocabulary!")
        return None
    
    e1 = model.embeddings(torch.tensor([word2idx[word1]])).detach()
    e2 = model.embeddings(torch.tensor([word2idx[word2]])).detach()
    e3 = model.embeddings(torch.tensor([word2idx[word3]])).detach()
    
    target = e1 - e2 + e3
    
    similarities = {}
    for w, idx in word2idx.items():
        if w in [word1, word2, word3]:
            continue
        embed = model.embeddings(torch.tensor([idx])).detach()
        cos_sim = torch.nn.functional.cosine_similarity(
            target, embed
        ).item()
        similarities[w] = cos_sim
    
    result = max(similarities.items(), key=lambda x: x[1])
    return result

# Print Results
print("\n" + "="*40)
print("=== WORD SIMILARITY RESULTS ===")
print("="*40)

test_words = ["king", "dog", "france", "learning", "man"]
for word in test_words:
    similar = get_similar_words(word, word2idx, idx2word, model, top_n=5)
    if similar:
        print(f"\nWords similar to '{word}':")
        for w, score in similar:
            print(f"  {w}: {score:.4f}")

print("\n" + "="*40)
print("=== WORD ANALOGY RESULTS ===")
print("="*40)

analogies = [
    ("king", "man", "woman"),
    ("france", "paris", "rome"),
    ("good", "better", "bad"),
]

for w1, w2, w3 in analogies:
    result = word_analogy(w1, w2, w3, word2idx, idx2word, model)
    if result:
        print(f"\n{w1} - {w2} + {w3} = {result[0]} ({result[1]:.4f})")

print("\n" + "="*40)
print("=== TRAINING SUMMARY ===")
print("="*40)
print(f"Dataset         : text8 (1M characters)")
print(f"Vocabulary Size : {vocab_size}")
print(f"Embedding Dim   : {EMBED_DIM}")
print(f"Training Pairs  : {len(pairs)}")
print(f"Epochs          : {EPOCHS}")
print(f"Batch Size      : {BATCH_SIZE}")
print(f"Final Loss      : {avg_loss:.4f}")
print(f"Architecture    : Skip-gram Word2Vec")
print("="*40)