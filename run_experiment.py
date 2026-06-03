#!/usr/bin/env python
"""Run experiment and save results"""
import warnings
warnings.filterwarnings('ignore')
import os
# Disable multiprocessing for FAISS
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['FAISS_NO_TORCH'] = '1'

import sys
import json

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

print("Starting experiment script...", flush=True)

import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from src.models.embeddings import ModelRegistry
from src.data.dataset import load_raw_dataset, prepare_dataset
from src.data.preprocessing import split_dataset

print("Loading data...", flush=True)
df = load_raw_dataset('data/raw/tnews_raw.csv')
df = prepare_dataset(df)

# Use smaller subset
df_small = df.groupby('labels', group_keys=False).apply(lambda x: x.sample(min(len(x), 100), random_state=42))
print(f"Using {len(df_small)} samples", flush=True)

train_df, val_df, test_df = split_dataset(df_small)
print(f"Split: train={len(train_df)}, test={len(test_df)}", flush=True)

train_texts = train_df['text'].tolist()
train_labels = train_df['labels'].tolist()
test_texts = test_df['text'].tolist()
test_labels = test_df['labels'].tolist()

print("Loading model...", flush=True)
model = ModelRegistry.create('bge-small-zh')
print("Model loaded", flush=True)

print("Encoding training data...", flush=True)
train_embeddings = model.encode(train_texts, batch_size=32, show_progress=False)
print(f"Train embeddings shape: {train_embeddings.shape}", flush=True)

print("Encoding test data...", flush=True)
test_embeddings = model.encode(test_texts, batch_size=32, show_progress=False)
print(f"Test embeddings shape: {test_embeddings.shape}", flush=True)

# Normalize for cosine similarity
train_embeddings = train_embeddings / np.linalg.norm(train_embeddings, axis=1, keepdims=True)
test_embeddings = test_embeddings / np.linalg.norm(test_embeddings, axis=1, keepdims=True)

# Build FAISS index
print("Building FAISS index...", flush=True)
import faiss
faiss.omp_set_num_threads(1)  # Single-threaded
dimension = train_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(train_embeddings.astype('float32'))
print(f"FAISS index: {index.ntotal} vectors", flush=True)

# Search (batch by batch to avoid memory issues)
print("Searching...", flush=True)
batch_size = 100
all_predictions = []
all_distances = []

for i in range(0, len(test_embeddings), batch_size):
    batch = test_embeddings[i:i+batch_size].astype('float32')
    d, idx = index.search(batch, k=10)
    all_distances.append(d)
    
    for j in range(len(batch)):
        top_labels = [train_labels[x] for x in idx[j]]
        from collections import Counter
        vote = Counter(top_labels).most_common(1)[0][0]
        all_predictions.append(vote)
    print(f"  Processed {i+len(batch)}/{len(test_embeddings)} queries", flush=True)

predictions = np.array(all_predictions)

# Evaluate
acc = accuracy_score(test_labels, predictions)
f1_macro = f1_score(test_labels, predictions, average='macro')
f1_micro = f1_score(test_labels, predictions, average='micro')

print("\n" + "="*60, flush=True)
print("RESULTS", flush=True)
print("="*60, flush=True)
print(f"Accuracy:  {acc:.4f}", flush=True)
print(f"F1-macro:  {f1_macro:.4f}", flush=True)
print(f"F1-micro:  {f1_micro:.4f}", flush=True)
print("="*60, flush=True)

# Save results
results = {
    "model": "bge-small-zh",
    "train_samples": len(train_texts),
    "test_samples": len(test_texts),
    "accuracy": float(acc),
    "f1_macro": float(f1_macro),
    "f1_micro": float(f1_micro)
}

with open("experiments/results_subset.json", "w") as f:
    json.dump(results, f, indent=2)
print("Results saved to experiments/results_subset.json", flush=True)
print("DONE!", flush=True)
