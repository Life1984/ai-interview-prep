"""
SBERT resume classifier

Requires:
    pip install -U sentence-transformers
"""

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from pathlib import Path

# SETTINGS
DATA_FILE = Path("data/raw/Resume.csv") # will be changed to preprocessed data later
RESULTS_DIR = Path("data/outputs")
# https://www.sbert.net/docs/sentence_transformer/pretrained_models.html
MODEL_NAME = "all-MiniLM-L6-v2"  # balance between speed and performance
BATCH_SIZE = 64 # number of resume chunks to process at once with SBERT


CHUNK_SIZE = 200  # number of words per chunk   
# split resumes into chunks 
# text input > 256 words is truncated by SBERT - https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
def chunk(text, size=CHUNK_SIZE):
    words = text.split()
    if not words:
        return [""]
    pieces = []
    for i in range(0, len(words), size):
        pieces.append(" ".join(words[i:i + size]))
    return pieces

# Use SBERT to embed resumes into a list of numbers (vectors) for each resume
def embed_resumes(model, resume_texts):
    all_chunks = []
    owner_indices = []
    for resume_num, text in enumerate(resume_texts):
        chunks = chunk(text)
        all_chunks.extend(chunks)
        owner_indices.extend([resume_num] * len(chunks))

    chunk_vectors = model.encode(all_chunks, batch_size=BATCH_SIZE, show_progress_bar=True)

    # Average the chunks for each resume to get a single vector per resume
    num_numbers = chunk_vectors.shape[1] # number of numbers in each vector
    resume_vectors = np.zeros((len(resume_texts), num_numbers)) # running sum for each resume
    counts = np.zeros(len(resume_texts)) # resume chunk counts

    # Sum the chunk vectors for each resume
    for chunk_number in range(len(owner_indices)):
        resume_number = owner_indices[chunk_number]
        resume_vectors[resume_number] += chunk_vectors[chunk_number]
        counts[resume_number] += 1

    # Normalize the resume vectors by the number of chunks
    for i in range(len(resume_texts)):
        if counts[i] > 0:
            resume_vectors[i] /= counts[i]

    return resume_vectors

# Main function to execute the embedding process: not the final version
def main():
    df = pd.read_csv(DATA_FILE)
    vectors = embed_resumes(SentenceTransformer(MODEL_NAME), df["Resume_str"].tolist())
    print("embedding table shape:", vectors.shape)   # expect (number of resumes, 384)

if __name__ == "__main__":
    main()