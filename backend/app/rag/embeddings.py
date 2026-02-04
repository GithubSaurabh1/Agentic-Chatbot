"""
Embedding model setup and utilities.

This module handles converting text into vector embeddings
using the nomic-embed-text-v1.5 model.

What are embeddings?
- Numerical representations of text (vectors)
- Similar text = similar vectors
- Used for semantic search (meaning-based, not keyword-based)

Example:
    "What is AI?" → [0.12, -0.45, 0.78, ...] (768 numbers)
    "Explain artificial intelligence" → [0.15, -0.42, 0.81, ...]
    These vectors are close together (similar meaning!)

Model: nomic-embed-text-v1.5 (UPGRADED!)
- 768-dimensional vectors (vs 384 for MiniLM)
- 8192 token context window (vs 512 for MiniLM)
- Superior performance on retrieval tasks
- Trained with contrastive learning
- Still fast on CPU
- Free and open source
"""

from sentence_transformers import SentenceTransformer
import sys
import os

# Add backend directory to sys.path to allow running this file directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from app.config import settings
import numpy as np


# ═══════════════════════════════════════════════════════════════════
# GLOBAL MODEL INSTANCE (SINGLETON)
# ═══════════════════════════════════════════════════════════════════

_embedding_model = None
"""
Global embedding model instance.

Why global?
- Loading model is slow (5-10 seconds first time)
- We only want to load it once
- All functions share the same instance
"""


def get_embedding_model():
    """
    Get or create the embedding model (singleton pattern).
    
    The first call loads the model from disk (slow).
    Subsequent calls return the cached instance (fast).
    
    Returns:
        SentenceTransformer: The embedding model
    
    Model Details (nomic-embed-text-v1.5):
        - Size: ~275MB (larger than MiniLM's ~90MB)
        - Dimension: 768
        - Max tokens: 8192
        - Best for: Semantic search, retrieval, similarity
    
    Example:
        model = get_embedding_model()
        embedding = model.encode("Hello world")
    """
    global _embedding_model
    
    if _embedding_model is None:
        print(f"[EMBEDDINGS] Loading model: {settings.EMBEDDING_MODEL}")
        print(f"[EMBEDDINGS] First load will download ~275MB (one-time)")
        print(f"[EMBEDDINGS] This may take 10-30 seconds...")
        
        _embedding_model = SentenceTransformer(
            settings.EMBEDDING_MODEL,
            device='cpu',  # Use CPU (works on all machines)
            trust_remote_code=True  # Required for nomic models
        )
        
        print(f"[EMBEDDINGS] ✓ Model loaded successfully")
        print(f"[EMBEDDINGS] Dimension: {settings.EMBEDDING_DIMENSION}")
        print(f"[EMBEDDINGS] Max tokens: 8192 (can handle long documents!)")
    
    return _embedding_model


# ═══════════════════════════════════════════════════════════════════
# EMBEDDING FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def get_embedding(text: str) -> np.ndarray:
    """
    Generate embedding for a single text.
    
    Converts text into a 768-dimensional vector that represents
    its semantic meaning.
    
    Args:
        text: Input text (up to 8192 tokens)
    
    Returns:
        numpy array of shape (768,) containing the embedding
    
    Example:
        embedding = get_embedding("What is machine learning?")
        print(embedding.shape)  # (768,)
        print(embedding[:5])    # [0.123, -0.456, 0.789, ...]
    
    Performance:
        - CPU: ~10-50ms per text (depending on length)
        - GPU: ~2-10ms per text (if available)
    
    Use cases:
        - Embedding user queries for search
        - Embedding individual documents
        - Computing similarity between texts
    """
    model = get_embedding_model()
    
    # Add task prefix for better performance
    # Nomic models benefit from task-specific prefixes
    prefixed_text = f"search_query: {text}"
    
    # Encode text to vector
    embedding = model.encode(
        prefixed_text,
        convert_to_numpy=True,  # Return numpy array
        normalize_embeddings=True  # Normalize for cosine similarity
    )
    
    return embedding


def get_embeddings_batch(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings for multiple texts (more efficient than one-by-one).
    
    Why use batch?
    - Much faster than calling get_embedding() in a loop
    - Better memory utilization
    - Progress bar shows processing status
    
    Args:
        texts: List of input texts (each up to 8192 tokens)
    
    Returns:
        numpy array of shape (num_texts, 768)
    
    Example:
        texts = ["Hello", "World", "AI is cool"]
        embeddings = get_embeddings_batch(texts)
        print(embeddings.shape)  # (3, 768)
        
        # Access individual embeddings
        hello_embedding = embeddings[0]  # Shape: (768,)
        world_embedding = embeddings[1]  # Shape: (768,)
    
    Performance:
        - Batch of 100: ~1-2 seconds on CPU
        - Batch of 1000: ~10-20 seconds on CPU
    
    Use cases:
        - Processing uploaded documents (many chunks at once)
        - Bulk indexing documents
        - Computing similarities for many texts
    """
    model = get_embedding_model()
    
    # Add task prefix for document chunks
    prefixed_texts = [f"search_document: {text}" for text in texts]
    
    # Encode all texts in one batch
    embeddings = model.encode(
        prefixed_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,  # Show progress for large batches
        batch_size=32  # Process 32 texts at a time
    )
    
    return embeddings


# ═══════════════════════════════════════════════════════════════════
# TESTING
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Test the embedding functions:
    python backend/app/rag/embeddings.py
    """
    
    print("=" * 70)
    print("TESTING EMBEDDINGS (nomic-embed-text-v1.5)")
    print("=" * 70)
    
    # Test 1: Single embedding
    print("\n1️⃣ Single Text Embedding:")
    print("-" * 70)
    text = "What is artificial intelligence?"
    print(f"Text: '{text}'")
    
    embedding = get_embedding(text)
    print(f"✓ Embedding shape: {embedding.shape}")
    print(f"  Embedding type: {type(embedding)}")
    print(f"  First 10 values: {embedding[:10]}")
    print(f"  Min value: {embedding.min():.4f}")
    print(f"  Max value: {embedding.max():.4f}")
    print(f"  Dimension: 768 (improved from 384!)")
    
    # Test 2: Batch embeddings
    print("\n2️⃣ Batch Embeddings:")
    print("-" * 70)
    texts = [
        "Machine learning is a subset of AI",
        "Deep learning uses neural networks",
        "Natural language processing understands text",
        "Computer vision analyzes images"
    ]
    
    print(f"Processing {len(texts)} texts...")
    embeddings = get_embeddings_batch(texts)
    print(f"✓ Result shape: {embeddings.shape}")
    print(f"  Each embedding: {embeddings[0].shape}")
    
    # Test 3: Semantic similarity
    print("\n3️⃣ Semantic Similarity Test:")
    print("-" * 70)
    
    # Compute similarity between texts
    from numpy import dot
    from numpy.linalg import norm
    
    def cosine_similarity(a, b):
        return dot(a, b) / (norm(a) * norm(b))
    
    query = "What is AI?"
    docs = [
        "Artificial intelligence is machine intelligence",
        "Pizza is a popular Italian food",
        "Machine learning is a type of AI"
    ]
    
    query_emb = get_embedding(query)
    doc_embs = get_embeddings_batch(docs)
    
    print(f"Query: '{query}'")
    print("\nSimilarity scores (with better model):")
    for i, doc in enumerate(docs):
        similarity = cosine_similarity(query_emb, doc_embs[i])
        print(f"  {similarity:.4f} - {doc}")
    
    print("\n" + "=" * 70)
    print("✓ Embeddings test complete!")
    print("=" * 70)
    
    print("\n💡 Improvements over MiniLM:")
    print("- 768 dimensions (vs 384) = more nuanced representations")
    print("- 8192 token limit (vs 512) = can handle long documents")
    print("- Better similarity scores (more accurate)")
    print("- Still fast on CPU!")