import json
import pickle
from pathlib import Path

import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer


def generate_synthetic_texts(n_samples: int = 100_000) -> list[str]:
    templates = [
        "This is sample text number {}",
        "Document {} contains important information",
        "Query {} for testing purposes",
        "Item number {} in the catalog",
        "Record {} from database entry",
        "Message {} sent at timestamp",
        "Article {} about machine learning",
        "Review {} for product evaluation",
        "Comment {} from user feedback",
        "Note {} for future reference",
    ]
    
    texts = []
    for i in range(n_samples):
        template = templates[i % len(templates)]
        texts.append(template.format(i))
    
    return texts


def compute_embeddings(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 256,
) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embeddings.astype(np.float32)


def build_faiss_index(
    embeddings: np.ndarray,
    num_clusters: int = 100,
) -> faiss.Index:
    d = embeddings.shape[1]
    
    if num_clusters > 0:
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(
            quantizer, d, num_clusters, faiss.METRIC_INNER_PRODUCT
        )
        index.train(embeddings)
    else:
        index = faiss.IndexFlatIP(d)
    
    index.add(embeddings)
    return index


def save_artifacts(
    embeddings: np.ndarray,
    texts: list[str],
    index: faiss.Index,
    output_dir: str = "artifacts"
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    np.save(output_path / "embeddings.npy", embeddings)
    print(f"Embeddings saved: {embeddings.shape}")
    
    with open(output_path / "texts.pkl", "wb") as f:
        pickle.dump(texts, f)
    print(f"Texts saved: {len(texts)} items")
    
    if hasattr(index, 'index'):
        cpu_index = faiss.index_gpu_to_cpu(index)
    else:
        cpu_index = index
    
    faiss.write_index(cpu_index, str(output_path / "faiss_index.bin"))
    print(f"FAISS index saved")
    
    metadata = {
        "n_samples": len(texts),
        "embedding_dim": embeddings.shape[1],
        "model_name": "sentence-transformers/all-MiniLM-L6-v2"
    }
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved")


def main():
    N_SAMPLES = 100_000
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    BATCH_SIZE = 256
    OUTPUT_DIR = "artifacts"
    NUM_CLUSTERS = 100
    
    print(f"=== Generating {N_SAMPLES} embeddings ===")
    
    print(f"\n1. Loading model: {MODEL_NAME}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {device}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    
    print(f"\n2. Generating {N_SAMPLES} texts...")
    texts = generate_synthetic_texts(N_SAMPLES)
    print(f"   Created texts: {len(texts)}")
    
    print(f"\n3. Computing embeddings (batch_size={BATCH_SIZE})...")
    embeddings = compute_embeddings(model, texts, batch_size=BATCH_SIZE)
    print(f"   Embeddings shape: {embeddings.shape}")
    
    print(f"\n4. Building FAISS index (clusters={NUM_CLUSTERS})...")
    index = build_faiss_index(embeddings, num_clusters=NUM_CLUSTERS)
    print(f"   Index created. Total vectors: {index.ntotal}")
    
    print(f"\n5. Testing search...")
    test_query = embeddings[42:43]
    D, I = index.search(test_query, k=5)
    print(f"   Query: text #42")
    print(f"   Found indices: {I[0]}")
    print(f"   Distances: {D[0]}")
    assert I[0][0] == 42, "Error: first result should be the query itself!"
    print(f"   [OK] Search test passed!")
    
    print(f"\n6. Saving artifacts to {OUTPUT_DIR}/...")
    save_artifacts(embeddings, texts, index, OUTPUT_DIR)
    
    print(f"\n=== Done! ===")


if __name__ == "__main__":
    main()
