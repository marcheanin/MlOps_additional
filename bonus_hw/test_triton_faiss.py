import json
import pickle
from pathlib import Path

import numpy as np
import tritonclient.http as httpclient
from sentence_transformers import SentenceTransformer


def load_artifacts(artifacts_dir: str = "artifacts"):
    artifacts_path = Path(artifacts_dir)
    
    with open(artifacts_path / "texts.pkl", "rb") as f:
        texts = pickle.load(f)
    
    embeddings = np.load(artifacts_path / "embeddings.npy")
    
    with open(artifacts_path / "metadata.json", "r") as f:
        metadata = json.load(f)
    
    return texts, embeddings, metadata


def get_embedding(model: SentenceTransformer, text: str) -> np.ndarray:
    embedding = model.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embedding.astype(np.float32)[0]


def query_triton(
    client: httpclient.InferenceServerClient,
    embedding: np.ndarray,
    top_k: int = 10,
    model_name: str = "faiss_search"
) -> tuple[np.ndarray, np.ndarray]:
    embedding = embedding.flatten().astype(np.float32)
    
    inputs = [
        httpclient.InferInput("QUERY_EMBEDDING", [384], "FP32"),
        httpclient.InferInput("TOP_K", [1], "INT32")
    ]
    
    inputs[0].set_data_from_numpy(embedding)
    inputs[1].set_data_from_numpy(np.array([top_k], dtype=np.int32))
    
    outputs = [
        httpclient.InferRequestedOutput("NEIGHBOR_IDS"),
        httpclient.InferRequestedOutput("DISTANCES")
    ]
    
    response = client.infer(model_name, inputs, outputs=outputs)
    
    neighbor_ids = response.as_numpy("NEIGHBOR_IDS")
    distances = response.as_numpy("DISTANCES")
    
    return neighbor_ids, distances


def run_tests(
    triton_url: str = "localhost:8000",
    artifacts_dir: str = "artifacts",
    test_indices: list[int] = None,
    top_k: int = 10
):
    if test_indices is None:
        test_indices = [0, 42, 100, 1000, 9999, 50000, 99999]
    
    print("=" * 60)
    print("TEST: Triton + FAISS integration")
    print("=" * 60)
    
    print("\n1. Loading artifacts...")
    texts, embeddings, metadata = load_artifacts(artifacts_dir)
    print(f"   Loaded texts: {len(texts)}")
    print(f"   Embeddings shape: {embeddings.shape}")
    print(f"   Model: {metadata['model_name']}")
    
    print("\n2. Loading embedder model...")
    model = SentenceTransformer(metadata['model_name'])
    print(f"   Model loaded: {metadata['model_name']}")
    
    print(f"\n3. Connecting to Triton ({triton_url})...")
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        if not client.is_server_live():
            print("   [X] Triton server not available!")
            return False
        print("   [OK] Triton server available")
        
        if not client.is_model_ready("faiss_search"):
            print("   [X] Model faiss_search not ready!")
            return False
        print("   [OK] Model faiss_search ready")
    except Exception as e:
        print(f"   [X] Connection error: {e}")
        return False
    
    print(f"\n4. Running tests for {len(test_indices)} indices...")
    print("-" * 60)
    
    passed = 0
    failed = 0
    
    for idx in test_indices:
        if idx >= len(texts):
            print(f"   [SKIP] Index {idx} exceeds dataset size")
            continue
        
        text = texts[idx]
        embedding = get_embedding(model, text)
        
        try:
            neighbor_ids, distances = query_triton(client, embedding, top_k=top_k)
            
            first_match_idx = neighbor_ids[0]
            
            if first_match_idx == idx:
                print(f"   [PASS] Index {idx:>6}: first neighbor = {first_match_idx}")
                passed += 1
            else:
                print(f"   [FAIL] Index {idx:>6}: expected {idx}, got {first_match_idx}")
                print(f"          All neighbors: {neighbor_ids[:5]}")
                failed += 1
                
        except Exception as e:
            print(f"   [ERROR] Index {idx}: {e}")
            failed += 1
    
    print("-" * 60)
    print(f"\n5. Results:")
    print(f"   Passed: {passed}/{len(test_indices)}")
    print(f"   Failed: {failed}/{len(test_indices)}")
    
    if failed == 0:
        print("\n[SUCCESS] ALL TESTS PASSED!")
        return True
    else:
        print("\n[FAILURE] SOME TESTS FAILED")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Triton + FAISS Test")
    parser.add_argument(
        "--triton-url", 
        type=str, 
        default="localhost:8000",
        help="Triton server URL"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="artifacts",
        help="Path to artifacts"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of nearest neighbors"
    )
    
    args = parser.parse_args()
    
    success = run_tests(
        triton_url=args.triton_url,
        artifacts_dir=args.artifacts_dir,
        top_k=args.top_k
    )
    
    exit(0 if success else 1)
