import numpy as np
import tritonclient.http as httpclient


def check_server_health(triton_url: str = "localhost:8000") -> bool:
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        
        if not client.is_server_live():
            print("[X] Server not available (not live)")
            return False
        print("[OK] Server available (live)")
        
        if not client.is_server_ready():
            print("[X] Server not ready")
            return False
        print("[OK] Server ready")
        
        return True
    except Exception as e:
        print(f"[X] Connection error: {e}")
        return False


def check_model_status(triton_url: str = "localhost:8000", model_name: str = "faiss_search") -> bool:
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        
        if not client.is_model_ready(model_name):
            print(f"[X] Model {model_name} not loaded")
            return False
        print(f"[OK] Model {model_name} loaded and ready")
        
        metadata = client.get_model_metadata(model_name)
        print(f"  - Version: {metadata.get('versions', ['unknown'])}")
        
        config = client.get_model_config(model_name)
        print(f"  - Backend: {config.get('backend', 'unknown')}")
        print(f"  - Max batch size: {config.get('max_batch_size', 0)}")
        
        return True
    except Exception as e:
        print(f"[X] Error getting model status: {e}")
        return False


def test_inference(triton_url: str = "localhost:8000", embedding_dim: int = 384) -> bool:
    try:
        client = httpclient.InferenceServerClient(url=triton_url)
        
        test_embedding = np.random.randn(embedding_dim).astype(np.float32)
        test_embedding = test_embedding / np.linalg.norm(test_embedding)
        
        inputs = [
            httpclient.InferInput("QUERY_EMBEDDING", [embedding_dim], "FP32"),
            httpclient.InferInput("TOP_K", [1], "INT32")
        ]
        inputs[0].set_data_from_numpy(test_embedding)
        inputs[1].set_data_from_numpy(np.array([5], dtype=np.int32))
        
        outputs = [
            httpclient.InferRequestedOutput("NEIGHBOR_IDS"),
            httpclient.InferRequestedOutput("DISTANCES")
        ]
        
        print("  Sending test request...")
        response = client.infer("faiss_search", inputs, outputs=outputs)
        
        neighbor_ids = response.as_numpy("NEIGHBOR_IDS")
        distances = response.as_numpy("DISTANCES")
        
        print(f"[OK] Inference successful!")
        print(f"  - Found indices: {neighbor_ids[:5]}")
        print(f"  - Distances: {distances[:5]}")
        
        return True
    except Exception as e:
        print(f"[X] Inference error: {e}")
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Sanity check for Triton server")
    parser.add_argument(
        "--triton-url",
        type=str,
        default="localhost:8000",
        help="Triton server URL"
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=384,
        help="Embedding dimension (384 for MiniLM-L6-v2)"
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("SANITY CHECK: Triton Server + FAISS Model")
    print("=" * 50)
    
    print(f"\nTriton URL: {args.triton_url}")
    print("-" * 50)
    
    print("\n1. Checking server health:")
    if not check_server_health(args.triton_url):
        print("\n[FAIL] SANITY CHECK FAILED: Server unavailable")
        return 1
    
    print("\n2. Checking model status:")
    if not check_model_status(args.triton_url, "faiss_search"):
        print("\n[FAIL] SANITY CHECK FAILED: Model not ready")
        return 1
    
    print("\n3. Test inference:")
    if not test_inference(args.triton_url, args.embedding_dim):
        print("\n[FAIL] SANITY CHECK FAILED: Inference not working")
        return 1
    
    print("\n" + "=" * 50)
    print("[SUCCESS] SANITY CHECK PASSED!")
    print("=" * 50)
    return 0


if __name__ == "__main__":
    exit(main())

