import json
import numpy as np
import faiss

import triton_python_backend_utils as pb_utils


class TritonPythonModel:

    def initialize(self, args):
        self.model_config = json.loads(args['model_config'])
        params = self.model_config.get('parameters', {})
        
        faiss_index_path = params.get('faiss_index_path', {}).get(
            'string_value', 
            '/models/faiss_search/1/faiss_index.bin'
        )
        
        self.default_top_k = int(params.get('default_top_k', {}).get('string_value', '10'))
        
        print(f"[FAISS] Loading index from: {faiss_index_path}")
        try:
            self.index = faiss.read_index(faiss_index_path)
            print(f"[FAISS] Index loaded. Total vectors: {self.index.ntotal}")
            print(f"[FAISS] Vector dimension: {self.index.d}")
        except Exception as e:
            print(f"[FAISS] Error loading index: {e}")
            raise
        
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = 10
            print(f"[FAISS] Set nprobe=10 for IVF index")
        
        print("[FAISS] Model initialized successfully")

    def execute(self, requests):
        responses = []
        
        for request in requests:
            try:
                query_embedding = pb_utils.get_input_tensor_by_name(
                    request, "QUERY_EMBEDDING"
                ).as_numpy()
                
                top_k_tensor = pb_utils.get_input_tensor_by_name(request, "TOP_K")
                if top_k_tensor is not None:
                    top_k = int(top_k_tensor.as_numpy()[0])
                else:
                    top_k = self.default_top_k
                
                query_embedding = query_embedding.astype(np.float32)
                if len(query_embedding.shape) == 1:
                    query_embedding = query_embedding.reshape(1, -1)
                
                faiss.normalize_L2(query_embedding)
                
                distances, indices = self.index.search(query_embedding, top_k)
                
                neighbor_ids_tensor = pb_utils.Tensor(
                    "NEIGHBOR_IDS",
                    indices.astype(np.int64).flatten()
                )
                
                distances_tensor = pb_utils.Tensor(
                    "DISTANCES",
                    distances.astype(np.float32).flatten()
                )
                
                response = pb_utils.InferenceResponse(
                    output_tensors=[neighbor_ids_tensor, distances_tensor]
                )
                responses.append(response)
                
            except Exception as e:
                error_msg = f"Error processing request: {str(e)}"
                print(f"[FAISS] {error_msg}")
                responses.append(
                    pb_utils.InferenceResponse(
                        error=pb_utils.TritonError(error_msg)
                    )
                )
        
        return responses

    def finalize(self):
        print("[FAISS] Model finalized")
