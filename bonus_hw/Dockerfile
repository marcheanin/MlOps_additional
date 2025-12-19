FROM nvcr.io/nvidia/tritonserver:24.01-py3

RUN pip install --no-cache-dir faiss-cpu numpy

RUN python3 -c "import faiss; print(f'FAISS version: {faiss.__version__}')"
