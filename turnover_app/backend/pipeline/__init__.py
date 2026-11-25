import os

# Same setting as the notebook. It stops random changes in the UMAP transform.
# It must be set before numba or umap is imported.
os.environ["NUMBA_NUM_THREADS"] = "1"
