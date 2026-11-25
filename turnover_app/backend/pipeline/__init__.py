import os

# Package setup. Runs first when anything from pipeline is imported.
# One numba thread keeps the UMAP transform stable.
# It must be set before numba or umap is imported.
os.environ["NUMBA_NUM_THREADS"] = "1"
