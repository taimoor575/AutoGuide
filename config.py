from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MANUALS_DIR = BASE_DIR / "data" / "manuals"
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = BASE_DIR / "indexes"
RESULTS_DIR = BASE_DIR / "results"

CARS = {
    "cultus": "Suzuki Cultus",
    "civic": "Honda Civic",
    "corolla": "Toyota Corolla",
}

LAST_PAGE = {"cultus": 283}

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5
RRF_K = 60
RRF_CANDIDATES = 20


def faiss_path(car):
    return INDEX_DIR / f"{car}.faiss"


def bm25_path(car):
    return INDEX_DIR / f"{car}_bm25.pkl"
