import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from src.ingest import load_chunks, tokenize

_cars = {}
_embedder = None


def load_car(car):
    if car not in _cars:
        with open(config.bm25_path(car), "rb") as f:
            bm25 = pickle.load(f)
        _cars[car] = {
            "chunks": load_chunks(car),
            "bm25": bm25,
            "faiss": faiss.read_index(str(config.faiss_path(car))),
        }
    return _cars[car]


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    return _embedder


def make_results(chunks, positions, scores):
    results = []
    for rank, (position, score) in enumerate(zip(positions, scores), start=1):
        chunk = chunks[position]
        results.append({
            "chunk_id": chunk["id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": float(score),
            "rank": rank,
        })
    return results


def bm25_search(query, car, k=config.TOP_K):
    data = load_car(car)
    scores = data["bm25"].get_scores(tokenize(query))
    positions = np.argsort(scores)[::-1][:k]
    return make_results(data["chunks"], positions, scores[positions])


def dense_search(query, car, k=config.TOP_K):
    data = load_car(car)
    vector = get_embedder().encode([query], normalize_embeddings=True, convert_to_numpy=True)
    scores, positions = data["faiss"].search(vector.astype("float32"), k)
    return make_results(data["chunks"], positions[0], scores[0])


def rrf_fuse(rankings, rrf_k=config.RRF_K):
    fused = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


def hybrid_search(query, car, k=config.TOP_K):
    bm25_hits = bm25_search(query, car, config.RRF_CANDIDATES)
    dense_hits = dense_search(query, car, config.RRF_CANDIDATES)
    by_id = {hit["chunk_id"]: hit for hit in bm25_hits + dense_hits}

    fused = rrf_fuse([
        [hit["chunk_id"] for hit in bm25_hits],
        [hit["chunk_id"] for hit in dense_hits],
    ])

    results = []
    for rank, (chunk_id, score) in enumerate(fused[:k], start=1):
        hit = by_id[chunk_id]
        results.append({"chunk_id": chunk_id, "page": hit["page"], "text": hit["text"],
                        "score": score, "rank": rank})
    return results


RETRIEVERS = {"bm25": bm25_search, "dense": dense_search, "hybrid": hybrid_search}


DEMO_QUESTIONS = {
    "cultus": [
        "How do I jump start the vehicle?",
        "The engine is getting too hot, what should I do?",
        "What does the low fuel warning light mean?",
    ],
    "civic": [
        "How do I change a flat tire?",
        "My battery died, how do I start the car?",
        "What does the low tire pressure indicator mean?",
    ],
    "corolla": [
        "What is the engine oil capacity?",
        "How do I connect my phone to the car?",
        "Where is the fuse box?",
    ],
}

if __name__ == "__main__":
    for car, questions in DEMO_QUESTIONS.items():
        print(f"\n===== {config.CARS[car]} =====")
        for question in questions:
            print(f"Q: {question}")
            for name, search in RETRIEVERS.items():
                hits = search(question, car, 3)
                pages = ", ".join(f"p.{hit['page']}" for hit in hits)
                print(f"   {name:<6} top 3 pages: {pages:<22} | best hit: {hits[0]['text'][:70]}...")
