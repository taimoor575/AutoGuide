import json
import pickle
import re
from collections import Counter

import faiss
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config


def extract_pages(pdf_path, last_page=None):
    pages = []
    doc = pymupdf.open(pdf_path)
    for index, page in enumerate(doc):
        page_number = index + 1
        if last_page and page_number > last_page:
            break
        lines = [line.strip() for line in page.get_text().splitlines()]
        lines = [line for line in lines if line]
        pages.append((page_number, lines))
    return pages


def is_page_number(line):
    return re.fullmatch(r"\d{1,3}(-\d{1,3})?", line) is not None


def is_contents_page(lines):
    dotted = sum(1 for line in lines if "...." in line)
    return dotted >= 8


def mask_digits(line):
    return re.sub(r"\d", "#", line)


def find_repeated_lines(pages):
    counts = Counter()
    for _, lines in pages:
        edge_lines = set(lines[:4] + lines[-2:])
        for line in edge_lines:
            counts[mask_digits(line)] += 1
    return {line for line, n in counts.items() if n >= 3}


def tidy_heading(line):
    if line.startswith("uu"):
        line = re.sub(r"u(?=[A-Z]|$)", " > ", line[2:])
    return line.strip(" >")


def clean_page(lines, repeated):
    section = ""
    kept = []
    for position, line in enumerate(lines):
        at_edge = position < 4 or position >= len(lines) - 2
        if is_page_number(line):
            continue
        is_repeated = at_edge and mask_digits(line) in repeated
        is_arrow_header = position < 4 and line.startswith("uu")
        if is_repeated or is_arrow_header:
            if not section and position < 4 and line != "Continued" and re.search(r"[A-Za-z]{3}", line):
                section = tidy_heading(line)
            continue
        kept.append(line)

    text = "\n".join(kept)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = " ".join(text.split())
    return section, text


def make_chunks(car, pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=[". ", " ", ""],
        keep_separator="end",
    )
    repeated = find_repeated_lines(pages)
    chunks = []
    for page_number, lines in pages:
        if is_contents_page(lines):
            continue
        section, text = clean_page(lines, repeated)
        if len(text) < 50:
            continue
        for piece in splitter.split_text(text):
            chunks.append({
                "id": f"{car}_{len(chunks):05d}",
                "car": car,
                "page": page_number,
                "section": section,
                "text": piece.strip(),
            })
    return chunks


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_indexes(car, chunks, embedder):
    texts = [chunk["text"] for chunk in chunks]

    bm25 = BM25Okapi([tokenize(text) for text in texts])
    with open(config.bm25_path(car), "wb") as f:
        pickle.dump(bm25, f)

    vectors = embedder.encode(texts, batch_size=64, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors.astype("float32"))
    faiss.write_index(index, str(config.faiss_path(car)))


def load_chunks(car=None):
    with open(config.CHUNKS_FILE, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    if car:
        chunks = [chunk for chunk in chunks if chunk["car"] == car]
    return chunks


def main():
    config.CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")

    all_chunks = []
    for car in config.CARS:
        pdf_path = config.MANUALS_DIR / f"{car}.pdf"
        if not pdf_path.exists():
            print(f"[{car}] MISSING: put the manual at {pdf_path}")
            continue
        pages = extract_pages(pdf_path, config.LAST_PAGE.get(car))
        chunks = make_chunks(car, pages)
        build_indexes(car, chunks, embedder)
        all_chunks.extend(chunks)

        average = sum(len(chunk["text"]) for chunk in chunks) / len(chunks)
        pages_used = len({chunk["page"] for chunk in chunks})
        print(f"[{car}] pages read: {len(pages)} | pages kept: {pages_used} | "
              f"chunks: {len(chunks)} | average chunk length: {average:.0f} characters")

    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_chunks)} chunks to {config.CHUNKS_FILE}")

    for chunk in (all_chunks[len(all_chunks) // 4], all_chunks[3 * len(all_chunks) // 4]):
        print(f"\n--- sample chunk {chunk['id']} | page {chunk['page']} | section: {chunk['section']}")
        print(chunk["text"])


if __name__ == "__main__":
    main()
