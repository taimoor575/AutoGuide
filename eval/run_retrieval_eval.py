import pandas as pd

import config
from src.retrievers import RETRIEVERS

QUESTIONS_FILE = config.BASE_DIR / "eval" / "questions.csv"
OUTPUT_FILE = config.RESULTS_DIR / "retrieval_results.csv"
METRICS = ["hit_at_1", "hit_at_3", "hit_at_5", "mrr"]


def load_questions():
    questions = pd.read_csv(QUESTIONS_FILE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    not_verified = (questions["verified"].str.lower() != "yes").sum()
    if not_verified:
        print(f"WARNING: {not_verified} of {len(questions)} questions are not marked verified=yes. "
              "Treat these results as provisional.\n")
    return questions


def parse_gold_pages(text):
    return {int(page) for page in text.replace(",", ";").split(";") if page.strip()}


def first_hit_rank(retrieved_pages, gold_pages):
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in gold_pages:
            return rank
    return 0


def main():
    questions = load_questions()
    answerable = questions[questions["answerable"].str.lower() == "yes"]

    rows = []
    for _, q in answerable.iterrows():
        gold_pages = parse_gold_pages(q["gold_pages"])
        for name, search in RETRIEVERS.items():
            hits = search(q["question"], q["car"], config.TOP_K)
            retrieved_pages = [hit["page"] for hit in hits]
            rank = first_hit_rank(retrieved_pages, gold_pages)
            rows.append({
                "id": q["id"],
                "car": q["car"],
                "question": q["question"],
                "retriever": name,
                "gold_pages": q["gold_pages"],
                "retrieved_pages": ";".join(str(page) for page in retrieved_pages),
                "first_hit_rank": rank,
                "hit_at_1": int(0 < rank <= 1),
                "hit_at_3": int(0 < rank <= 3),
                "hit_at_5": int(0 < rank <= 5),
                "mrr": 1 / rank if rank else 0.0,
            })

    results = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Saved {len(results)} rows to {OUTPUT_FILE}")

    order = list(RETRIEVERS)
    print(f"\n=== Overall ({len(answerable)} answerable questions) ===")
    print(results.groupby("retriever")[METRICS].mean().loc[order].round(3))
    print("\n=== Per car ===")
    print(results.groupby(["car", "retriever"])[METRICS].mean().round(3))


if __name__ == "__main__":
    main()
