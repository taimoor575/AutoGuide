import sys

import pandas as pd

import config
from eval.run_retrieval_eval import load_questions
from src.generator import LLMError, is_refusal
from src.pipeline import answer

OUTPUT_FILE = config.RESULTS_DIR / "answers.csv"


def yes_no(value):
    return "yes" if value else "no"


def main():
    if OUTPUT_FILE.exists() and "--overwrite" not in sys.argv:
        print(f"{OUTPUT_FILE} already exists (it may contain your manual scores).\n"
              "Rename it, or run again with:  python -m eval.run_answer_eval --overwrite")
        return

    questions = load_questions()
    rows = []
    try:
        for number, (_, q) in enumerate(questions.iterrows(), start=1):
            print(f"[{number}/{len(questions)}] {q['id']}: {q['question']}")
            no_rag = answer(q["question"], q["car"], use_rag=False)
            rag = answer(q["question"], q["car"], retriever="hybrid", use_rag=True)
            rows.append({
                "id": q["id"],
                "question": q["question"],
                "car": q["car"],
                "answerable": q["answerable"],
                "reference_answer": q["reference_answer"],
                "no_rag_answer": no_rag["answer"],
                "rag_answer": rag["answer"],
                "rag_pages": ";".join(str(page) for page in rag["pages"]),
                "retrieved_pages": ";".join(str(p["page"]) for p in rag["passages"]),
                "no_rag_score": "",
                "rag_score": "",
                "rag_faithful": "",
                "no_rag_refused": yes_no(is_refusal(no_rag["answer"])),
                "rag_refused": yes_no(is_refusal(rag["answer"])),
            })
    except LLMError as error:
        print(f"\nStopped early because of an LLM problem: {error}")
        if not rows:
            return

    answers = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    answers.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(answers)} rows to {OUTPUT_FILE}")

    print("\n=== Refusals ('Not found in the manual.') ===")
    for label, wanted in [("unanswerable", "no"), ("answerable", "yes")]:
        group = answers[answers["answerable"].str.lower() == wanted]
        for system in ["no_rag", "rag"]:
            refused = (group[f"{system}_refused"] == "yes").sum()
            print(f"{label:<13} {system:<7} refused {refused} of {len(group)}")


if __name__ == "__main__":
    main()
