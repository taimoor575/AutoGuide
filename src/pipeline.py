import config
from src.generator import LLMError, answer_with_rag, answer_without_rag, cited_pages
from src.retrievers import RETRIEVERS


def answer(question, car, retriever="hybrid", use_rag=True):
    passages = RETRIEVERS[retriever](question, car, config.TOP_K)
    if use_rag:
        text = answer_with_rag(question, car, passages)
    else:
        text = answer_without_rag(question, car)
    return {"answer": text, "pages": cited_pages(text) if use_rag else [], "passages": passages}


DEMO_QUESTIONS = {
    "cultus": [
        "How do I jump start the vehicle?",
        "The engine is getting too hot, what should I do?",
        "What is the price of a new headlight bulb?",
    ],
    "civic": [
        "My battery died, how do I start the car?",
        "What does the low tire pressure indicator mean?",
        "What is the recommended engine oil?",
    ],
    "corolla": [
        "What is the engine oil capacity?",
        "Where is the fuse box?",
        "How do I connect my phone to the car?",
    ],
}

if __name__ == "__main__":
    try:
        for car, questions in DEMO_QUESTIONS.items():
            print(f"\n===== {config.CARS[car]} =====")
            for question in questions:
                with_rag = answer(question, car, "hybrid", use_rag=True)
                without_rag = answer(question, car, "hybrid", use_rag=False)
                retrieved = ", ".join(str(p["page"]) for p in with_rag["passages"])
                print(f"\nQ: {question}")
                print(f"   retrieved pages: {retrieved}")
                print(f"   RAG    : {with_rag['answer']}")
                print(f"   NO RAG : {without_rag['answer']}")
    except LLMError as error:
        print(f"\nLLM problem: {error}")
