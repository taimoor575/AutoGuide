import os
import re
import time

import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

import config

load_dotenv(config.BASE_DIR / ".env")

REFUSAL = "Not found in the manual."

RAG_PROMPT = """You are a car owner's manual assistant for the {car}.
Answer the question using ONLY the manual excerpts below.
Answer in 2-4 sentences, then list the page numbers you used as: Pages: x, y
If the answer is not in the excerpts, reply exactly: Not found in the manual.

Excerpts:
{excerpts}

Question: {question}"""

NO_RAG_PROMPT = """You are a car owner's manual assistant for the {car}.
Answer the question from your own knowledge about the {car}.
Answer in 2-4 sentences.
If you do not know the answer, reply exactly: Not found in the manual.

Question: {question}"""


class LLMError(Exception):
    pass


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "ollama":
        api_key = "ollama"
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    else:
        api_key = os.getenv("GROQ_API_KEY", "")
        base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        if not api_key:
            raise LLMError("GROQ_API_KEY is missing. Copy .env.example to .env "
                           "and paste your Groq API key into it.")
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        max_retries=0,
        timeout=20,
    )


def strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def call_llm(prompt):
    llm = get_llm()
    for attempt in range(1, 4):
        try:
            reply = llm.invoke(prompt)
            return strip_thinking(reply.content)
        except openai.AuthenticationError:
            raise LLMError("The API key was rejected. Check GROQ_API_KEY in your .env file.")
        except openai.NotFoundError:
            raise LLMError("The model was not found. Check LLM_MODEL in your .env file.")
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                openai.InternalServerError) as error:
            if attempt == 3:
                raise LLMError(f"The LLM did not answer after 3 tries ({type(error).__name__}). "
                               "Wait a minute and try again.")
            time.sleep(2 * attempt)


def answer_with_rag(question, car, hits):
    excerpts = "\n".join(f"[Page {hit['page']}] {hit['text']}" for hit in hits)
    prompt = RAG_PROMPT.format(car=config.CARS[car], excerpts=excerpts, question=question)
    return call_llm(prompt)


def answer_without_rag(question, car):
    prompt = NO_RAG_PROMPT.format(car=config.CARS[car], question=question)
    return call_llm(prompt)


def cited_pages(answer):
    match = re.search(r"Pages?:\s*([\d,\s]+)", answer)
    if not match:
        return []
    return [int(number) for number in re.findall(r"\d+", match.group(1))]


def is_refusal(answer):
    return REFUSAL.lower().rstrip(".") in answer.lower()
