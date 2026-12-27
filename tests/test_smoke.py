import pytest
from streamlit.testing.v1 import AppTest

import config
from src.generator import LLMError, get_llm
from src.retrievers import RETRIEVERS, load_car, rrf_fuse


def test_indexes_load():
    for car in config.CARS:
        data = load_car(car)
        assert len(data["chunks"]) > 0
        assert data["faiss"].ntotal == len(data["chunks"])


def test_search_returns_five_chunks():
    for name, search in RETRIEVERS.items():
        hits = search("How do I jump start the car?", "civic", 5)
        assert len(hits) == 5, name
        assert [hit["rank"] for hit in hits] == [1, 2, 3, 4, 5], name
        assert set(hits[0]) == {"chunk_id", "page", "text", "score", "rank"}, name


def test_rrf_order():
    fused = rrf_fuse([["a", "b", "c", "d"], ["b", "c", "a"]], rrf_k=60)
    assert [chunk_id for chunk_id, _ in fused] == ["b", "a", "c", "d"]
    assert abs(fused[0][1] - (1 / 62 + 1 / 61)) < 1e-9


def test_retrieval_works_without_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(LLMError):
        get_llm()
    for name, search in RETRIEVERS.items():
        for car in config.CARS:
            hits = search("What is the recommended tyre pressure?", car, 5)
            assert len(hits) == 5, (name, car)


def test_app_shows_manual_pages_without_api_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    app = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=180).run()
    assert not app.exception
    app.chat_input[0].set_value("How do I jump start the car?").run()
    assert not app.exception
    reply = app.session_state["history"]["cultus"][-1]
    assert reply["role"] == "fallback"
    assert reply["reason"] == "no API key"
    assert len(reply["passages"]) == 5
    assert all(passage["page"] > 0 and passage["text"] for passage in reply["passages"])
