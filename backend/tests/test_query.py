"""API tests. They use the real vector store and replace only the Ollama client."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


class FakeOllama:
    def __init__(self, reply="K-means assigns points to the nearest centroid [1].", fail=False):
        self.reply, self.fail, self.calls = reply, fail, []

    def show(self, model):
        if self.fail:
            raise ConnectionError("offline")
        return {}

    def chat(self, **kwargs):
        if self.fail:
            raise ConnectionError("offline")
        self.calls.append(kwargs)
        return {"message": {"content": self.reply}}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def use_llm(**kwargs) -> FakeOllama:
    fake = FakeOllama(**kwargs)
    app.state.generator.client = fake
    return fake


def ask(client, question="How does the k-means clustering algorithm work?"):
    return client.post("/query", json={"question": question})


def test_health(client):
    use_llm()
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0


def test_query_happy_path_returns_cited_answer(client):
    fake = use_llm()
    response = ask(client)
    assert response.status_code == 200
    body = response.json()
    assert "[1]" in body["answer"]
    assert len(body["sources"]) == 1 and body["sources"][0].startswith("[1] ")
    prompt = fake.calls[0]["messages"][1]["content"]
    assert "k-means" in prompt.lower()  # retrieved context reached the LLM


@pytest.mark.parametrize(
    "payload", [{}, {"question": ""}, {"question": "   "}, {"question": 42}, {"question": "x" * 1001}]
)
def test_invalid_input_returns_422(client, payload):
    assert client.post("/query", json=payload).status_code == 422


def test_off_topic_question_is_refused_without_calling_llm(client):
    fake = use_llm()
    body = ask(client, "How do I bake a sourdough bread?").json()
    assert body["sources"] == [] and body["answer"].startswith("I don't know")
    assert fake.calls == []


def test_invalid_citation_is_removed_and_answer_flagged(client):
    use_llm(reply="Clusters are updated repeatedly [9].")
    body = ask(client).json()
    assert "[9]" not in body["answer"]
    assert "did not cite" in body["answer"]
    assert len(body["sources"]) > 1


def test_model_refusal_has_no_sources(client):
    use_llm(reply="I don't know based on the provided documents.")
    assert ask(client).json()["sources"] == []


def test_llm_down_returns_503(client):
    use_llm(fail=True)
    assert ask(client).status_code == 503
    assert client.get("/health").json()["status"] == "degraded"


def test_cors_allows_frontend_origin(client):
    response = client.options(
        "/query",
        headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST"},
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:8501"
