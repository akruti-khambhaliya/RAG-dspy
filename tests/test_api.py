from fastapi.testclient import TestClient

from rag_dspy.app.api import app
from rag_dspy.app.evaluation.dspy_evaluation import build_default_examples, evaluate_answer_generator
from rag_dspy.app.dspy_modules.answer_generator import AnswerGenerator


client = TestClient(app)


def test_health_endpoint_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json().get("status") == "ok"


def test_query_endpoint_requires_question():
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 400


def test_query_endpoint_returns_module_analysis():
    response = client.post("/query", json={"question": "What is the refund policy?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"]
    assert payload["analysis"]["query_rewriter"]["output"]["search_query"]
    assert payload["analysis"]["answer_generator"]["output"]["answer"]
    assert "supported" in payload["analysis"]["answer_verifier"]["output"]


def test_ingest_endpoint_accepts_uploaded_file(monkeypatch):
    def fake_build_index(chunks):
        return None

    monkeypatch.setattr("rag_dspy.app.api.pipeline.build_index", fake_build_index)

    response = client.post(
        "/ingest",
        files={"file": ("sample.txt", b"Sample document text for ingestion.", "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["chunk_count"] >= 1


def test_documents_endpoint_returns_stored_documents(monkeypatch):
    monkeypatch.setattr(
        "rag_dspy.app.api.pipeline.get_documents",
        lambda: [{"source": "sample.txt", "chunk_id": "chunk_0", "text": "Sample document text"}],
    )

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["documents"][0]["source"] == "sample.txt"


def test_delete_all_documents_endpoint_clears_pipeline_state(monkeypatch):
    called = {}

    def fake_delete_all_documents():
        called["called"] = True

    monkeypatch.setattr("rag_dspy.app.api.pipeline.delete_all_documents", fake_delete_all_documents)

    response = client.delete("/documents/delete-all")

    assert response.status_code == 200
    assert response.json()["deleted"] is True
    assert called["called"] is True


def test_evaluation_helper_returns_metrics():
    examples = build_default_examples()
    result = evaluate_answer_generator(examples, AnswerGenerator())

    assert result["score"] >= 0.0
    assert result["num_examples"] == len(examples)


def test_evaluation_endpoint_returns_summary(monkeypatch):
    monkeypatch.setattr(
        "rag_dspy.app.api.pipeline.run_dspy_evaluation",
        lambda examples=None, optimize=False: {"score": 1.0, "num_examples": 1, "optimized": False},
    )

    response = client.post("/evaluation/optimize", json={"optimize": False})

    assert response.status_code == 200
    assert response.json()["score"] == 1.0


def test_evaluation_endpoint_uses_examples_file_even_when_cwd_changes(monkeypatch, tmp_path):
    captured = {}

    def fake_run_dspy_evaluation(examples=None, optimize=False):
        captured["examples"] = examples
        captured["optimize"] = optimize
        return {"score": 0.5, "num_examples": len(examples or []), "optimized": False}

    monkeypatch.setattr("rag_dspy.app.api.pipeline.run_dspy_evaluation", fake_run_dspy_evaluation)
    monkeypatch.chdir(tmp_path)

    response = client.post("/evaluation/optimize", json={"optimize": True})

    assert response.status_code == 200
    assert captured["optimize"] is True
    assert captured["examples"] is not None
    assert len(captured["examples"]) > 0
    assert captured["examples"][0]["question"]


def test_evaluation_endpoint_uses_file_examples_for_single_example_payload(monkeypatch):
    captured = {}

    def fake_run_dspy_evaluation(examples=None, optimize=False):
        captured["examples"] = examples
        captured["optimize"] = optimize
        return {"score": 0.5, "num_examples": len(examples or []), "optimized": False}

    monkeypatch.setattr("rag_dspy.app.api.pipeline.run_dspy_evaluation", fake_run_dspy_evaluation)

    response = client.post(
        "/evaluation/optimize",
        json={
            "optimize": True,
            "examples": [
                {
                    "context": "context",
                    "question": "question",
                    "answer": "answer",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert captured["optimize"] is True
    assert captured["examples"] is not None
    assert len(captured["examples"]) == 50
    assert captured["examples"][0]["question"].startswith("Summarize")


def test_evaluation_endpoint_accepts_50_examples(monkeypatch):
    # Build 50 example dicts from stored document chunks
    import json

    with open("data/document_store.json", "r", encoding="utf-8") as handle:
        chunks = json.load(handle)

    examples = []
    for i in range(50):
        chunk = chunks[i % len(chunks)]
        examples.append(
            {
                "context": chunk.get("text", ""),
                "question": f"What does chunk {i} say?",
                "answer": (chunk.get("text", "")[:140]).strip(),
            }
        )

    # Call the real evaluation endpoint (can perform real evaluation/optimization)
    response = client.post("/evaluation/optimize", json={"optimize": True, "examples": examples})

    assert response.status_code == 200
    payload = response.json()
    assert payload["num_examples"] == 50
    assert "score" in payload and isinstance(payload["score"], float)
    assert payload["optimized"] is True
    # When optimized, endpoint should include a module_path where the optimized module was saved
    assert "module_path" in payload and payload["module_path"]
