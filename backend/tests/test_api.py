from fastapi.testclient import TestClient

from tests.conftest import MARKDOWN_DOC


def test_health_and_config(client: TestClient):
    assert client.get("/api/health").json()["status"] == "ok"
    cfg = client.get("/api/config").json()
    assert cfg["effective_llm"] == "extractive"
    assert cfg["embedder"].startswith("hashing")
    assert cfg["rrf_k"] == 60


def test_upload_list_get_and_chunks(populated: TestClient):
    docs = populated.get("/api/documents").json()
    assert {d["filename"] for d in docs} == {"solar.md", "bees.txt", "volcano.pdf"}
    pdf = next(d for d in docs if d["filename"] == "volcano.pdf")
    assert pdf["num_pages"] == 3 and pdf["mime_type"] == "application/pdf" and pdf["num_chunks"] > 0
    assert populated.get(f"/api/documents/{pdf['id']}").json()["title"] == "Volcano Field Guide"
    chunks = populated.get(f"/api/documents/{pdf['id']}/chunks").json()
    assert {c["page_start"] for c in chunks} == {1, 2, 3}
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_upload_returns_timings(client: TestClient):
    r = client.post("/api/documents", files={"file": ("solar.md", MARKDOWN_DOC)})
    assert r.status_code == 201
    assert {"parse_ms", "chunk_ms", "embed_ms", "store_ms"} <= set(r.json()["timings_ms"])


def test_upload_errors(client: TestClient):
    assert client.post("/api/documents", files={"file": ("a.docx", b"data")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("empty.txt", b"")}).status_code == 422
    assert client.post("/api/documents", files={"file": ("blank.txt", b"   \n\n ")}).status_code == 422
    assert client.post("/api/documents", files={"file": ("bad.pdf", b"not a pdf")}).status_code == 422
    first = client.post("/api/documents", files={"file": ("solar.md", MARKDOWN_DOC)})
    dup = client.post("/api/documents", files={"file": ("copy.md", MARKDOWN_DOC)})
    assert dup.status_code == 409
    assert dup.json()["detail"]["document_id"] == first.json()["id"]


def test_upload_too_large(settings, tmp_path):
    from app.main import create_app

    small = settings.model_copy(update={"max_upload_mb": 1, "database_path": tmp_path / "s.db"})
    c = TestClient(create_app(small))
    r = c.post("/api/documents", files={"file": ("big.txt", b"a " * (600 * 1024))})
    assert r.status_code == 413


def test_search_endpoint_modes(populated: TestClient):
    for mode in ("hybrid", "sparse", "dense"):
        r = populated.post("/api/search", json={"query": "Plinian eruption ash column", "top_k": 3, "mode": mode})
        assert r.status_code == 200
        top = r.json()["results"][0]
        assert top["filename"] == "volcano.pdf" and top["page_start"] == 2
    assert populated.post("/api/search", json={"query": "", "top_k": 3}).status_code == 422
    assert populated.post("/api/search", json={"query": "x", "mode": "bogus"}).status_code == 422


def test_query_returns_grounded_cited_answer(populated: TestClient):
    r = populated.post("/api/query", json={"question": "How many eggs can the queen lay per day?", "top_k": 4})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["abstained"]
    assert "2,000 eggs" in body["answer"] and "[1]" in body["answer"]
    cite = body["citations"][0]
    assert cite["number"] == 1 and cite["filename"] == "bees.txt" and cite["page_start"] == 1
    assert body["grounding"]["score"] == 1.0 and body["grounding"]["citation_coverage"] == 1.0
    assert body["llm"]["provider"] == "extractive"
    assert len(body["retrieved"]) <= 4
    assert body["latency"]["total_ms"] >= body["latency"]["retrieval_ms"]

    # citation offsets + highlight map to the exact document text
    ctx = populated.get(f"/api/chunks/{cite['chunk_id']}?context=50").json()
    assert ctx["chunk"]["text"] == cite["text"]
    doc_text = ctx["before"] + ctx["chunk"]["text"] + ctx["after"]
    hl = cite["highlights"][0]
    offset = ctx["context_start"]
    assert "2,000 eggs" in doc_text[hl["start"] - offset : hl["end"] - offset]


def test_query_cites_pdf_page(populated: TestClient):
    body = populated.post("/api/query", json={"question": "What do seismometers detect before an eruption?"}).json()
    assert body["citations"] and body["citations"][0]["filename"] == "volcano.pdf"
    assert body["citations"][0]["page_start"] == 3


def test_query_abstains_on_unanswerable(populated: TestClient):
    body = populated.post("/api/query", json={"question": "Who painted the Mona Lisa?"}).json()
    assert body["abstained"] and body["citations"] == [] and body["grounding"]["score"] is None


def test_query_with_document_filter(populated: TestClient):
    docs = {d["filename"]: d["id"] for d in populated.get("/api/documents").json()}
    body = populated.post(
        "/api/query", json={"question": "eggs per day", "document_ids": [docs["solar.md"]]}
    ).json()
    assert all(r["document_id"] == docs["solar.md"] for r in body["retrieved"])


def test_openai_mode_without_key_reports_fallback(populated: TestClient):
    body = populated.post("/api/query", json={"question": "When is honey harvested?", "llm_mode": "openai"}).json()
    assert body["llm"]["provider"] == "extractive"
    assert "OPENAI_API_KEY" in body["llm"]["fallback_reason"]


def test_delete_document_removes_chunks_and_index(populated: TestClient):
    docs = {d["filename"]: d["id"] for d in populated.get("/api/documents").json()}
    assert populated.delete(f"/api/documents/{docs['bees.txt']}").status_code == 204
    assert populated.get(f"/api/documents/{docs['bees.txt']}").status_code == 404
    assert populated.delete(f"/api/documents/{docs['bees.txt']}").status_code == 404
    for mode in ("sparse", "dense", "hybrid"):
        hits = populated.post("/api/search", json={"query": "queen bee eggs honey", "mode": mode}).json()["results"]
        assert all(h["filename"] != "bees.txt" for h in hits)


def test_unknown_chunk_404(client: TestClient):
    assert client.get("/api/chunks/9999").status_code == 404
    assert client.get("/api/documents/9999/chunks").status_code == 404


def test_query_logs_feedback_and_metrics(populated: TestClient):
    q = populated.post("/api/query", json={"question": "How often should panels be cleaned?", "top_k": 5}).json()
    populated.post("/api/query", json={"question": "Who painted the Mona Lisa?"})

    logs = populated.get("/api/queries").json()
    assert len(logs) == 2 and logs[0]["question"] == "Who painted the Mona Lisa?"

    relevant = [q["retrieved"][0]["chunk_id"]]
    fb = populated.post(f"/api/queries/{q['query_id']}/feedback", json={"relevant_chunk_ids": relevant})
    assert fb.status_code == 200 and fb.json()["precision_at_k"] == 1 / 5
    assert populated.post(f"/api/queries/{q['query_id']}/feedback", json={"relevant_chunk_ids": [999999]}).status_code == 422
    assert populated.post("/api/queries/424242/feedback", json={"relevant_chunk_ids": []}).status_code == 404

    m = populated.get("/api/metrics/summary?k=5").json()
    assert m["documents"] == 3 and m["total_queries"] == 2 and m["judged_queries"] == 1
    assert m["online_precision_at_k"] == 0.2 and m["online_hit_rate"] == 1.0
    assert m["abstention_rate"] == 0.5
    assert m["total_latency_ms"]["p50"] is not None and len(m["latency_series"]) == 2


def test_eval_run_endpoint(client: TestClient):
    r = client.post("/api/eval/run", json={"k": 5})
    assert r.status_code == 200, r.text
    res = r.json()["results"]
    assert set(res["modes"]) == {"sparse", "dense", "hybrid"}
    assert res["num_questions"] >= 30
    assert res["modes"]["hybrid"]["hit_rate"] >= 0.85
    runs = client.get("/api/eval/runs").json()
    assert len(runs) == 1
    assert client.get("/api/metrics/summary").json()["latest_eval"]["k"] == 5
    assert client.get("/api/documents").json() == []  # benchmark used an isolated index
