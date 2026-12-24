import json

import pytest
from fastapi.testclient import TestClient

from qtagger.api import create_app
from qtagger.cli import build_parser, main
from qtagger.llm_adapter import OfflineBackend, build_prompt, get_backend, parse_llm_response


# ----------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client(tagger):
    return TestClient(create_app(tagger))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_standards_endpoint(client):
    r = client.get("/standards")
    assert r.status_code == 200 and len(r.json()) == 40


def test_tag_endpoint(client):
    r = client.post("/tag", json={"text": "Find the area of a triangle with base 10 cm and height 4 cm.", "k": 2})
    body = r.json()
    assert r.status_code == 200
    assert body["objective"] == "M6.G.1"
    assert len(body["objective_top_k"]) == 2


def test_tag_endpoint_validates_short_text(client):
    assert client.post("/tag", json={"text": "x"}).status_code == 422


def test_tag_endpoint_rejects_whitespace(client):
    assert client.post("/tag", json={"text": "     "}).status_code == 422


def test_tag_endpoint_validates_k(client):
    assert client.post("/tag", json={"text": "Define density.", "k": 50}).status_code == 422


def test_batch_endpoint(client):
    r = client.post("/tag/batch", json={"items": [{"id": "a", "text": "Define density."},
                                                  {"id": "b", "text": "Solve 2x + 3 = 11."}]})
    body = r.json()
    assert r.status_code == 200 and body["n"] == 2
    assert [i["question_id"] for i in body["items"]] == ["a", "b"]
    assert 0 <= body["n_review"] <= 2


def test_batch_endpoint_rejects_empty(client):
    assert client.post("/tag/batch", json={"items": []}).status_code == 422


# ----------------------------------------------------------------- LLM adapter (offline + parsing only)
def test_offline_backend(tagger):
    out = OfflineBackend(tagger).tag_one("Find the slope of the line through (0, 1) and (2, 5).")
    assert out["backend"] == "offline" and out["objective"] == "M8.F.1"


def test_get_backend_default_offline(tagger):
    assert get_backend("offline", tagger=tagger).name == "offline"


def test_get_backend_errors(framework):
    with pytest.raises(ValueError):
        get_backend("offline")
    with pytest.raises(ValueError):
        get_backend("magic", framework=framework)


def test_build_prompt_lists_codes(framework):
    p = build_prompt("Define density.", framework)
    assert "S9.PS.3" in p and "Remember" in p and p.endswith("Question: Define density.")


def test_parse_llm_response_valid(framework):
    out = parse_llm_response('Sure! {"objective": "m8.g.1", "bloom": "apply", "difficulty": "Hard", "confidence": 1.7}',
                             framework)
    assert out == {"objective": "M8.G.1", "bloom": "Apply", "difficulty": "hard", "confidence": 1.0}


def test_parse_llm_response_invalid(framework):
    bad = ["no json here", '{"objective": "Z1.Z.1", "bloom": "Apply", "difficulty": "easy"}',
           '{"objective": "M8.G.1", "bloom": "Synthesize", "difficulty": "easy"}',
           '{"objective": "M8.G.1", "bloom": "Apply", "difficulty": "brutal"}']
    for raw in bad:
        with pytest.raises(ValueError):
            parse_llm_response(raw, framework)


# ----------------------------------------------------------------- CLI
def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_cli_tag(capsys, tmp_path):
    rc = main(["--model", str(tmp_path / "missing.pkl"), "tag", "Write 4500000 in scientific notation."])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["objective"] == "M8.EE.1"


def test_cli_generate_and_coverage(tmp_path, capsys):
    assert main(["generate", "--data-dir", str(tmp_path), "--n", "150", "--seed", "5"]) == 0
    capsys.readouterr()
    rc = main(["--standards", str(tmp_path / "standards.json"), "--questions", str(tmp_path / "questions.csv"),
               "coverage", "--out", str(tmp_path / "out")])
    summary = json.loads(capsys.readouterr().out)
    assert rc == 0 and summary["cells"] == 240
    assert (tmp_path / "out" / "coverage_heatmap.png").exists()


def test_cli_tag_file(tmp_path, capsys, bank):
    src = tmp_path / "in.csv"
    bank.head(12)[["question_id", "text"]].to_csv(src, index=False)
    rc = main(["--model", str(tmp_path / "missing.pkl"), "tag-file", str(src), "--out", str(tmp_path / "o.csv"),
               "--xlsx", str(tmp_path / "o.xlsx")])
    s = json.loads(capsys.readouterr().out)
    assert rc == 0 and s["n_items"] == 12
    assert (tmp_path / "o.csv").exists() and (tmp_path / "o.xlsx").exists()


def test_cli_tag_file_requires_text_column(tmp_path, capsys):
    src = tmp_path / "bad.csv"
    src.write_text("question\nhello\n")
    assert main(["--model", str(tmp_path / "missing.pkl"), "tag-file", str(src), "--out", str(tmp_path / "o.csv")]) == 2
