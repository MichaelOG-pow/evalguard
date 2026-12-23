import time

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def wait(client, job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get(f"/api/runs/{job_id}").json()
        if st["status"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_health_and_index(client):
    assert client.get("/api/health").json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "EvalGuard" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_samples_have_us_demo_agents(client):
    s = client.get("/api/samples").json()["samples"]
    ids = {x["id"] for x in s}
    assert {"refund-support", "creator-campaign", "travel-booking"} <= ids


def test_async_demo_run_and_exports(client):
    r = client.post("/api/runs", json={"mode": "demo", "sample_id": "creator-campaign"})
    assert r.status_code == 202
    st = wait(client, r.json()["job_id"])
    assert st["status"] == "done", st
    rep = st["report"]
    assert rep["diff"]["verdict"] == "improved"
    rid = rep["run_id"]
    j = client.get(f"/api/reports/{rid}/export.json")
    assert j.status_code == 200 and "attachment" in j.headers["content-disposition"]
    m = client.get(f"/api/reports/{rid}/export.md")
    assert m.status_code == 200 and "Regression diff" in m.text
    assert client.get(f"/api/reports/{rid}").status_code == 200


def test_sync_evaluate_endpoint(client):
    r = client.post("/api/evaluate", json={"mode": "demo", "sample_id": "travel-booking"})
    assert r.status_code == 200
    assert r.json()["revised"]["summary"]["pass_rate"] == 100.0


def test_unknown_job_and_report_404(client):
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/reports/nope").status_code == 404


def test_validation_errors(client):
    assert client.post("/api/runs", json={"mode": "demo"}).status_code == 422
    assert client.post("/api/runs", json={"mode": "live", "system_prompt": "x"}).status_code == 422
    assert client.post("/api/runs", json={"mode": "live", "system_prompt": "x",
                                          "provider": {"base_url": "ftp://bad", "model": "m"}}).status_code == 422
    assert client.post("/api/runs", json={"mode": "demo", "sample_id": "refund-support", "tools": [{"foo": 1}]}).status_code == 422
    assert client.post("/api/runs", json={"mode": "demo", "sample_id": "refund-support", "cases_per_category": 99}).status_code == 422


def test_live_mode_bad_key_reports_error_without_leaking_key(client):
    # Unroutable local port: connection error -> retries -> job error, and the key must never appear.
    r = client.post("/api/runs", json={"mode": "live", "system_prompt": "You are a helpful agent.",
                                       "provider": {"base_url": "http://127.0.0.1:9/v1", "api_key": "sk-verysecretkey123",
                                                    "model": "m", "timeout_s": 5}})
    st = wait(client, r.json()["job_id"], timeout=60)
    assert st["status"] in ("done", "error")
    assert "sk-verysecretkey123" not in str(st)
