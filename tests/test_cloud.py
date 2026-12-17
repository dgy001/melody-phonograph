from collections import namedtuple
from fastapi.testclient import TestClient
import cloud_server as cloud


def test_public_subpath_and_processing_notice():
    client = TestClient(cloud.application)
    page = client.get("/")
    assert page.status_code == 200
    assert '"/melody/static/app.js?' in page.text
    assert "音频上传至服务器处理" in page.text
    assert "声音只在本机处理" not in page.text
    script = client.get("/static/app.js").text
    assert "fetch('/melody/api/transcribe'" in script
    assert "new Worker('/melody/static/pitch-worker.js" in script
    assert "本机服务" not in script


def test_cross_origin_upload_is_rejected():
    client = TestClient(cloud.application)
    response = client.post("/api/transcribe", headers={"Origin": "https://unrelated.invalid"})
    assert response.status_code == 403


def test_storage_reservation_rejects_before_creating_job(monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(cloud.shutil, "disk_usage", lambda _: Usage(1024, 1024, 0))
    count = len(cloud.melody.jobs)
    response = TestClient(cloud.application).post("/api/transcribe")
    assert response.status_code == 503
    assert len(cloud.melody.jobs) == count
