from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app import main as app_main
from app.jobs import JobManager
from app.storage import LocalStorageService
from pipeline.score import Bar, Beat, KeyInfo, Note, Score, TempoInfo, Track


def _make_dummy_score(title: str) -> Score:
    return Score(
        version=1,
        title=title,
        tuning=[40, 45, 50, 55, 59, 64],
        tuningName="Standard (E A D G B E)",
        capo=0,
        key=KeyInfo(tonic="A", scale="minor", confidence=0.9),
        tempo=TempoInfo(bpm=120.0, offsetSec=0.0),
        timeSignature=(4, 4),
        syncPoints=[],
        phrases=[],
        tracks=[
            Track(
                name="Lead",
                bars=[Bar(beats=[Beat(duration=1, notes=[Note(id="n-1", string=3, fret=2, pitch=57, confidence=0.9)])])],
            )
        ],
    )


def test_post_job_rejects_bad_magic_bytes():
    client = TestClient(app_main.app)
    res = client.post("/jobs", files={"file": ("fake.mp3", b"NOT_AN_AUDIO_FILE_12345", "audio/mpeg")})
    assert res.status_code == 400
    assert "magic-byte" in res.json()["detail"].lower()


def test_post_job_rejects_missing_anchor_for_position_lock():
    client = TestClient(app_main.app)
    res = client.post(
        "/jobs",
        files={"file": ("song.mp3", b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 64, "audio/mpeg")},
        data={"fret_mode": "position_lock"},
    )
    assert res.status_code == 400
    assert "anchor_fret" in res.json()["detail"]


def test_invalid_job_uuid_returns_400():
    client = TestClient(app_main.app)
    assert client.get("/jobs/../../etc/passwd").status_code in (400, 404)
    assert client.get("/jobs/not-a-uuid").status_code == 400
    assert client.get("/scores/not-a-uuid").status_code == 400


def test_full_job_lifecycle_serves_score_and_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_storage = LocalStorageService(root=tmp_path)

    def _mock_runner(_upload: Path, job_dir: Path, opts, on_progress):
        on_progress("separating", 40)
        (job_dir / "original.mp3").write_bytes(b"ID3orig")
        (job_dir / "guitar.mp3").write_bytes(b"ID3gtr")
        return _make_dummy_score(opts.title or "Demo")

    monkeypatch.setattr(app_main, "storage", test_storage)
    monkeypatch.setattr(app_main, "job_manager", JobManager(storage=test_storage, runner=_mock_runner))
    monkeypatch.setattr(app_main, "probe_media_duration", lambda _p: 12.5)

    client = TestClient(app_main.app)
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
    create_res = client.post(
        "/jobs",
        files={"file": ("my_riff.mp3", mp3_bytes, "audio/mpeg")},
        data={"title": "My Riff", "fret_mode": "legato"},
    )
    assert create_res.status_code == 202
    job_id = create_res.json()["jobId"]

    # Poll briefly until background thread completes
    status_data = None
    for _ in range(30):
        poll = client.get(f"/jobs/{job_id}")
        assert poll.status_code == 200
        status_data = poll.json()
        if status_data["status"] == "ready":
            break
        time.sleep(0.05)

    assert status_data is not None and status_data["status"] == "ready"
    assert status_data["scoreUrl"] == f"/scores/{job_id}"
    assert status_data["originalAudioUrl"] == f"/audio/{job_id}/original"
    assert status_data["guitarAudioUrl"] == f"/audio/{job_id}/guitar"

    score_res = client.get(f"/scores/{job_id}")
    assert score_res.status_code == 200
    assert score_res.json()["title"] == "My Riff"

    orig_res = client.get(f"/audio/{job_id}/original")
    assert orig_res.status_code == 200
    assert orig_res.content == b"ID3orig"

    gtr_res = client.get(f"/audio/{job_id}/guitar")
    assert gtr_res.status_code == 200
    assert gtr_res.content == b"ID3gtr"

    # Restarting JobManager still recovers completed score & audio from disk
    monkeypatch.setattr(app_main, "job_manager", JobManager(storage=test_storage, runner=_mock_runner))
    recovered = client.get(f"/jobs/{job_id}")
    assert recovered.status_code == 200
    assert recovered.json()["status"] == "ready"


def test_dev_local_mode_false_requires_auth(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEV_LOCAL_MODE", "false")
    client = TestClient(app_main.app)
    res = client.get("/jobs/00000000-0000-0000-0000-000000000001")
    assert res.status_code == 401


def test_failed_job_and_missing_uuid_leave_no_stray_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_storage = LocalStorageService(root=tmp_path)

    def _failing_runner(_upload: Path, job_dir: Path, _opts, _on_progress):
        (job_dir / "partial.mp3").write_bytes(b"partial")
        raise RuntimeError("No guitar detected")

    monkeypatch.setattr(app_main, "storage", test_storage)
    monkeypatch.setattr(app_main, "job_manager", JobManager(storage=test_storage, runner=_failing_runner))
    monkeypatch.setattr(app_main, "probe_media_duration", lambda _p: 5.0)

    client = TestClient(app_main.app)
    missing_uid = "00000000-0000-0000-0000-000000000099"
    assert client.get(f"/scores/{missing_uid}").status_code == 404
    assert not (test_storage.jobs_dir / missing_uid).exists()

    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
    res = client.post("/jobs", files={"file": ("riff.mp3", mp3_bytes, "audio/mpeg")})
    assert res.status_code == 202
    job_id = res.json()["jobId"]

    for _ in range(30):
        poll = client.get(f"/jobs/{job_id}").json()
        if poll["status"] == "failed":
            break
        time.sleep(0.05)

    assert poll["status"] == "failed"
    assert list(test_storage.uploads_dir.iterdir()) == []
    assert not (test_storage.jobs_dir / job_id).exists()


def test_cancel_running_job_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading

    test_storage = LocalStorageService(root=tmp_path)
    started = threading.Event()

    def _slow_runner(_upload: Path, _job_dir: Path, _opts, on_progress):
        started.set()
        for _ in range(40):
            on_progress("separating", 30)
            time.sleep(0.05)
        return _make_dummy_score("Never")

    monkeypatch.setattr(app_main, "storage", test_storage)
    monkeypatch.setattr(app_main, "job_manager", JobManager(storage=test_storage, runner=_slow_runner))
    monkeypatch.setattr(app_main, "probe_media_duration", lambda _p: 10.0)

    client = TestClient(app_main.app)
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00\x00\x00" + b"\x00" * 64
    job_id = client.post("/jobs", files={"file": ("slow.mp3", mp3_bytes, "audio/mpeg")}).json()["jobId"]
    assert started.wait(timeout=2.0)

    cancel_res = client.post(f"/jobs/{job_id}/cancel")
    assert cancel_res.status_code == 200

    for _ in range(30):
        poll = client.get(f"/jobs/{job_id}").json()
        if poll["status"] == "failed":
            break
        time.sleep(0.05)

    assert poll["status"] == "failed"
    assert "Cancelled" in (poll["error"] or "")
    assert not (test_storage.jobs_dir / job_id).exists()
