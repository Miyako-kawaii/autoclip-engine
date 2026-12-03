"""Tests for `autoclip doctor` CLI diagnostics & zero-secret leakage."""

from __future__ import annotations

import json

from autoclip import __version__
from autoclip.cli import main


def test_doctor_reports_ready_and_never_leaks_secret(monkeypatch, capsys) -> None:
    fake_secret = "SUPER_SECRET_TEST_KEY_999999"
    fake_appid = "9876543210"
    monkeypatch.setenv("VOLC_TTS_API_KEY", fake_secret)
    monkeypatch.setenv("VOLC_TTS_APPID", fake_appid)

    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert fake_secret not in out
    assert fake_appid not in out

    data = json.loads(out)
    assert data["status"] == "ready"
    assert data["version"] == __version__
    assert data["api_env_status"]["doubao_tts_v3_configured"] is True
    assert data["api_env_status"]["preview_no_tts_ready"] is True
    assert data["runtime_checks"]["imageio_ffmpeg"] is True
