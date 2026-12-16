"""Offline smoke coverage for the starter CLI."""

import json
from pathlib import Path

import pytest
from _pytest.capture import CaptureFixture
from _pytest.monkeypatch import MonkeyPatch

from routebench import cli
from routebench.cli import main
from routebench.inference.ollama import InferenceError, Result


def test_doctor_reports_machine(capsys: CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["free_disk_bytes"] > 0


def test_doctor_probes_model(capsys: CaptureFixture[str], monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "model_digest", lambda model: f"{model}-digest")
    assert main(["doctor", "--model", "fixture"]) == 0
    assert json.loads(capsys.readouterr().out)["digest"] == "fixture-digest"


def test_doctor_reports_probe_failure(
    capsys: CaptureFixture[str], monkeypatch: MonkeyPatch,
) -> None:
    def unavailable(_model: str) -> str:
        raise InferenceError("Local Ollama unavailable")

    monkeypatch.setattr(cli, "model_digest", unavailable)
    assert main(["doctor", "--model", "fixture"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["ollama_error"] == "Local Ollama unavailable"
    assert report["free_disk_bytes"] > 0


def test_pilot_requires_absolute_artifact_root(capsys: CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["pilot", "--artifact-root", "relative"])
    assert error.value.code == 2
    assert "must be absolute" in capsys.readouterr().err


def test_pilot_excludes_three_warmups(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    calls: list[str] = []

    class FakeClient:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def chat(self, _prompt: str, *, stage: str, **_kwargs: object) -> Result:
            calls.append(stage)
            return Result('{"entities": []}', 1, 1, False)

    monkeypatch.setattr(cli, "model_digest", lambda _model: "fixture-digest")
    monkeypatch.setattr(cli, "OllamaClient", FakeClient)
    result = cli.pilot_inference("fixture-model", 2, tmp_path)
    assert result["warmups_excluded"] == 3
    assert calls == ["invented-pilot-warmup"] * 3 + ["invented-throughput-pilot"] * 2
