"""Offline smoke coverage for the starter CLI."""

import json

from _pytest.capture import CaptureFixture

from routebench.cli import main


def test_doctor_reports_machine(capsys: CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["free_disk_bytes"] > 0
