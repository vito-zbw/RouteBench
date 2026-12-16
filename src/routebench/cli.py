"""Initial offline diagnostics CLI."""

import argparse
import json
import platform
import shutil
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from routebench.inference.ollama import InferenceError, OllamaClient, model_digest
from routebench.ledger import Ledger

PILOT_SCHEMA = {
    "type": "object",
    "properties": {"entities": {"type": "array", "items": {"type": "string"}}},
    "required": ["entities"],
}


def pilot_inference(model: str, samples: int, artifact_root: Path) -> dict[str, object]:
    """Run an isolated invented-text server pilot; no corpus or v1 prompt is implied."""
    if samples < 1:
        raise ValueError("samples must be positive")
    digest = model_digest(model)
    ledger = Ledger(artifact_root / "pilot" / "inference.sqlite")
    client = OllamaClient(ledger, model=model, digest=digest)
    try:
        times: list[float] = []
        for number in range(3):
            client.chat(
                f'Return JSON with an entities list for this invented name: Warmup {number}.',
                stage="invented-pilot-warmup", schema=PILOT_SCHEMA, cache=False,
                num_predict=128,
            )
        for number in range(samples):
            prompt = (
                "Return JSON with an entities list of names in this invented passage: "
                f"Aster {number} visited Birch Town with Cedar {number}."
            )
            start = time.perf_counter_ns()
            client.chat(prompt, stage="invented-throughput-pilot", schema=PILOT_SCHEMA,
                        cache=False, num_predict=128)
            times.append((time.perf_counter_ns() - start) / 1_000_000)
        return {"kind": "invented_inference_only", "model": model, "digest": digest,
                "warmups_excluded": 3, "samples": samples, "mean_ms": statistics.mean(times),
                "median_ms": statistics.median(times), "artifact_root": str(artifact_root)}
    finally:
        ledger.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="routebench", description="RouteBench local study tools")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report system details and optionally probe Ollama")
    doctor.add_argument("--model", help="Check the named local Ollama model and report its digest")
    pilot = commands.add_parser("pilot", help="Measure local Ollama inference on invented text")
    pilot.add_argument("--model", default="qwen2.5:7b", help="Installed Ollama model name")
    pilot.add_argument("--samples", type=int, default=32, help="Number of invented passages")
    pilot.add_argument("--artifact-root", type=Path, required=True,
                       help="Absolute directory outside the Git checkout for private results")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        usage = shutil.disk_usage(".")
        report = {"architecture": platform.machine(), "python": platform.python_version(),
                  "free_disk_bytes": usage.free}
        if args.model is not None:
            report["model"] = args.model
            try:
                report["digest"] = model_digest(args.model)
            except InferenceError as exc:
                report["ollama_error"] = str(exc)
                print(json.dumps(report))
                return 2
        print(json.dumps(report))
    elif args.command == "pilot":
        if not args.artifact_root.is_absolute():
            parser.error("--artifact-root must be absolute")
        if args.artifact_root.resolve().is_relative_to(Path.cwd().resolve()):
            parser.error("--artifact-root must be outside the Git checkout")
        try:
            print(json.dumps(pilot_inference(args.model, args.samples, args.artifact_root)))
        except (InferenceError, ValueError) as exc:
            parser.exit(2, f"pilot: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
