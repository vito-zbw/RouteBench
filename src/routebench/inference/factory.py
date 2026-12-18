"""Pick an inference backend from command-line settings.

- ``ollama``: the original Mac setup (loopback Ollama, digest from the local inventory).
- ``vllm``: an OpenAI-compatible vLLM server on the same node. Works on NVIDIA (CUDA)
  and AMD (ROCm/HIP) GPUs; the backend code is identical, only the server build differs.
"""

import argparse
from typing import Any

from routebench.inference.ollama import OllamaClient, model_digest
from routebench.inference.openai_compat import OpenAICompatClient, served_model
from routebench.ledger import Ledger

BACKENDS = ("ollama", "vllm")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=BACKENDS, default="vllm")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                        help="Ollama tag (e.g. qwen2.5:7b) or served vLLM model name")
    parser.add_argument("--model-revision", default=None,
                        help="vLLM only: Hugging Face revision recorded as the model fingerprint")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--structured", choices=("response_format", "guided_json"),
                        default="response_format",
                        help="vLLM structured-output field; older vLLM builds need guided_json")


def model_fingerprint(args: argparse.Namespace) -> str:
    if args.backend == "ollama":
        return model_digest(args.model, args.port or 11434)
    root = served_model(args.model, args.port or 8000)
    if not args.model_revision:
        raise SystemExit("--model-revision is required with --backend vllm")
    return f"{root}@{args.model_revision}"


def make_client(args: argparse.Namespace, ledger: Ledger, digest: str) -> Any:
    if args.backend == "ollama":
        return OllamaClient(ledger, model=args.model, digest=digest, port=args.port or 11434)
    return OpenAICompatClient(ledger, model=args.model, digest=digest, port=args.port or 8000,
                              structured=args.structured)
