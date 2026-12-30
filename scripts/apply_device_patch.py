"""Make a HippoRAG v1 checkout use the GPU when one is present.

Apply ``patches/hipporag-v1-cpu.patch`` first (it removes the FAISS GPU calls and
adds the local query-NER hook), then run this on the same checkout. Every place
the CPU patch pinned to ``'cpu'`` then follows ``ROUTEBENCH_DEVICE``, defaulting
to ``cuda`` when PyTorch sees a GPU. PyTorch ROCm builds report AMD GPUs through
the same ``torch.cuda`` API, so this covers both NVIDIA (CUDA) and AMD (ROCm/HIP).
FAISS stays on CPU (faiss-cpu) on every platform.

Usage: python scripts/apply_device_patch.py /path/to/HippoRAG-v1-patched
"""

import sys
from pathlib import Path

FILES = ("src/RetrievalModule.py", "src/hipporag.py", "src/lm_wrapper/huggingface_util.py")
HEADER = (
    "import os as _rb_os\n"
    "import torch as _rb_torch\n"
    "_RB_DEVICE = _rb_os.environ.get('ROUTEBENCH_DEVICE', "
    "'cuda' if _rb_torch.cuda.is_available() else 'cpu')  # routebench-device\n"
)


def patch(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    if "# routebench-device" in text:
        return 0
    count = text.count(".to('cpu')") + text.count("device='cpu'")
    if count == 0:
        raise SystemExit(f"{path}: no CPU pins found; apply hipporag-v1-cpu.patch first")
    text = text.replace(".to('cpu')", ".to(_RB_DEVICE)").replace("device='cpu'", "device=_RB_DEVICE")
    # The header must follow any `from __future__` imports to stay valid Python.
    lines = text.splitlines(keepends=True)
    cut = max((i + 1 for i, line in enumerate(lines) if line.startswith("from __future__")), default=0)
    path.write_text("".join(lines[:cut]) + HEADER + "".join(lines[cut:]), encoding="utf-8")
    return count


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    for name in FILES:
        print(f"{name}: {patch(root / name)} device sites")


if __name__ == "__main__":
    main()
