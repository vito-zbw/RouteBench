"""Initial offline diagnostics CLI."""

import argparse
import json
import platform
import shutil
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="routebench", description="RouteBench local study tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Report local Python, architecture and free disk space")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        usage = shutil.disk_usage(".")
        print(json.dumps({"architecture": platform.machine(), "python": platform.python_version(), "free_disk_bytes": usage.free}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
