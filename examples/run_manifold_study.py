#!/usr/bin/env python3
"""
Source-checkout wrapper delegating to `versorc_math.cli`.

Usage:
  python examples/run_manifold_study.py examples/study_configs/preconditioning_dirac.json --out out.json
  python examples/run_manifold_study.py --dump-schema field_topology_analysis
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from versorc_math import cli  # noqa: E402


def main() -> int:
    argv = list(sys.argv[1:])
    if argv and argv[0] == "--dump-schema":
        return cli.main(["schemas", *argv[1:]])
    if argv and argv[0] not in (
        "schemas",
        "run",
        "series",
        "fields",
        "representations",
        "precondition",
        "catalog",
        "audit",
        "-h",
        "--help",
    ):
        return cli.main(["run", *argv])
    return cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
