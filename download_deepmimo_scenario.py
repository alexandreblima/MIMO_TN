#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


def main() -> int:
    scenario = "asu_campus_3p5"
    out_dir = Path("deepmimo_scenarios")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import deepmimo as dm
    except ImportError as e:
        print("DeepMIMO is not installed. Run: pip install --pre deepmimo")
        print(f"Original error: {e}")
        return 2

    target = out_dir / scenario
    if target.exists():
        print(f"Scenario already present: {target}")
        return 0

    print(f"Downloading DeepMIMO scenario '{scenario}' into {out_dir} ...")
    dm.download(scenario, output_dir=str(out_dir))

    if target.exists():
        print(f"Scenario ready: {target}")
        return 0

    print(f"Download finished but scenario folder was not found at {target}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
