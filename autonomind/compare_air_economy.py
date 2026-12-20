"""Compare air-production coordination with identical scripted plans, without an LLM."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from . import battle
from .llm import DEFAULT_PROFILE


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oa-bin", type=Path, required=True)
    parser.add_argument("--game-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--map", default="Canal Crossing")
    parser.add_argument("--ticks", type=int, default=12000)
    parser.add_argument("--compare", choices=("coordination", "metal-sites"), default="coordination")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "coordination" if args.compare == "coordination" else "metal-sites"
    outputs = [args.output_dir / f"{prefix}-fixed-{mode}.jsonl" for mode in ("baseline", "coordinated")]
    if any(path.exists() for path in outputs):
        parser.error("output journals already exist; select a new output directory")

    original_policy = battle.FirstBattlePolicy
    original_planner = battle.battle_plan
    original_argv = sys.argv

    def fixed_plan(profile: dict, state: dict) -> tuple[dict, dict]:
        return ({"attack_group": 3, "risk": True, "energy_target": 2 if state["tick"] >= 3600 else 1},
                {"latency_ms": 0, "prompt_tokens": 0, "completion_tokens": 0})

    try:
        battle.battle_plan = fixed_plan
        with tempfile.TemporaryDirectory(prefix="autonomind-profile-") as temporary:
            profile = Path(temporary) / "profile.json"
            profile.write_text(json.dumps({**DEFAULT_PROFILE, "model": "scripted-plan"}), encoding="utf-8")
            for enabled, output in zip((False, True), outputs):
                class ExperimentPolicy(original_policy):
                    def __init__(self, *positional: object, **keyword: object):
                        keyword["coordinate_economy"] = enabled if args.compare == "coordination" else True
                        super().__init__(*positional, **keyword)

                    def metal_site(self) -> dict | None:
                        if args.compare == "metal-sites" and not enabled:
                            x, z = self.origin
                            return {"point": [x, z + 160], "source": "experiment_fixed"}
                        return super().metal_site()

                    def retry_metal_site(self) -> bool:
                        if args.compare == "metal-sites" and not enabled:
                            return False
                        return super().retry_metal_site()

                battle.FirstBattlePolicy = ExperimentPolicy
                sys.argv = ["battle", "--oa-bin", str(args.oa_bin), "--game-dir", str(args.game_dir),
                            "--output", str(output), "--seed", str(args.seed), "--ticks", str(args.ticks),
                            "--chunks", "1", "--sample-ticks", "120", "--map", args.map,
                            "--llm-profile", str(profile)]
                if battle.main() != 0:
                    return 1
    finally:
        battle.FirstBattlePolicy = original_policy
        battle.battle_plan = original_planner
        sys.argv = original_argv
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
