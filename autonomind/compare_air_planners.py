"""Run paired air battles with fixed and LLM plans using the same executor."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from . import battle
from .llm import validate_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oa-bin', type=Path, required=True)
    parser.add_argument('--game-dir', type=Path, required=True)
    parser.add_argument('--llm-profile', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--map', action='append', dest='maps', required=True)
    parser.add_argument('--seed', action='append', type=int, dest='seeds', required=True)
    parser.add_argument('--ticks', type=int, default=480)
    parser.add_argument('--chunks', type=int, default=100)
    parser.add_argument('--sample-ticks', type=int, default=120)
    args = parser.parse_args()
    if len(set(args.maps)) != len(args.maps) or len(set(args.seeds)) != len(args.seeds):
        parser.error('maps and seeds must not be repeated')
    profile = validate_profile(json.loads(args.llm_profile.read_text(encoding='utf-8')))
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output_dir / 'manifest.json').write_text(json.dumps({
        'maps': args.maps, 'seeds': args.seeds, 'ticks': args.ticks, 'chunks': args.chunks,
        'sample_ticks': args.sample_ticks, 'fixed_plan': {'attack_group': 3, 'risk': True, 'energy_target': 1},
        'llm_model': profile['model'],
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    actual_planner, original_argv = battle.battle_plan, sys.argv

    def fixed_plan(_profile: dict, _state: dict) -> tuple[dict, dict]:
        return ({'attack_group': 3, 'risk': True, 'energy_target': 1},
                {'latency_ms': 0, 'prompt_tokens': 0, 'completion_tokens': 0})

    try:
        with tempfile.TemporaryDirectory(prefix='autonomind-paired-profile-') as tmp:
            tmp_path = Path(tmp)
            profiles = {'fixed': {**profile, 'model': 'scripted-fixed-plan'}, 'llm': profile}
            paths = {}
            for mode, value in profiles.items():
                path = tmp_path / (mode + '.json')
                path.write_text(json.dumps(value), encoding='utf-8')
                path.chmod(0o600)
                paths[mode] = path
            for map_index, name in enumerate(args.maps):
                for seed in args.seeds:
                    for mode in ('fixed', 'llm'):
                        battle.battle_plan = fixed_plan if mode == 'fixed' else actual_planner
                        output = args.output_dir / f'map-{map_index}-seed-{seed}-{mode}.jsonl'
                        sys.argv = ['battle', '--oa-bin', str(args.oa_bin), '--game-dir', str(args.game_dir),
                                    '--output', str(output), '--seed', str(seed), '--map', name,
                                    '--ticks', str(args.ticks), '--chunks', str(args.chunks),
                                    '--sample-ticks', str(args.sample_ticks), '--llm-profile', str(paths[mode])]
                        print(f'START {name} seed={seed} mode={mode}', flush=True)
                        status = battle.main()
                        if status:
                            return status
    finally:
        battle.battle_plan, sys.argv = actual_planner, original_argv
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
