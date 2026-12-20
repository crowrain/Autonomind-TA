"""Compare commander defense with identical scripted plans and game seeds."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import hashlib
from pathlib import Path
from . import battle
from .__main__ import fingerprint
from .defense import load_weapon_ranges
from .llm import validate_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oa-bin', type=Path, required=True)
    parser.add_argument('--game-dir', type=Path, required=True)
    parser.add_argument('--llm-profile', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--map', action='append', dest='maps', required=True)
    parser.add_argument('--seed', action='append', dest='seeds', type=int, required=True)
    parser.add_argument('--ticks', type=int, default=480)
    parser.add_argument('--chunks', type=int, default=100)
    parser.add_argument('--sample-ticks', type=int, default=120)
    args = parser.parse_args()
    if len(set(args.maps)) != len(args.maps) or len(set(args.seeds)) != len(args.seeds):
        parser.error('maps and seeds must be unique')
    if not load_weapon_ranges(fingerprint(args.game_dir.resolve()), hashlib.sha256(args.oa_bin.read_bytes()).hexdigest()):
        parser.error('No weapon ranges for this game data and OA binary; comparison would be invalid')
    profile = validate_profile(json.loads(args.llm_profile.read_text(encoding='utf-8')))
    profile['model'] = 'scripted-defense-ablation'
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output_dir / 'manifest.json').write_text(json.dumps({
        'maps': args.maps, 'seeds': args.seeds, 'ticks': args.ticks, 'chunks': args.chunks,
        'sample_ticks': args.sample_ticks, 'plan': {'attack_group': 3, 'risk': True, 'energy_target': 1},
        'modes': {'legacy': 'active defense with fixed 600 radius', 'range': 'active defense using weapon ranges'}
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    base, planner, argv = battle.FirstBattlePolicy, battle.battle_plan, sys.argv
    def fixed(_profile: dict, _state: dict) -> tuple[dict, dict]:
        return ({'attack_group': 3, 'risk': True, 'energy_target': 1},
                {'latency_ms': 0, 'prompt_tokens': 0, 'completion_tokens': 0})
    try:
        battle.battle_plan = fixed
        with tempfile.TemporaryDirectory(prefix='autonomind-defense-profile-') as tmp:
            profile_path = Path(tmp) / 'profile.json'
            profile_path.write_text(json.dumps(profile), encoding='utf-8')
            profile_path.chmod(0o600)
            for mi, name in enumerate(args.maps):
                for seed in args.seeds:
                    for use_ranges in (False, True):
                        class Policy(base):
                            def __init__(self, *pos: object, **kw: object):
                                if not use_ranges:
                                    kw['defense_ranges'] = {}
                                super().__init__(*pos, **kw)
                        battle.FirstBattlePolicy = Policy
                        mode = 'range' if use_ranges else 'legacy'
                        output = args.output_dir / f'map-{mi}-seed-{seed}-{mode}.jsonl'
                        sys.argv = ['battle', '--oa-bin', str(args.oa_bin), '--game-dir', str(args.game_dir),
                                    '--output', str(output), '--seed', str(seed), '--map', name,
                                    '--ticks', str(args.ticks), '--chunks', str(args.chunks),
                                    '--sample-ticks', str(args.sample_ticks), '--llm-profile', str(profile_path)]
                        if use_ranges:
                            sys.argv.append('--experimental-defense-ranges')
                        print(f'START {name} seed={seed} defense={mode}', flush=True)
                        result = battle.main()
                        if result:
                            return result
    finally:
        battle.FirstBattlePolicy, battle.battle_plan, sys.argv = base, planner, argv
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
