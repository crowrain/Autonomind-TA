"""Summarize LLM-baseline JSONL journals for a paired model comparison."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .journal import JournalError
from .report import read_trace


def summarize_run(path: Path) -> dict[str, Any]:
    records = read_trace(path)
    if not records or records[0]['kind'] != 'run_started':
        raise JournalError(f"Missing run_started: {path.name}")
    config = records[0]['data']
    if config.get('mode') != 'llm-baseline' or not isinstance(config.get('llm'), dict):
        raise JournalError(f"Not an LLM baseline journal: {path.name}")
    setup = next((r['data'].get('setup') for r in records if r['kind'] == 'match_started'), None)
    decisions = [r['data'] for r in records if r['kind'] == 'llm_decision']
    observations = [r['data'] for r in records if r['kind'] == 'observation']
    intents = [r['data'].get('arguments', {}) for r in records if r['kind'] == 'order_intent']
    latest = observations[-1] if observations else {}
    own = [u for u in latest.get('units', []) if u.get('owner') == latest.get('player')]
    latencies = [d['metrics']['latency_ms'] for d in decisions if d.get('status') == 'accepted'
                 and isinstance(d.get('metrics'), dict) and type(d['metrics'].get('latency_ms')) is int]
    plans = [d['plan'] for d in decisions if d.get('status') == 'accepted' and isinstance(d.get('plan'), dict)]
    token_totals: dict[str, int] = {}
    for key in ('prompt_tokens', 'completion_tokens'):
        values = [d.get('metrics', {}).get(key) for d in decisions if isinstance(d.get('metrics'), dict)]
        available = [v for v in values if type(v) is int]
        if available:
            token_totals[key] = sum(available)
    terminal = records[-1]['data'] if records[-1]['kind'] in ('run_finished', 'run_failed') else None
    return {'journal': path.name, 'model': config['llm']['model'], 'seed': config['seed'],
            'ticks': config['ticks'], 'chunks': config['chunks'], 'sample_ticks': config['sample_ticks'],
            'expected_map': config['expected_map'], 'setup': setup, 'policy': config['policy'], 'base_url': config['llm']['base_url'],
            'oa_sha256': config['oa_sha256'], 'game_data_sha256': config['game_data_sha256'],
            'profile': {k: config['llm'][k] for k in ('timeout', 'interval_ticks', 'valid_ticks')},
            'status': records[-1]['kind'], 'terminal': terminal,
            'requests': sum(r['kind'] == 'llm_request' for r in records),
            'decision_status': dict(Counter(d.get('status', 'unknown') for d in decisions)),
            'risky_plans': sum(p.get('risk') is True for p in plans),
            'non_risky_plans': sum(p.get('risk') is False for p in plans),
            'plan_parameters': {key: [p[key] for p in plans if type(p.get(key)) is int]
                                for key in ('attack_group', 'factory_queue', 'max_builders')},
            'latency_ms': latencies, 'token_totals': token_totals,
            'orders': dict(Counter(a.get('kind', 'unknown') for a in intents)),
            'visible_enemy_frames': sum(any(u.get('owner') != o.get('player') for u in o.get('units', []))
                                        for o in observations),
            'last_observation_tick': latest.get('tick'),
            'own_types': dict(Counter(u.get('type', 'unknown') for u in own)),
            'economy': latest.get('economy')}


def build_report(paths: list[Path]) -> dict[str, Any]:
    runs = [summarize_run(path) for path in paths]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[run['model']].append(run)
    summaries = {}
    for model, entries in grouped.items():
        latencies = [n for run in entries for n in run['latency_ms']]
        accepted = sum(run['decision_status'].get('accepted', 0) for run in entries)
        failed = sum(sum(n for status, n in run['decision_status'].items() if status != 'accepted') for run in entries)
        summaries[model] = {'runs': len(entries), 'seeds': sorted(run['seed'] for run in entries),
                            'requests': sum(run['requests'] for run in entries),
                            'accepted_plans': accepted, 'other_decisions': failed,
                            'risky_plans': sum(run['risky_plans'] for run in entries),
                            'non_risky_plans': sum(run['non_risky_plans'] for run in entries),
                            'latency_median_ms': statistics.median(latencies) if latencies else None,
                            'latency_first_ms': [run['latency_ms'][0] if run['latency_ms'] else None for run in entries],
                            'latency_range_ms': [min(latencies), max(latencies)] if latencies else None,
                            'plan_parameters_mean': {key: (statistics.mean(values) if values else None)
                                for key in ('attack_group', 'factory_queue', 'max_builders')
                                for values in [[v for run in entries for v in run['plan_parameters'][key]]]},
                            'orders': dict(sum((Counter(run['orders']) for run in entries), Counter())),
                            'visible_enemy_frames': sum(run['visible_enemy_frames'] for run in entries)}
    settings = {(r['ticks'], r['chunks'], r['sample_ticks'], r['oa_sha256'], r['game_data_sha256'],
                 r['expected_map'], json.dumps(r['setup'], sort_keys=True), r['base_url'], tuple(sorted(r['policy'].items())),
                 tuple(sorted(r['profile'].items()))) for r in runs}
    seed_sets = [tuple(sorted(run['seed'] for run in entries)) for entries in grouped.values()]
    return {'format': 1, 'matching_settings': len(settings) == 1,
            'matching_seeds': len(seed_sets) > 1 and len(set(seed_sets)) == 1,
            'models': summaries, 'runs': runs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journals', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        report = build_report(args.journals)
        payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
        if args.output:
            with args.output.open('x', encoding='utf-8') as target:
                target.write(payload)
        else:
            print(payload, end='')
        return 0
    except (OSError, ValueError, KeyError, TypeError, JournalError) as error:
        print(f'comparison failed: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
