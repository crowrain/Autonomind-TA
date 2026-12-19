"""Evaluate one LLM on recorded, player-view contexts and optional synthetic variants."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from .journal import JournalError
from .llm import LLMError, plan, validate_profile
from .report import read_trace


def cases_from_records(records: list[dict[str, Any]], ticks: list[int], synthetic: bool) -> list[dict[str, Any]]:
    by_tick = {r['data'].get('tick'): r['data'].get('context') for r in records
               if r['kind'] == 'llm_request' and isinstance(r['data'].get('context'), dict)}
    if len(set(ticks)) != len(ticks) or any(tick not in by_tick for tick in ticks):
        raise ValueError('Requested ticks must be unique and have recorded LLM contexts')
    cases = [{'case': f'recorded-{tick}', 'synthetic': False, 'state': copy.deepcopy(by_tick[tick])}
             for tick in ticks]
    if synthetic:
        if not cases:
            raise ValueError('Synthetic variants require at least one recorded context')
        enemy = copy.deepcopy(cases[-1]['state'])
        enemy['visible_enemy_types'] = {'CORCOM': 1, 'CORAK': 3}
        enemy['radar_contacts'] = 2
        cases.append({'case': 'synthetic-visible-enemies', 'synthetic': True, 'state': enemy})
        low = copy.deepcopy(cases[-2]['state'])
        for resource in ('metal', 'energy'):
            if not isinstance(low.get('economy', {}).get(resource), dict):
                raise ValueError('Recorded economy is missing')
            low['economy'][resource].update(amount=0, income=1, expense=20)
        low['visible_enemy_types'] = {}
        low['radar_contacts'] = 0
        cases.append({'case': 'synthetic-resource-deficit', 'synthetic': True, 'state': low})
    return cases


def evaluate(profile: dict[str, Any], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for case in cases:
        try:
            result, metrics = plan(profile, case['state'])
            output.append({**case, 'status': 'accepted', 'plan': result, 'metrics': metrics})
        except LLMError as error:
            output.append({**case, 'status': 'error', 'error': str(error)})
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--tick', type=int, action='append', required=True)
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        profile = validate_profile(json.loads(args.profile.read_text(encoding='utf-8')))
        cases = cases_from_records(read_trace(args.source), args.tick, args.synthetic)
        data = {'format': 1, 'model': profile['model'],
                'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
                'cases': evaluate(profile, cases)}
        with args.output.open('x', encoding='utf-8') as target:
            json.dump(data, target, ensure_ascii=False, indent=2)
            target.write('\n')
        print(json.dumps({'model': profile['model'], 'cases': len(cases),
                          'accepted': sum(c['status'] == 'accepted' for c in data['cases'])}))
        return 0
    except (OSError, ValueError, KeyError, TypeError, JournalError) as error:
        print(f'context comparison failed: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
