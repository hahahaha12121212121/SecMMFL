"""Only compare completed runs sharing a frozen data/model/training protocol."""
import argparse
import json
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.federation_contract import compare_engine_protocols


def compare(baseline, candidate, kind):
    required = {'protocol_hash', 'mode', 'final', 'attack_config', 'aggregator'}
    if any(not required <= set(result) for result in (baseline, candidate)):
        raise ValueError('Comparison requires feature-baseline summaries; real paper pipelines need a task-specific comparison')
    for result in (baseline, candidate):
        if result['status'] != 'complete':
            raise ValueError('Incomplete/failed results cannot be compared')
    engine_comparison = compare_engine_protocols(baseline, candidate)
    if baseline['protocol_hash'] != candidate['protocol_hash']:
        raise ValueError('Different data/model/training/source protocols')
    if baseline['mode'] != candidate['mode']:
        raise ValueError('Different feature/raw/synthetic modes')
    if baseline.get('privacy_probe_config', []) != candidate.get('privacy_probe_config', []):
        raise ValueError('Different privacy evaluation protocols')
    if kind == 'defense':
        if baseline['attack_config'] != candidate['attack_config']:
            raise ValueError('Defense comparison requires identical attack capabilities/budgets')
    elif kind == 'attack':
        if baseline['attack'] != 'none' or candidate['attack'] == 'none':
            raise ValueError('Attack comparison requires a clean baseline and attacked candidate')
        if (baseline.get('aggregator_config', {'name': baseline['aggregator']}) !=
                candidate.get('aggregator_config', {'name': candidate['aggregator']})):
            raise ValueError('Clean/attacked pair requires the same aggregation method')
        if baseline.get('defense_config', []) != candidate.get('defense_config', []):
            raise ValueError('Clean/attacked pair requires the same defense pipeline')
    else:
        raise ValueError('Unknown comparison kind')
    a, b = baseline['final'], candidate['final']
    metric = 'accuracy' if a['accuracy'] is not None else 'macro_f1'
    return {'mode': baseline['mode'], 'paper_reproduction': False,
            'federated_engine_comparison': engine_comparison,
            'kind': kind, 'utility_metric': metric,
            'baseline_utility': a[metric], 'candidate_utility': b[metric],
            'candidate_minus_baseline_pp': 100 * (b[metric] - a[metric]),
            'candidate_backdoor_asr': b['backdoor_asr'],
            'baseline_privacy': baseline.get('privacy'), 'candidate_privacy': candidate.get('privacy'),
            'baseline_defenses': baseline.get('defense_config', []),
            'candidate_defenses': candidate.get('defense_config', []),
            'baseline_upload_mb': baseline['logical_upload_bytes'] / 1e6,
            'candidate_upload_mb': candidate['logical_upload_bytes'] / 1e6,
            'baseline_elapsed_seconds': baseline['elapsed_seconds_before_summary_write'],
            'candidate_elapsed_seconds': candidate['elapsed_seconds_before_summary_write'],
            'candidate_incremental_attack_seconds': candidate['attack_seconds'],
            'timing_note': 'single CPU smoke observation; not an optimization speedup benchmark'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--kind', choices=['attack', 'defense'], required=True)
    args = p.parse_args()
    print(json.dumps(compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()), args.kind), indent=2))
