"""Paired execution and seed statistics; preserves raw results and failed runs."""
import math
import csv
import statistics
import traceback
from pathlib import Path

from src.artifacts import Experiment, write_json
from src.benchmark_entry import compile_config, inspect


def statistics_for(values):
    measured = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
    return dict(n=len(measured), missing=len(values) - len(measured),
                mean=statistics.mean(measured) if measured else None,
                std=statistics.stdev(measured) if len(measured) > 1 else None)


def feature_metrics(result):
    metrics = {key: result['final'].get(key) for key in ('accuracy', 'macro_f1', 'backdoor_asr')}
    metrics.update(logical_upload_bytes=result['logical_upload_bytes'],
                   elapsed_seconds=result['elapsed_seconds_before_summary_write'])
    for probe, values in (result.get('privacy') or {}).get('probes', {}).items():
        metrics.update({probe + '.' + name: value for name, value in values.items()
                        if name in ('mia_auc', 'mia_tpr_at_fpr_1pct')})
    return metrics


def summarize(records):
    # Aggregate only declared metrics; do not average arbitrary counters or nested paper results.
    output = {}
    for role in ('baseline', 'candidate'):
        values = [row[role]['metrics'] for row in records if row.get(role)]
        keys = sorted({key for value in values for key in value})
        output[role] = {key: statistics_for([value.get(key) for value in values]) for key in keys}
    pairs = [(row['baseline']['metrics'], row['candidate']['metrics']) for row in records if row.get('baseline')]
    keys = sorted({key for a, b in pairs for key in set(a) & set(b)})
    output['paired_candidate_minus_baseline'] = {
        key: statistics_for([b[key] - a[key] if isinstance(a[key], (int, float)) and
                             isinstance(b[key], (int, float)) else None for a, b in pairs])
        for key in keys}
    return output


def run_benchmark(config, output, *, smoke=False):
    compiled = compile_config(config)
    if not smoke:
        raise ValueError('Select --verify-smoke for synthetic CPU verification')
    report = inspect(config)
    experiment = Experiment(output, config)
    records = []
    try:
        write_json(experiment.path / 'preflight.json', report)
        write_json(experiment.path / 'resolved_plans.json', compiled)
        for plan in compiled['plans']:
            record = dict(seed=plan['seed'])
            for role in ('baseline', 'candidate'):
                resolved = plan[role]
                if resolved is None:
                    continue
                destination = experiment.path / ('seed_' + str(plan['seed'])) / role
                from src.runtime import run
                result = run(resolved, destination)
                values = feature_metrics(result)
                record[role] = dict(run_path=result['run_path'], metrics=values, raw_summary=result)
            if plan['baseline'] is not None:
                a, b = record['baseline']['raw_summary'], record['candidate']['raw_summary']
                if config['comparison'] == 'privacy':
                    from src.federation_contract import compare_engine_protocols
                    engine_comparison = compare_engine_protocols(a, b)
                    if a['protocol_hash'] != b['protocol_hash'] or a['mode'] != b['mode']:
                        raise ValueError('Privacy pair has different victim protocols')
                    record['comparison'] = dict(kind='privacy', protocol_hash=a['protocol_hash'],
                                                federated_engine_comparison=engine_comparison)
                else:
                    from benchmarks.compare import compare
                    record['comparison'] = compare(a, b, config['comparison'])
            records.append(record)
            write_json(experiment.path / 'seed_results.json', records)
        aggregate = summarize(records)
        with (experiment.path / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['task_type', 'task', 'method', 'group', 'metric', 'n', 'missing', 'mean', 'std'])
            writer.writeheader()
            for group, metrics in aggregate.items():
                for metric, values in metrics.items():
                    writer.writerow(dict(task_type=config['task_type'], task=config['task'], method=config['method']['name'],
                                         group=group, metric=metric, **values))
        summary = experiment.finish(dict(status='complete', task_type=config['task_type'], task=config['task'],
                     method=config['method']['name'], seeds=config['seeds'], backend=compiled['backend'],
                     protocol_sha256=compiled['protocol_sha256'], runs=records,
                     aggregate=aggregate, mode='synthetic_verification',
                     statistical_note='Sample standard deviation is undefined for one seed.'))
        print('Benchmark results: ' + str(experiment.path.resolve()), flush=True)
        return summary
    except Exception as exc:
        (experiment.path / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        experiment.finish(dict(status='failed', reason=str(exc), runs=records))
        raise
