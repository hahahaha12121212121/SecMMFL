"""Config-selected task/method dispatch; preflight imports only the standard library."""
import copy
import json
import math
from pathlib import Path

from src.artifacts import file_sha256
from src.security_config import validate_security

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'secfl.benchmark.v1'
PROTOCOL_VERSION = 'secfl.benchmark_protocol.v1'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def catalog():
    document = read_json(ROOT / 'benchmarks/catalog.json')
    entries = copy.deepcopy(document['methods'])
    names = [entry['name'] for entry in entries]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate benchmark method names')
    for entry in entries:
        if entry['backend'] != 'feature':
            raise ValueError('Only the feature backend is available')
        entry['training_engine'] = 'secfl.federated.v1'
    return dict(schema_version=VERSION, tasks=document['tasks'], methods=entries,
                benchmark_training_engine='secfl.federated.v1',
                paired_comparison_backends=['feature'])


def method_spec(spec, task_type, task):
    if (not isinstance(spec, dict) or set(spec) - {'name', 'params', 'model'} or
            not isinstance(spec.get('params', {}), dict) or
            not isinstance(spec.get('model', {}), dict)):
        raise ValueError('method/baseline requires name, optional params and model objects')
    entry = next((m for m in catalog()['methods'] if m['name'] == spec.get('name')), None)
    if entry is None:
        raise ValueError('Unknown benchmark method: ' + str(spec.get('name')))
    if task not in entry['tasks'] or task_type not in entry['task_types']:
        raise ValueError('Method does not support the selected task_type/task: ' + entry['name'])
    return entry


def _positive(value, name, integer=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value <= 0 or (integer and type(value) is not int)):
        raise ValueError(name + ' must be positive' + (' integer' if integer else ''))


def validate_feature(config):
    required = {'seed', 'device', 'threads', 'rounds', 'clients', 'clients_per_round',
                'local_epochs', 'batch_size', 'lr', 'hidden', 'dataset', 'partition',
                'aggregator', 'attack', 'save_checkpoint', 'evaluate_mia'}
    if required - set(config) or set(config) - required - {'defenses', 'privacy_probes'}:
        raise ValueError('Incomplete or unknown feature protocol fields')
    if config['device'] != 'cpu' or type(config['threads']) is not int or not 1 <= config['threads'] <= 2:
        raise ValueError('Feature runner requires CPU and 1-2 threads')
    for key in ('rounds', 'clients', 'clients_per_round', 'local_epochs', 'batch_size', 'hidden'):
        _positive(config[key], key, integer=True)
    _positive(config['lr'], 'lr')
    if config['clients_per_round'] > config['clients']:
        raise ValueError('clients_per_round exceeds clients')
    if any(type(config[k]) is not bool for k in ('save_checkpoint', 'evaluate_mia')):
        raise ValueError('Checkpoint/evaluation flags must be boolean')
    d, p = config['dataset'], config['partition']
    if not isinstance(d, dict) or d.get('kind') not in ('synthetic', 'npz'):
        raise ValueError('Feature dataset must be synthetic or npz')
    _positive(d.get('classes'), 'dataset.classes', integer=True)
    expected = ({'kind', 'classes', 'image_dim', 'text_dim', 'train_size', 'val_size', 'test_size'}
                if d['kind'] == 'synthetic' else {'kind', 'classes', 'path', 'metadata_path'})
    if set(d) != expected:
        raise ValueError('Incomplete or unknown feature dataset fields')
    if d['kind'] == 'synthetic':
        for key in expected - {'kind', 'classes'}:
            _positive(d[key], 'dataset.' + key, integer=True)
    else:
        for key in ('path', 'metadata_path'):
            if not isinstance(d[key], str) or not d[key].strip():
                raise ValueError('Dataset paths must be nonempty strings')
    if not isinstance(p, dict) or set(p) != {'kind', 'alpha'} or p['kind'] not in ('iid', 'dirichlet'):
        raise ValueError('Invalid partition protocol')
    _positive(p['alpha'], 'partition.alpha')
    validate_security({k: config[k] for k in ('attack', 'aggregator', 'defenses', 'privacy_probes') if k in config})


def _compile_method(spec, entry, protocol, security, seed):
    backend = protocol['backend']
    if backend != entry['backend']:
        raise ValueError('Method/protocol backend mismatch; no baseline substitution')
    resolved = copy.deepcopy(protocol['config'])
    if 'seed' in resolved:
        raise ValueError('Put seeds in the benchmark config, not the common protocol')
    resolved['seed'] = seed
    if backend == 'feature':
        if spec.get('model'):
            raise ValueError('Feature model settings belong in the common protocol')
        if {'attack', 'aggregator', 'defenses', 'privacy_probes'} & set(resolved):
            raise ValueError('Put security components in the experiment, not the common protocol')
        resolved.update(attack={'name': 'none', 'malicious_fraction': 0.0},
                        aggregator={'name': 'fedavg'}, defenses=[], privacy_probes=[])
        resolved.update(copy.deepcopy(security))
        component = entry['component']
        if 'name' in spec.get('params', {}):
            raise ValueError('Method params cannot override name')
        selected = dict(name=entry['name'], **spec.get('params', {}))
        if component == 'attack':
            if entry['name'] != 'none' and 'malicious_fraction' not in selected:
                raise ValueError('Attack params must declare malicious_fraction')
            if security.get('attack'):
                raise ValueError('Attack selected twice: method and security.attack')
            resolved['attack'] = selected
            resolved['attack'].setdefault('malicious_fraction', 0.0)
        elif component == 'defense':
            resolved['defenses'].append(selected)
        elif component == 'probe':
            resolved['privacy_probes'].append(selected)
        elif component == 'baseline':
            if spec.get('params'):
                raise ValueError('Clean baseline has no method params')
        validate_feature(resolved)
        for key in ('path', 'metadata_path'):
            if key in resolved['dataset']:
                value = Path(resolved['dataset'][key])
                resolved['dataset'][key] = str(value if value.is_absolute() else ROOT / value)
    else:
        raise ValueError('Unsupported protocol backend')
    return resolved


def compile_config(config):
    required = {'schema_version', 'task_type', 'task', 'method', 'protocol', 'seeds'}
    if (not isinstance(config, dict) or required - set(config) or
            set(config) - required - {'security', 'baseline', 'comparison'} or
            config.get('schema_version') != VERSION):
        raise ValueError('Invalid benchmark config fields/schema_version')
    tasks = catalog()['tasks']
    if (not isinstance(config['task'], str) or not isinstance(config['task_type'], str) or
            config['task'] not in tasks or config['task_type'] not in tasks[config['task']]):
        raise ValueError('Unknown or incompatible task_type/task')
    entry = method_spec(config['method'], config['task_type'], config['task'])
    seeds = config['seeds']
    if (not isinstance(seeds, list) or not seeds or
            any(type(s) is not int or not 0 <= s < 2**32 - 100000 for s in seeds) or
            len(seeds) != len(set(seeds))):
        raise ValueError('seeds must be distinct nonnegative integers in the supported range')
    if not isinstance(config['protocol'], str) or not config['protocol'].strip():
        raise ValueError('protocol must be a JSON path')
    path = Path(config['protocol'])
    path = path if path.is_absolute() else ROOT / path
    protocol = read_json(path)
    if (set(protocol) != {'schema_version', 'backend', 'config'} or
            protocol['schema_version'] != PROTOCOL_VERSION or not isinstance(protocol['config'], dict)):
        raise ValueError('Invalid benchmark common protocol')
    security = config.get('security', {})
    validate_security(security)
    baseline = config.get('baseline')
    kind = config.get('comparison')
    if (baseline is None) != (kind is None):
        raise ValueError('Specify baseline and comparison together')
    base_entry = None
    if baseline is not None:
        base_entry = method_spec(baseline, config['task_type'], config['task'])
        if kind not in ('attack', 'defense', 'privacy'):
            raise ValueError('comparison must be attack, defense or privacy')
        if kind == 'attack' and (entry['component'] != 'attack' or base_entry['name'] != 'none'):
            raise ValueError('Attack comparison requires clean none baseline and attack candidate')
        if kind == 'defense' and (entry['component'] != 'defense' or base_entry['name'] != 'none'):
            raise ValueError('Defense comparison requires none baseline under the same threat and a defense candidate')
        if kind == 'privacy' and (entry['component'] != 'probe' or base_entry['component'] != 'probe'):
            raise ValueError('Privacy comparison requires two probes; training must stay identical')
    plans = []
    for seed in seeds:
        candidate = _compile_method(config['method'], entry, protocol, security, seed)
        base = _compile_method(baseline, base_entry, protocol, security, seed) if baseline else None
        if base is not None:
            # These are protocol checks before either run is allowed to start.
            common = {'seed', 'device', 'threads', 'rounds', 'clients', 'clients_per_round',
                      'local_epochs', 'batch_size', 'lr', 'hidden', 'dataset', 'partition',
                      'save_checkpoint', 'evaluate_mia'}
            if any(base[k] != candidate[k] for k in common):
                raise ValueError('Paired runs must share the complete common protocol')
            if kind == 'attack' and any(base[k] != candidate[k] for k in ('aggregator', 'defenses', 'privacy_probes')):
                raise ValueError('Attack pair must use identical defenses and evaluation')
            if kind == 'defense' and any(base[k] != candidate[k] for k in ('attack', 'privacy_probes')):
                raise ValueError('Defense pair must use identical attack budget and evaluation')
            if kind == 'privacy' and any(base[k] != candidate[k] for k in ('attack', 'aggregator', 'defenses')):
                raise ValueError('Privacy pair must use identical training/security')
        plans.append(dict(seed=seed, candidate=candidate, baseline=base))
    return dict(backend=entry['backend'], method=entry, plans=plans,
                protocol_path=str(path.resolve()), protocol_sha256=file_sha256(path))


def inspect(config):
    """Validate and report the bounded synthetic run without loading PyTorch."""
    compiled = compile_config(config)
    if len(compiled['plans']) > 3:
        raise ValueError('The synthetic check accepts at most three seeds')
    for plan in compiled['plans']:
        c = plan['candidate']
        d = c['dataset']
        if (d['kind'] != 'synthetic' or c['rounds'] > 3 or c['clients'] > 5 or
                c['local_epochs'] > 1 or sum(d[k] for k in ('train_size', 'val_size', 'test_size')) > 1000):
            raise ValueError('Use a bounded synthetic CPU protocol for verification')
    return dict(schema_version=VERSION, config_valid=True, training_started=False,
                task=config['task'], method=config['method']['name'], seeds=config['seeds'],
                run_count=len(compiled['plans']) * (2 if config.get('baseline') else 1),
                protocol_sha256=compiled['protocol_sha256'], mode='synthetic_verification')


def run(config, output, *, smoke=False):
    from benchmarks.runner import run_benchmark
    return run_benchmark(config, output, smoke=smoke)
