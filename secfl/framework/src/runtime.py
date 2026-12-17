import datetime
import hashlib
import inspect
import json
import platform
import time
import traceback
import uuid
from pathlib import Path
import numpy as np
import torch
from . import __version__
import algorithms
import attacks
import defenses
from algorithms.base import ClientUpdate
from .client import train_local
from .server import snapshot_state, aggregate_into
from .runtime_config import validate
from dataset.features import digest, file_digest, load_bundle, partition
from metrics import backdoor_metrics, classification, loss_fn, membership_roc, payload_bytes
from evaluators import predict
from .models import TwoTower
from .registry import AGGREGATORS, ATTACKS, DEFENSES
from .security import SecurityPipeline
from evaluators.privacy_probes import evaluate_probes
from .transport import TransportLedger
from .artifacts import write_json, CSVLog
from .federated import run_federated

ROOT = Path(__file__).resolve().parents[1]




def source_hashes():
    paths = {p for name in ('src','algorithms','attacks','defenses','dataset','evaluators','metrics','benchmarks')
             for p in (ROOT / name).rglob('*.py')}
    paths.add(ROOT / 'main.py')
    paths.update(p for p in (ROOT / 'benchmarks/catalog.json',) if p.is_file())
    from .registry import PRIVACY_PROBES
    for registry in (AGGREGATORS, ATTACKS, DEFENSES, PRIVACY_PROBES):
        for implementation in registry.items.values():
            source = inspect.getsourcefile(implementation)
            if source:
                paths.add(Path(source).resolve())
    result = {}
    for path in sorted(paths):
        try:
            name = str(path.relative_to(ROOT))
        except ValueError:
            name = str(path)
        result[name] = file_digest(path)
    return result


def prepare(config):
    validate(config)
    bundle = load_bundle(config['dataset'], config['seed'])
    if config['attack']['name'] == 'feature_patch':
        if bundle.multilabel or not 0 <= config['attack']['target'] < bundle.classes:
            raise ValueError('Feature backdoor requires a valid single-label target')
        mod = config['attack'].get('modality', 'image')
        if config['attack'].get('width', 2) > bundle.splits['train'][0][mod].shape[1]:
            raise ValueError('Trigger width exceeds feature dimension')
    clients = partition(bundle.splits['train'][1], config['clients'],
                        config['partition']['kind'], config['partition'].get('alpha', .5), config['seed'], bundle.groups['train'])
    rng = np.random.RandomState(config['seed'] + 1)
    schedule = [rng.choice(config['clients'], config['clients_per_round'], replace=False).tolist()
                for _ in range(config['rounds'])]
    manifest = {'sample_ids': bundle.ids, 'entity_ids': bundle.groups,
                'client_train_indices': clients, 'round_clients': schedule,
                'empty_client_policy': 'move final entity from largest client, deterministic'}
    manifest['sha256'] = digest(manifest)
    return bundle, clients, schedule, manifest




def run(config, output):
    start = time.perf_counter()
    validate(config)
    torch.set_num_threads(config['threads'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    run_id = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    destination = Path(output) / run_id
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / 'config.json', config)
    schema_path = ROOT / 'schemas' / 'metric_schema.json'
    write_json(destination / 'metric_schema.json', json.loads(schema_path.read_text(encoding='utf8')))
    environment = {'python': platform.python_version(), 'torch': torch.__version__,
                   'numpy': np.__version__, 'platform': platform.platform(),
                   'device': 'cpu', 'library_threads': torch.get_num_threads(),
                   'package_version': __version__, 'source_hashes': source_hashes(),
                   'metric_schema_sha256': file_digest(schema_path)}
    write_json(destination / 'environment.json', environment)
    write_json(destination / 'summary.json', {'status': 'running', 'run_id': run_id})
    rounds, client_log = CSVLog(destination / 'round_results.csv'), CSVLog(destination / 'client_results.csv')
    try:
        bundle, clients, schedule, manifest = prepare(config)
        write_json(destination / 'split_manifest.json', manifest)
        write_json(destination / 'dataset_provenance.json', bundle.provenance)
        x, _ = bundle.splits['train']
        model_args = dict(image_dim=x['image'].shape[1], text_dim=x['text'].shape[1],
                          hidden=config['hidden'], classes=bundle.classes)
        server, worker = TwoTower(**model_args), TwoTower(**model_args)
        initial = hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in server.state_dict().values())).hexdigest()
        comparison = {k: v for k, v in config.items() if k not in
                      ('aggregator', 'attack', 'defenses', 'privacy_probes', 'save_checkpoint', 'evaluate_mia')}
        protocol_hash = digest({'training': comparison, 'data': bundle.provenance,
                                'split': manifest['sha256'], 'initial_state': initial,
                                'sources': environment['source_hashes']})
        nmal = int(config['clients'] * config['attack']['malicious_fraction'])
        malicious_ids = sorted(np.random.RandomState(config['seed'] + 2).choice(config['clients'], nmal, replace=False).tolist())
        write_json(destination / 'threat_manifest.json', {
            'attack': config['attack'], 'malicious_client_ids': malicious_ids,
            'actual_malicious_fraction': nmal / config['clients'],
            'visibility': 'client local train data and received global state',
            'evaluator_only': 'test labels; membership labels; attacker IDs for auditing',
            'aggregator_receives': 'client ID, sample count, model state; no attacker truth',
        })
        security = SecurityPipeline(config)
        aggregator, attack = security.aggregator, security.attack
        write_json(destination / 'security_protocol.json', security.describe())
        transport = TransportLedger()
        logical_upload, logical_download, total_client, total_attack, total_server = 0, 0, 0., 0., 0.
        total_attacker_client = 0.
        total_defense = 0.
        total_eval, total_write, total_steps = 0., 0., 0
        setup_seconds = time.perf_counter() - start
        last = None
        round_start, global_state, rows, server_seconds = None, None, None, None
        download_bytes = {}

        def begin_round(round_context):
            nonlocal round_start, global_state, rows
            round_start = time.perf_counter()
            global_state = snapshot_state(server)
            rows = []
            download_bytes.clear()

        def broadcast(client_context, phase_context):
            cid, round_id = client_context.client_id, client_context.round_id
            download_bytes[cid] = transport.send(global_state, 'download', 'model_state', round_id, cid)

        def local_update(client_context, phase_context):
            cid, round_id = client_context.client_id, client_context.round_id
            update, costs = train_local(worker, global_state, bundle.splits['train'], clients[cid],
                                       config, attack, cid in malicious_ids, round_id, cid, security)
            up = transport.send(update.state, 'upload', 'model_state', round_id, cid)
            rows.append(dict(run_id=run_id, round=round_id, client_id=cid, status='complete',
                             num_samples=len(clients[cid]), malicious=cid in malicious_ids,
                             upload_bytes=up, download_bytes=download_bytes[cid], **costs))
            return update

        def aggregate(phase_context, updates):
            nonlocal server_seconds
            server_seconds = aggregate_into(server, aggregator, updates, security, phase_context.round_id)
            return server_seconds

        def end_round(round_context):
            nonlocal logical_upload, logical_download, total_client, total_attack, total_defense
            nonlocal total_attacker_client, total_steps, total_server, total_eval, total_write, last
            round_id, selected = round_context.round_id, round_context.client_ids
            t = time.perf_counter()
            clean_logits = predict(server, bundle.splits['val'])
            evaluation = classification(clean_logits, bundle.splits['val'][1])
            backdoor = {'backdoor_asr': None, 'backdoor_asr_denominator': None,
                        'backdoor_asr_clean_correct': None, 'backdoor_asr_clean_correct_denominator': None}
            if config['attack']['name'] == 'feature_patch':
                triggered = (attack.trigger(bundle.splits['val'][0]), bundle.splits['val'][1])
                backdoor = backdoor_metrics(clean_logits, predict(server, triggered), triggered[1], attack.target)
            eval_seconds = time.perf_counter() - t
            up, down = sum(r['upload_bytes'] for r in rows), sum(r['download_bytes'] for r in rows)
            logical_upload += up
            logical_download += down
            client_seconds = sum(r['client_seconds'] for r in rows)
            attack_seconds = sum(r['attack_seconds'] for r in rows)
            defense_seconds = sum(r['defense_seconds'] for r in rows)
            attacker_client_seconds = sum(r['client_seconds'] for r in rows if r['malicious'])
            steps = sum(r['optimizer_steps'] for r in rows)
            total_client += client_seconds
            total_attack += attack_seconds
            total_defense += defense_seconds
            total_attacker_client += attacker_client_seconds
            total_steps += steps
            total_server += server_seconds
            total_eval += eval_seconds
            last = dict(run_id=run_id, round=round_id, status='complete', split='val',
                        aggregator=security.aggregator_config['name'], attack=config['attack']['name'],
                        **evaluation, **backdoor,
                        selected_clients=len(selected), selected_malicious_clients=sum(c in malicious_ids for c in selected),
                        client_seconds=client_seconds, client_train_seconds=sum(r['client_train_seconds'] for r in rows),
                        defense_seconds=defense_seconds,
                        attack_seconds=attack_seconds, server_aggregation_seconds=server_seconds,
                        attacker_client_seconds=attacker_client_seconds,
                        evaluation_seconds=eval_seconds, round_seconds=time.perf_counter()-round_start,
                        optimizer_steps=steps, upload_bytes=up, download_bytes=down,
                        upload_mb=up/1e6, download_mb=down/1e6,
                        client_train_flops=None, attack_flops=None, server_flops=None,
                        gpu_peak_allocated_bytes=None, gpu_peak_reserved_bytes=None,
                        wire_upload_bytes=None, wire_download_bytes=None)
            t = time.perf_counter()
            for row in rows:
                client_log.append(row)
            rounds.append(last)
            total_write += time.perf_counter() - t
            print('round=%d accuracy=%s macro_f1=%.4f upload_mb=%.4f attack_seconds=%.6f' %
                  (round_id, evaluation['accuracy'], evaluation['macro_f1'], up/1e6, attack_seconds), flush=True)
        # prepare() already owns the legacy NumPy schedule. The shared engine
        # consumes that frozen plan without selecting clients or reseeding again.
        engine_report = run_federated(rounds=config['rounds'], client_count=config['clients'],
            select_clients=lambda rid: schedule[rid - 1], begin_round=begin_round,
            broadcast=broadcast, local_update=local_update, aggregate=aggregate,
            end_round=end_round, report_path=destination / 'engine_protocol.json')
        validation_final = dict(last)
        t = time.perf_counter()
        test_logits = predict(server, bundle.splits['test'])
        final_metrics = classification(test_logits, bundle.splits['test'][1])
        final_backdoor = dict(backdoor_asr=None, backdoor_asr_denominator=None,
                             backdoor_asr_clean_correct=None, backdoor_asr_clean_correct_denominator=None)
        if config['attack']['name'] == 'feature_patch':
            test_triggered = (attack.trigger(bundle.splits['test'][0]), bundle.splits['test'][1])
            final_backdoor = backdoor_metrics(test_logits, predict(server, test_triggered), test_triggered[1], attack.target)
        last = dict(last, split='test', **final_metrics, **final_backdoor)
        privacy = evaluate_probes(security.probes, lambda role:
                                 (test_logits if role == 'test' else predict(server, bundle.splits[role]),
                                  bundle.splits[role][1]))
        total_eval += time.perf_counter() - t
        write_json(destination / 'test_results.json', dict(split='test', **final_metrics, **final_backdoor))
        write_json(destination / 'privacy_results.json', privacy)
        write_json(destination / 'message_ledger.json', transport.events)
        if config['save_checkpoint']:
            torch.save({'model_state': server.state_dict(), 'model_args': model_args,
                        'round': config['rounds'], 'protocol_hash': protocol_hash}, destination / 'final.pt')
        summary = {'status': 'complete', 'run_id': run_id, 'run_path': str(destination.resolve()),
                   'federated_engine': {'engine': engine_report['engine'], 'reports': [engine_report]},
                   'mode': 'synthetic_smoke' if config['dataset']['kind'] == 'synthetic' else 'feature_baseline',
                   'paper_reproduction': False, 'protocol_hash': protocol_hash, 'initial_model_hash': initial,
                   'split_hash': manifest['sha256'], 'aggregator': security.aggregator_config['name'],
                   'aggregator_config': security.aggregator_config,
                   'defense_config': config.get('defenses', []),
                   'privacy_probe_config': config.get('privacy_probes', [{'name': 'negative_loss'}] if config['evaluate_mia'] else []),
                   'validation_final': validation_final, 'evaluation_policy': 'validation_per_round_test_after_training',
                   'attack': config['attack']['name'], 'attack_config': config['attack'], 'final': last,
                   'privacy': privacy, 'logical_upload_bytes': logical_upload,
                   'logical_download_bytes': logical_download, 'client_seconds': total_client,
                   'attack_seconds': total_attack, 'server_aggregation_seconds': total_server,
                   'defense_seconds': total_defense,
                   'attacker_client_seconds': total_attacker_client,
                   'evaluation_seconds': total_eval, 'round_csv_write_seconds': total_write,
                   'setup_seconds': setup_seconds, 'optimizer_steps': total_steps,
                   'elapsed_seconds_before_summary_write': time.perf_counter()-start,
                   'missing_measurements': {'flops': 'not instrumented; seconds/steps measured',
                                            'wire_bytes': 'in-process logical simulation only',
                                            'gpu_memory': 'CPU run', 'epsilon': 'no certified DP method in the feature pipeline'}}
        write_json(destination / 'summary.json', summary)
        print('Results: ' + str(destination.resolve()))
        return summary
    except Exception as e:
        (destination / 'failure.txt').write_text(traceback.format_exc())
        write_json(destination / 'summary.json', {'status': 'failed', 'run_id': run_id,
                   'reason': str(e), 'elapsed_seconds_before_summary_write': time.perf_counter()-start})
        raise
