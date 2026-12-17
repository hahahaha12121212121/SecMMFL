"""Paired classification features: explicit train/val/test, never retrieval roles.

No downloads, label-derived text, or automatic train/test mixing. Real NPZ
features require provenance; validation does not certify that provenance.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch


@dataclass
class Bundle:
    """CPU splits of ({image: N x D, text: N x D}, y), with IDs and provenance."""
    splits: dict
    ids: dict
    groups: dict
    provenance: dict
    classes: int
    multilabel: bool


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(name + ' must be a positive integer')


def _seed(seed):
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or
            not 0 <= seed < 2**32):
        raise ValueError('seed must be an integer in [0, 2**32)')


def _identities(values, count, name):
    if values.ndim != 1 or len(values) != count or values.dtype.kind not in ('U', 'S'):
        raise ValueError(name + ' must be an aligned string vector')
    result = values.astype(str).tolist()
    if any(not value.strip() for value in result):
        raise ValueError(name + ' must not contain empty identities')
    return result


def _real_array(values, name, allow_bool=False):
    kinds = ('i', 'u', 'f', 'b') if allow_bool else ('i', 'u', 'f')
    if values.dtype.kind not in kinds or not np.isfinite(values).all():
        raise ValueError(name + ' must contain finite real numbers')


def load_bundle(config, seed):
    """Load synthetic or audited NPZ classification features on CPU.

    NPZ keys are image/text/y/ids/groups suffixed by train, val and test.
    Targets and identities are checked before dtype conversion, so conversion
    cannot hide fractional targets, malformed IDs or non-binary labels.
    """
    if not isinstance(config, dict) or config.get('kind') not in ('synthetic', 'npz'):
        raise ValueError('Unsupported dataset kind')
    required = {'kind', 'classes'} | ({'image_dim', 'text_dim', 'train_size', 'val_size', 'test_size'}
                                     if config['kind'] == 'synthetic' else {'path', 'metadata_path'})
    if set(config) != required:
        raise ValueError('Dataset config missing=%s unknown=%s' % (sorted(required - set(config)),
                                                                 sorted(set(config) - required)))
    _positive_integer(config['classes'], 'classes')
    _seed(seed)
    splits, ids, groups = {}, {}, {}
    if config['kind'] == 'synthetic':
        for key in ('image_dim', 'text_dim', 'train_size', 'val_size', 'test_size'):
            _positive_integer(config[key], key)
        rng = np.random.RandomState(seed)
        classes = config['classes']
        dims = [config['image_dim'], config['text_dim']]
        centers = [rng.normal(size=(classes, d)).astype('float32') for d in dims]
        for name, n in [('train', config['train_size']), ('val', config['val_size']), ('test', config['test_size'])]:
            labels = np.arange(n) % classes
            rng.shuffle(labels)
            x = {m: torch.from_numpy(c[labels] + rng.normal(scale=0.7, size=(n, d)).astype('float32'))
                 for m, c, d in zip(('image', 'text'), centers, dims)}
            splits[name] = (x, torch.as_tensor(labels, dtype=torch.long))
            ids[name] = ['%s-%d' % (name, i) for i in range(n)]
            groups[name] = ids[name]
        provenance = {'kind': 'synthetic', 'feature_mode': 'synthetic_features',
                      'data_hash': digest({'config': config, 'seed': seed}), 'scientific_result': False}
    elif config['kind'] == 'npz':
        path = Path(config['path'])
        meta_path = Path(config['metadata_path'])
        provenance = json.loads(meta_path.read_text())
        if not isinstance(provenance, dict):
            raise ValueError('Dataset metadata must be a JSON object')
        for key in ('dataset_name', 'feature_mode', 'preprocessing', 'encoder_id', 'text_source', 'split_source'):
            if not isinstance(provenance.get(key), str) or not provenance[key].strip():
                raise ValueError('Dataset metadata missing: ' + key)
            if 'REPLACE' in str(provenance[key]):
                raise ValueError('Unfilled dataset metadata template: ' + key)
        if provenance['feature_mode'] != 'precomputed_features':
            raise ValueError('v0.1 NPZ adapter supports precomputed_features only')
        if provenance['text_source'].strip().lower() in ('labels', 'groundtruth', 'class_template'):
            raise ValueError('Paired feature track forbids label-derived text')
        with np.load(path, allow_pickle=False) as data:
            required_keys = {prefix + '_' + split for prefix in ('image', 'text', 'y', 'ids', 'groups')
                             for split in ('train', 'val', 'test')}
            if required_keys - set(data.files):
                raise ValueError('NPZ missing arrays: %s' % sorted(required_keys - set(data.files)))
            for name in ('train', 'val', 'test'):
                x = {}
                for modality in ('image', 'text'):
                    values = np.array(data[modality + '_' + name])
                    _real_array(values, modality + '_' + name)
                    x[modality] = torch.from_numpy(values.astype(np.float32))
                raw_y = np.array(data['y_' + name])
                _real_array(raw_y, 'y_' + name, allow_bool=True)
                if raw_y.ndim not in (1, 2) or len(raw_y) == 0:
                    raise ValueError('Targets must be nonempty N or N x classes arrays')
                if raw_y.ndim == 1 and not np.equal(raw_y, np.floor(raw_y)).all():
                    raise ValueError('Single-label targets must be finite integers')
                if raw_y.ndim == 1 and (raw_y.min() < 0 or raw_y.max() >= config['classes']):
                    raise ValueError('Class labels out of range')
                if raw_y.ndim == 2 and (raw_y.shape[1] != config['classes'] or
                                       not ((raw_y == 0) | (raw_y == 1)).all()):
                    raise ValueError('Multi-label y must be a binary N x classes matrix')
                y = torch.from_numpy(raw_y.astype(np.float32 if raw_y.ndim == 2 else np.int64))
                splits[name] = (x, y)
                ids[name] = _identities(data['ids_' + name], len(y), 'ids_' + name)
                groups[name] = _identities(data['groups_' + name], len(y), 'groups_' + name)
        classes = config['classes']
        provenance.update(data_hash=file_digest(path), metadata_hash=file_digest(meta_path), scientific_result=False)
    else:
        raise ValueError('Unsupported dataset kind')
    multi = splits['train'][1].ndim == 2
    for name, (x, y) in splits.items():
        if len(y) == 0 or len(ids[name]) != len(y) or len(groups[name]) != len(y):
            raise ValueError('Empty or unaligned split')
        if len(set(ids[name])) != len(ids[name]):
            raise ValueError('Duplicate sample IDs within split')
        if y.ndim != (2 if multi else 1):
            raise ValueError('Inconsistent label dimensionality')
        if multi and (y.shape[1] != classes or not torch.all((y == 0) | (y == 1))):
            raise ValueError('Multi-label y must be a binary N x classes matrix')
        if not multi and (y.min() < 0 or y.max() >= classes):
            raise ValueError('Class labels out of range')
        for modality, values in x.items():
            if values.ndim != 2 or values.shape[1] == 0 or len(values) != len(y) or not torch.isfinite(values).all():
                raise ValueError('Expected finite paired N x D features')
            if values.shape[1] != splits['train'][0][modality].shape[1]:
                raise ValueError('Feature dimensions differ across splits')
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if set(ids[a]) & set(ids[b]) or set(groups[a]) & set(groups[b]):
            raise ValueError('Sample/entity leakage between %s and %s' % (a, b))
    return Bundle(splits, ids, groups, provenance, classes, multi)


def partition(labels, clients, kind, alpha, seed, groups=None):
    """Deterministic IID/Dirichlet client indices; grouped entities stay whole.

    Dirichlet supports single-label targets only. Empty clients are repaired
    by moving one final sample/entity from the largest client, as before.
    """
    _positive_integer(clients, 'clients')
    _seed(seed)
    if (not isinstance(labels, torch.Tensor) or labels.device.type != 'cpu' or
            labels.ndim not in (1, 2) or len(labels) == 0 or labels.is_complex() or
            not torch.isfinite(labels).all()):
        raise ValueError('partition expects nonempty finite CPU label tensors')
    if labels.ndim == 1 and (torch.any(labels < 0) or
                             (labels.is_floating_point() and torch.any(labels != labels.floor()))):
        raise ValueError('Single-label targets must be nonnegative integers')
    if labels.ndim == 2 and (labels.shape[1] == 0 or not torch.all((labels == 0) | (labels == 1))):
        raise ValueError('Multi-label y must be a binary N x classes matrix')
    if kind not in ('iid', 'dirichlet'):
        raise ValueError('Unknown partition kind')
    if kind == 'dirichlet' and (labels.ndim != 1 or isinstance(alpha, (bool, np.bool_)) or
                               not isinstance(alpha, (int, float, np.integer, np.floating)) or
                               not np.isfinite(alpha) or alpha <= 0):
        raise ValueError('Dirichlet v0.1 requires single-label data and finite alpha > 0')
    if groups is not None:
        groups = _identities(np.asarray(groups), len(labels), 'groups')
    rng = np.random.RandomState(seed)
    if groups is not None and len(set(groups)) < len(groups):
        grouped = {}
        for i, group in enumerate(groups):
            grouped.setdefault(group, []).append(i)
        units = list(grouped.values())
        for values in units:
            if not all(torch.equal(labels[values[0]], labels[j]) for j in values):
                raise ValueError('Entity has inconsistent labels; define a task-specific grouping rule')
        unit_clients = partition(labels[[u[0] for u in units]], clients, kind, alpha, seed)
        return [[i for unit in selected for i in units[unit]] for selected in unit_clients]
    if clients > len(labels) or clients < 1:
        raise ValueError('Need at least one sample per client')
    if kind == 'iid':
        result = [x.tolist() for x in np.array_split(rng.permutation(len(labels)), clients)]
    elif kind == 'dirichlet':
        if labels.ndim != 1 or alpha <= 0:
            raise ValueError('Dirichlet v0.1 requires single-label data and alpha > 0')
        result = [[] for _ in range(clients)]
        for c in np.unique(labels.numpy()):
            indices = np.flatnonzero(labels.numpy() == c)
            rng.shuffle(indices)
            counts = rng.multinomial(len(indices), rng.dirichlet([alpha] * clients))
            for dest, values in zip(result, np.split(indices, np.cumsum(counts)[:-1])):
                dest.extend(values.tolist())
        # Explicit deterministic empty-client repair, frozen in the saved manifest.
        for dest in result:
            if not dest:
                donor = max(result, key=len)
                dest.append(donor.pop())
    else:
        raise ValueError('Unknown partition kind')
    return result
