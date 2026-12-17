"""Standard-library-only preflight for the built-in feature security mechanisms."""
import math

ATTACK_SETTINGS = {
    'none': {},
    'sign_flip': {'scale': (0, None, False)},
    'feature_patch': {'target': (0, None, True), 'poison_rate': (0, 1, True),
                      'width': (1, None, True), 'value': (None, None, True), 'modality': 'modality'},
}
DEFENSE_SETTINGS = {
    'gradient_clip': {'max_norm': (0, None, False)},
    'gradient_noise': {'std': (0, None, True)},
    'update_clip': {'max_norm': (0, None, False)},
    'trimmed_mean': {'trim_ratio': (0, .5, True)},
}


def _spec(spec, supported, extra=()):
    if not isinstance(spec, dict) or spec.get('name') not in supported:
        raise ValueError('Unknown or malformed security component')
    rules = supported[spec['name']]
    if set(spec) - {'name'} - set(rules) - set(extra):
        raise ValueError('Unknown security component settings')
    for key, value in spec.items():
        if key not in rules:
            continue
        rule = rules[key]
        if rule == 'modality':
            if value not in ('image', 'text'):
                raise ValueError('Unsupported feature modality')
            continue
        low, high, inclusive = rule
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Invalid finite security parameter: ' + key)
        if low is not None and (value < low or (not inclusive and value == low)):
            raise ValueError('Security parameter below its bound: ' + key)
        if high is not None and (value > high or (key == 'trim_ratio' and value == high)):
            raise ValueError('Security parameter above its bound: ' + key)
        if key in ('target', 'width') and type(value) is not int:
            raise ValueError('Security parameter must be an integer: ' + key)


def validate_security(config, *, custom_local_update=False):
    if not isinstance(config, dict) or set(config) - {'attack', 'aggregator', 'defenses', 'privacy_probes'}:
        raise ValueError('Unknown security pipeline fields')
    attack = config.get('attack', {'name': 'none'})
    _spec(attack, ATTACK_SETTINGS, ('malicious_fraction',))
    fraction = attack.get('malicious_fraction', 0.0)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('Invalid malicious_fraction')
    aggregator = config.get('aggregator', {'name': 'fedavg'})
    _spec(aggregator, {'fedavg': {}, 'trimmed_mean': DEFENSE_SETTINGS['trimmed_mean']})
    specs = config.get('defenses', [])
    probes = config.get('privacy_probes', [])
    for group in (specs, probes):
        if not isinstance(group, list) or any(not isinstance(s, dict) for s in group):
            raise ValueError('Security component lists require objects')
        if len({s.get('name') for s in group}) != len(group):
            raise ValueError('Duplicate security components')
    for spec in specs:
        _spec(spec, DEFENSE_SETTINGS)
        if custom_local_update and spec['name'] in ('gradient_clip', 'gradient_noise'):
            raise ValueError('Custom protected local update cannot use generic loss/gradient hooks')
    if any(s['name'] == 'trimmed_mean' for s in specs) and aggregator != {'name': 'fedavg'}:
        raise ValueError('Aggregation defense replaces default FedAvg; select it once')
    for spec in probes:
        _spec(spec, {'negative_loss': {}})
