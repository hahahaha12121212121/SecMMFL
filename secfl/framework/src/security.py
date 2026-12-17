"""Composable feature-model security pipeline with explicit execution stages."""
import inspect
import math
import time
import algorithms
import attacks
import defenses
from algorithms.base import validate_updates
from evaluators import privacy_probes
from src.lifecycle import HookContext
from src.registry import AGGREGATORS, ATTACKS, DEFENSES, PRIVACY_PROBES


def build_component(registry, spec, omit=()):
    if not isinstance(spec, dict) or not isinstance(spec.get('name'), str):
        raise ValueError(registry.kind + ' config requires a name')
    options = {k: v for k, v in spec.items() if k not in omit}
    # Reject ignored keyword arguments even for legacy **kwargs constructors.
    if options['name'] not in registry.items:
        return registry.build(**options)
    cls = registry.items[options['name']]
    signature = inspect.signature(cls)
    accepted = {k for k, p in signature.parameters.items()
                if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
    unknown = set(options) - {'name'} - accepted
    if unknown:
        raise ValueError('Unknown %s settings: %s' % (registry.kind, sorted(unknown)))
    return registry.build(**options)


class SecurityPipeline:
    """Attack hooks precede local defenses; server defenses precede aggregation."""
    def __init__(self, config, *, custom_local_update=False):
        self.reset_costs()
        attack_spec = config.get('attack', {'name': 'none', 'malicious_fraction': 0.0})
        fraction = attack_spec.get('malicious_fraction', 0.0)
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('malicious_fraction must be finite and in [0,1]')
        self.attack = build_component(ATTACKS, attack_spec, ('malicious_fraction',))
        self.attack_config = dict(attack_spec, malicious_fraction=fraction)
        defense_specs = config.get('defenses', [])
        probe_specs = config.get('privacy_probes',
                                 [{'name': 'negative_loss'}] if config.get('evaluate_mia', False) else [])
        self.defenses = self._components(DEFENSES, defense_specs)
        self.probes = self._components(PRIVACY_PROBES, probe_specs)
        aggregator_spec = dict(config.get('aggregator', {'name': 'fedavg'}))
        aggregation_defenses = [(name, defense) for name, defense in self.defenses
                                if getattr(defense, 'stages', ()) == ('aggregation',)]
        if len(aggregation_defenses) > 1:
            raise ValueError('Only one aggregation-stage defense is allowed')
        if aggregation_defenses:
            name, _ = aggregation_defenses[0]
            chosen = next(s for s in defense_specs if s['name'] == name)
            if aggregator_spec != {'name': 'fedavg'}:
                raise ValueError('Aggregation defense replaces default FedAvg; do not also select another aggregator')
            aggregator_spec = dict(chosen)
        self.aggregator_config = aggregator_spec
        self.aggregator = (aggregation_defenses[0][1] if aggregation_defenses
                           else build_component(AGGREGATORS, aggregator_spec))
        self.local_defenses = [d for _, d in self.defenses if getattr(d, 'stages', ()) != ('aggregation',)]
        for _, component in self.defenses:
            if not set(getattr(component, 'stages', ())) <= {'loss', 'gradient', 'upload', 'filter', 'aggregation'}:
                raise ValueError('Unknown defense execution stage')
        if custom_local_update:
            components = [self.attack] + self.local_defenses
            if any(set(getattr(c, 'stages', ())) & {'loss', 'gradient'} for c in components):
                raise ValueError('Custom protected local update cannot use generic loss/gradient hooks')

    @staticmethod
    def _components(registry, specs):
        if not isinstance(specs, list):
            raise ValueError(registry.kind + ' configs must be a list')
        built = [(s.get('name'), build_component(registry, s)) if isinstance(s, dict)
                 else (None, build_component(registry, s)) for s in specs]
        if len({name for name, _ in built}) != len(built):
            raise ValueError('Duplicate ' + registry.kind + ' names')
        return built

    def transform_loss(self, loss, model, batch, labels, context, malicious):
        if malicious:
            started = time.perf_counter()
            loss = self.attack.transform_loss(loss, model, batch, labels, context)
            self.attack_seconds += time.perf_counter() - started
        started = time.perf_counter()
        for defense in self.local_defenses:
            loss = defense.transform_loss(loss, model, batch, labels, context)
        self.defense_seconds += time.perf_counter() - started
        return loss

    def process_gradients(self, model, context, attack_generator, defense_generator, malicious):
        if malicious:
            started = time.perf_counter()
            self.attack.process_gradients(model, context, attack_generator)
            self.attack_seconds += time.perf_counter() - started
        started = time.perf_counter()
        for defense in self.local_defenses:
            defense.process_gradients(model, context, defense_generator)
        self.defense_seconds += time.perf_counter() - started

    def transform_message(self, update, global_state, context, malicious):
        if malicious:
            started = time.perf_counter()
            update = self.attack.transform_message(update, global_state, context)
            self.attack_seconds += time.perf_counter() - started
        started = time.perf_counter()
        for defense in self.local_defenses:
            update = defense.transform_message(update, global_state, context)
        self.defense_seconds += time.perf_counter() - started
        validate_updates([update])
        return update

    def aggregate(self, updates, global_state, round_id):
        context = HookContext(round_id)
        for defense in self.local_defenses:
            updates = defense.filter_updates(updates, global_state, context)
            validate_updates(updates)
        return self.aggregator.aggregate(updates)

    def reset_costs(self):
        self.attack_seconds = self.defense_seconds = 0.0

    def describe(self):
        return {'payload_type': 'model_state', 'modalities': ['image', 'text'],
                'attack': self.attack_config, 'aggregator': self.aggregator_config,
                'defenses': [{'name': n, 'stages': list(d.stages)} for n, d in self.defenses],
                'privacy_probes': [n for n, _ in self.probes],
                'visibility': 'local hooks: own batch/global model; server hooks: submitted messages/global model',
                'certified_epsilon': None}
