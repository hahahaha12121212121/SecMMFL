import algorithms
import attacks
import defenses
from .registry import AGGREGATORS, ATTACKS

def validate(config):
    required = {'seed', 'device', 'threads', 'rounds', 'clients', 'clients_per_round',
                'local_epochs', 'batch_size', 'lr', 'hidden', 'dataset', 'partition',
                'aggregator', 'attack', 'save_checkpoint', 'evaluate_mia'}
    optional = {'defenses', 'privacy_probes'}
    if required - set(config) or set(config) - required - optional:
        raise ValueError('Config missing=%s unknown=%s' % (required - set(config), set(config) - required - optional))
    if config['device'] != 'cpu':
        raise ValueError('Use the CPU device for feature experiments.')
    if not 1 <= config['threads'] <= 2:
        raise ValueError('CPU smoke runs use 1-2 library threads')
    for key in ('rounds', 'clients', 'clients_per_round', 'local_epochs', 'batch_size', 'hidden'):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    if config['clients_per_round'] > config['clients'] or config['lr'] <= 0:
        raise ValueError('Invalid selection count or learning rate')
    attack = config['attack']
    if not 0 <= attack['malicious_fraction'] <= 1:
        raise ValueError('malicious_fraction out of range')
    from .security import SecurityPipeline
    SecurityPipeline(config)
