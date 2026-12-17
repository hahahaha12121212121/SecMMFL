class Registry:
    def __init__(self, kind):
        self.kind, self.items = kind, {}

    def register(self, name):
        def decorator(cls):
            if name in self.items:
                raise ValueError('Duplicate %s: %s' % (self.kind, name))
            self.items[name] = cls
            return cls
        return decorator

    def build(self, name, **kwargs):
        if name not in self.items:
            raise ValueError('Unknown or unimplemented %s %r. Available: %s' %
                             (self.kind, name, ', '.join(sorted(self.items))))
        return self.items[name](**kwargs)


AGGREGATORS = Registry('aggregator')
ATTACKS = Registry('attack')
DEFENSES = Registry('defense')
PRIVACY_PROBES = Registry('privacy probe')
