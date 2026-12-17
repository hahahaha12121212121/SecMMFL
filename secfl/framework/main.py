"""SecMMFL command line for the feature benchmark."""
import argparse
import json
from pathlib import Path

from src.benchmark_entry import ROOT, catalog, inspect, read_json, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--list-benchmark', action='store_true', help='Show available tasks and methods')
    actions.add_argument('--validate-only', action='store_true', help='Check the protocol without running the model')
    actions.add_argument('--verify-smoke', action='store_true', help='Run the synthetic CPU example')
    parser.add_argument('--config', type=Path, help='JSON configuration relative to the framework or absolute')
    parser.add_argument('--output', type=Path, help='Parent directory for results')
    args = parser.parse_args()
    if args.output and not args.verify_smoke:
        parser.error('--output requires --verify-smoke')
    if args.list_benchmark:
        if args.config:
            parser.error('--list-benchmark does not take a configuration')
        print(json.dumps(catalog(), indent=2))
        return
    if not args.config:
        parser.error('Supply a JSON file with --config')
    try:
        config = read_json(ROOT / args.config)
        if args.validate_only:
            print(json.dumps(inspect(config), indent=2))
        else:
            run(config, args.output or ROOT / 'validation' / 'benchmark_runs', smoke=True)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
