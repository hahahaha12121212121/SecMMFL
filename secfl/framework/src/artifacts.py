"""Common JSON, CSV, hashing and experiment directories, independent of task."""
import csv
import datetime
import hashlib
import json
import uuid
from pathlib import Path


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class CSVLog:
    def __init__(self, path):
        self.path, self.fields = Path(path), None

    def append(self, row):
        if self.fields is None:
            self.fields = list(row)
        if set(row) != set(self.fields):
            raise ValueError('CSV schema changed during a run')
        with self.path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)


class Experiment:
    """Unique directories and failure receipts shared by family verification runners."""
    def __init__(self, output, config):
        self.run_id = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        self.path = Path(output) / self.run_id
        self.path.mkdir(parents=True, exist_ok=False)
        write_json(self.path / 'config.json', config)
        self.finish({'status': 'running'})

    def finish(self, summary):
        summary = dict(summary, run_id=self.run_id, run_path=str(self.path.resolve()))
        write_json(self.path / 'summary.json', summary)
        return summary
