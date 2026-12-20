"""Reassemble large map data at build time and verify every runtime input."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(base, reference=None):
    plan = base / 'map'
    checks = json.loads((plan / 'checks.json').read_text())
    if checks['static']['body_overlap'] != 0:
        raise ValueError('Route lacks a passing vehicle footprint check')
    for key, folder in [('hashes', plan), ('models', base/'models')]:
        for name, expected in checks[key].items():
            p = reference if reference and name == 'reference.npz' else folder/name
            if digest(p) != expected:
                raise ValueError(f'Damaged or mismatched asset: {name}')
            yield expected, p


def build(base, output):
    tmp = output.with_suffix('.tmp')
    try:
        with tmp.open('wb') as dest:
            for i in range(4):
                with (base/'reference'/f'part_{i:02d}').open('rb') as src:
                    shutil.copyfileobj(src, dest)
        list(verify(base, tmp))
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))
