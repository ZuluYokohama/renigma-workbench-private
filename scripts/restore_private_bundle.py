"""Reassemble and hash-check a private release downloaded in GitHub-sized parts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def safe_leaf(directory, name):
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in '/\\:'):
        raise ValueError('Invalid part filename')
    return directory / name


def restore(directory: Path, *, output: Path | None = None):
    directory = directory.resolve()
    index = json.loads((directory / 'github-assets.json').read_text(encoding='utf-8-sig'))
    bundle = index['bundle']
    default = safe_leaf(directory, bundle['file'])
    output = output.resolve() if output else default
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    parts = [safe_leaf(directory, row['file']).resolve() for row in bundle['parts']]
    if not parts or len(set(parts)) != len(parts) or output in parts:
        raise ValueError('Invalid part inventory')
    total = hashlib.sha256()
    size = 0
    try:
        with output.open('xb') as target:
            for path, row in zip(parts, bundle['parts']):
                current = hashlib.sha256()
                count = 0
                with path.open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        current.update(block)
                        total.update(block)
                        target.write(block)
                        count += len(block)
                if count != row['bytes'] or current.hexdigest() != row['sha256']:
                    raise ValueError(f'Part verification failed: {path.name}')
                size += count
        if size != bundle['bytes'] or total.hexdigest() != bundle['sha256']:
            raise ValueError('Reassembled bundle verification failed')
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path.cwd())
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(restore(args.directory, output=args.output))


if __name__ == '__main__':
    main()
