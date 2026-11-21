"""Prepare private release assets below GitHub's per-file size limit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

MAX_ASSET_BYTES = 2 * 1024**3 - 1
DEFAULT_PART_BYTES = 1024**3
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def leaf(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in '/\\:'):
        raise ValueError(f'Unsafe asset filename: {name!r}')
    return directory / name


def stage_file(source: Path, destination: Path):
    if destination.exists():
        if sha256(source) == sha256(destination):
            return
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def prepare(dist: Path, *, part_bytes: int = DEFAULT_PART_BYTES, extras=()) -> dict:
    dist = dist.resolve()
    if not 0 < part_bytes <= MAX_ASSET_BYTES:
        raise ValueError('Part size must be positive and below 2 GiB.')
    manifest_path = dist / 'release-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    integrity = json.loads((dist / 'release-integrity.json').read_text(encoding='utf-8-sig'))
    if manifest.get('private') is not True or integrity.get('passed') is not True:
        raise ValueError('A private release with passed integrity checks is required.')
    assets_dir = dist / 'github-assets'
    assets_dir.mkdir(exist_ok=True)
    rows = []
    seen = set()

    def add(source, role):
        name = source.name
        leaf(assets_dir, name)
        if name.casefold() in seen:
            raise ValueError(f'Duplicate asset filename: {name}')
        size = source.stat().st_size
        if size > MAX_ASSET_BYTES:
            raise ValueError(f'Asset exceeds GitHub limit: {name}')
        seen.add(name.casefold())
        stage_file(source, assets_dir / name)
        rows.append({'file': name, 'bytes': size, 'sha256': sha256(source), 'role': role})

    for row in manifest['artifacts']:
        path = leaf(dist, row['file'])
        if path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            raise ValueError(f'Artifact differs from release manifest: {path.name}')
        add(path, 'component')
    for name in ('release-manifest.json', 'SHA256SUMS.txt', 'release-integrity.json'):
        add(dist / name, 'manifest')
    for extra in extras:
        add(Path(extra).resolve(), 'evidence')
    bundle = leaf(dist, integrity['bundle'])
    if sha256(bundle) != integrity['sha256']:
        raise ValueError('Combined bundle differs from integrity report.')
    parts = []
    with bundle.open('rb') as stream:
        index = 1
        while True:
            block = stream.read(min(1024 * 1024, part_bytes))
            if not block:
                break
            part = assets_dir / f'{bundle.name}.part{index:03d}'
            digest = hashlib.sha256()
            size = 0
            with part.open('wb') as target:
                while block:
                    target.write(block)
                    digest.update(block)
                    size += len(block)
                    if size == part_bytes:
                        break
                    block = stream.read(min(1024 * 1024, part_bytes - size))
            row = {'file': part.name, 'bytes': size, 'sha256': digest.hexdigest(), 'role': 'bundle_part'}
            rows.append(row)
            parts.append({key: row[key] for key in ('file', 'bytes', 'sha256')})
            index += 1
    result = {'format': 'renigma.github-assets.v1', 'private': True,
              'version': manifest['version'], 'source': manifest.get('source'),
              'bundle': {'file': bundle.name, 'bytes': bundle.stat().st_size,
                         'sha256': integrity['sha256'], 'parts': parts}, 'assets': rows}
    asset_index = assets_dir / 'github-assets.json'
    asset_index.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    hashes = [*rows, {'file': asset_index.name, 'sha256': sha256(asset_index)}]
    (assets_dir / 'SHA256SUMS-GitHub.txt').write_text(
        ''.join(f"{row['sha256']}  {row['file']}\n" for row in hashes), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dist', type=Path, default=ROOT / 'dist')
    parser.add_argument('--part-bytes', type=int, default=DEFAULT_PART_BYTES)
    parser.add_argument('--extra', action='append', type=Path, default=[])
    args = parser.parse_args()
    result = prepare(args.dist, part_bytes=args.part_bytes, extras=args.extra)
    print(json.dumps({'assets': len(result['assets']), 'bundle_parts': len(result['bundle']['parts']),
                      'directory': str(args.dist / 'github-assets')}, indent=2))


if __name__ == '__main__':
    main()
