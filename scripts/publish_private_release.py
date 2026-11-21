"""Upload verified release assets exclusively to a private GitHub repository."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

try:
    from .prepare_github_assets import MAX_ASSET_BYTES, leaf, sha256
except ImportError:
    from prepare_github_assets import MAX_ASSET_BYTES, leaf, sha256

ROOT = Path(__file__).resolve().parents[1]


def gh(*args, decode=False):
    process = subprocess.run(['gh', *args], cwd=ROOT, capture_output=True, text=True,
                             encoding='utf-8', errors='replace', check=False)
    if process.returncode:
        raise RuntimeError(f'GitHub command failed: {process.stderr[-2000:]}')
    return json.loads(process.stdout) if decode else process.stdout.strip()


def publish(repo, tag, directory, *, draft=True, notes=None, jovin_python=None):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+', repo):
        raise ValueError('Expected OWNER/REPOSITORY')
    if not re.fullmatch(r'v?[A-Za-z0-9][A-Za-z0-9._-]{0,79}', tag):
        raise ValueError('Invalid release tag')
    metadata = gh('repo', 'view', repo, '--json', 'isPrivate,nameWithOwner', decode=True)
    if metadata.get('isPrivate') is not True:
        raise ValueError('Publication is restricted to a private repository.')
    directory = Path(directory).resolve()
    index = json.loads((directory / 'github-assets.json').read_text(encoding='utf-8-sig'))
    if index.get('private') is not True or index.get('format') != 'renigma.github-assets.v1':
        raise ValueError('Expected a private asset inventory.')
    source = index.get('source') or {}
    commit = source.get('commit')
    if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Release must identify its repository source commit.')
    if source.get('modified_source_files'):
        raise ValueError('Commit source changes before publication.')
    files = []
    names = set()
    for row in index['assets']:
        path = leaf(directory, row['file'])
        if path.name.casefold() in names:
            raise ValueError('Duplicate release asset')
        names.add(path.name.casefold())
        if path.stat().st_size != row['bytes'] or row['bytes'] > MAX_ASSET_BYTES or sha256(path) != row['sha256']:
            raise ValueError(f'Asset verification failed: {path.name}')
        files.append(path)
    manifest = json.loads((directory / 'release-manifest.json').read_text(encoding='utf-8-sig'))
    if not manifest.get('installer_qa', {}).get('passed'):
        raise ValueError('Matching installer lifecycle verification is required.')
    if manifest.get('source') != source:
        raise ValueError('Source provenance differs between release inventories.')
    graph_path = directory / 'hypergraph.json'
    if 'hypergraph.json' not in names or not graph_path.is_file():
        raise ValueError('Fresh source-bound Jovin hypergraph evidence must be a release asset.')
    interpreter = jovin_python or os.environ.get('JOVIN_PYTHON')
    if not interpreter or not Path(interpreter).is_file():
        raise ValueError('The pinned Jovin Python environment is required to authorize publication.')
    verification = subprocess.run([str(interpreter), '-B', '-m', 'verification.hypergraph', 'verify',
                                   '--root', str(ROOT), '--document', str(graph_path), '--require-jovin'],
                                  cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if verification.returncode:
        raise ValueError('Jovin hypergraph qualification failed: ' + verification.stdout[-1500:] + verification.stderr[-1500:])
    # Fail if the declared commit was not pushed to the intended repository.
    remote = gh('api', f'repos/{repo}/commits/{commit}', '--jq', '.sha')
    if remote != commit:
        raise ValueError('Source commit is absent from the intended repository.')
    files += [directory / 'github-assets.json', directory / 'SHA256SUMS-GitHub.txt']
    arguments = ['release', 'create', tag, '--repo', repo, '--target', commit,
                 '--title', f'Renigma Workbench {tag} — private', '--prerelease']
    if draft:
        arguments.append('--draft')
    if notes:
        arguments += ['--notes-file', str(Path(notes).resolve())]
    else:
        arguments += ['--notes', 'Private Windows release. See the source, manifest, verification evidence, and distribution terms.']
    arguments += [str(path) for path in files]
    return gh(*arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--assets', type=Path, default=ROOT / 'dist/github-assets')
    parser.add_argument('--notes', type=Path)
    parser.add_argument('--jovin-python', type=Path)
    state = parser.add_mutually_exclusive_group()
    state.add_argument('--draft', action='store_true')
    state.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    print(publish(args.repo, args.tag, args.assets, draft=not args.publish, notes=args.notes,
                  jovin_python=args.jovin_python))


if __name__ == '__main__':
    main()
