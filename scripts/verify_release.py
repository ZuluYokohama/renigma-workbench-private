"""Verify release checksums, ZIP payloads, and preserved source archives."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'


def digest(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        result.update(chunk)
    return result.hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return digest(stream)


def main():
    manifest = json.loads((DIST / 'release-manifest.json').read_text())
    expected = {row['file']: row['sha256'] for row in manifest['artifacts']}
    for filename, sha in expected.items():
        assert file_digest(DIST / filename) == sha, filename
    portable = DIST / 'RenigmaWorkbench-0.1.0-Portable.zip'
    with zipfile.ZipFile(portable) as archive:
        expected_members = {path.relative_to(DIST).as_posix(): path
                            for path in (DIST / 'RenigmaWorkbench').rglob('*') if path.is_file()}
        assert set(archive.namelist()) == set(expected_members)
        for name, path in expected_members.items():
            with archive.open(name) as stream:
                assert digest(stream) == file_digest(path), name
    source = DIST / 'RenigmaWorkbench-0.1.0-Source.zip'
    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None
        assert 'scripts/build.ps1' in archive.namelist()
        assert 'frontend/pnpm-lock.yaml' in archive.namelist()
        for name in archive.namelist():
            parts = Path(name).parts
            assert not {'.venv', 'node_modules', '__pycache__', '.cache'}.intersection(parts), name
            assert not (parts[0] == 'native' and (parts[1].startswith('build') or parts[1] in ('tools', 'cuda'))), name
        for path in (ROOT / 'archives').glob('*.zip'):
            with archive.open('archives/' + path.name) as stream:
                assert digest(stream) == file_digest(path), path.name
    bundle = DIST / 'RenigmaWorkbench-0.1.0-Private-Release.zip'
    with zipfile.ZipFile(bundle) as archive:
        assert set(archive.namelist()) == {*expected, 'release-manifest.json', 'SHA256SUMS.txt'}
        for name in archive.namelist():
            with archive.open(name) as stream:
                assert digest(stream) == file_digest(DIST / name), name
    result = {'passed': True, 'bundle': bundle.name, 'sha256': file_digest(bundle),
              'portable_files_verified': len(expected_members), 'source_archives_preserved': 4,
              'checks': ['artifact checksums', 'portable full payload hashes and CRCs',
                         'source CRCs and exclusions', 'original archives', 'consolidated payload hashes and CRCs']}
    (DIST / 'release-integrity.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
