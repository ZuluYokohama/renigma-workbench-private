"""Assemble private source, portable, and installer outputs with SHA-256 manifests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / 'dist'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def create_archive(target, files, compression=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(target, 'w', compression, compresslevel=6 if compression == zipfile.ZIP_DEFLATED else None) as archive:
        for path, name in sorted(files, key=lambda row: row[1]):
            archive.write(path, name)


def source_provenance():
    def git(*arguments):
        result = subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True,
                                text=True, encoding='utf-8', errors='replace')
        return result.stdout.strip() if result.returncode == 0 else ''
    commit = git('rev-parse', 'HEAD') or None
    modified = git('diff', '--name-only', '-z', 'HEAD').split('\0') if commit else []
    untracked = git('ls-files', '--others', '--exclude-standard', '-z').split('\0')
    source_changes = sorted({name for name in [*modified, *untracked]
                             if name and not name.startswith('evidence/')})
    return {'commit': commit, 'modified_source_files': source_changes}


def main():
    app = DIST / 'RenigmaWorkbench'
    if not (app / 'RenigmaWorkbench.exe').is_file():
        raise RuntimeError('A frozen application is required')
    excluded = {'.venv', '.cache', '.git', '.pytest_cache', 'node_modules', '.pnpm-store', '__pycache__', 'outputs'}
    source = []
    for directory in ('.github', '.jovin', 'backend', 'frontend', 'native', 'scripts', 'tests', 'vendor', 'archives', 'evidence', 'verification', 'docs'):
        for path in (ROOT / directory).rglob('*'):
            relative = path.relative_to(ROOT)
            if not path.is_file() or excluded.intersection(relative.parts):
                continue
            if path.suffix == '.pyc' or (path.suffix == '.log' and relative.parts[0] != 'evidence') or (relative.parts[0] == 'frontend' and 'dist' in relative.parts):
                continue
            if relative.parts[0] == 'native' and (relative.parts[1].startswith('build') or relative.parts[1] in ('tools', 'cuda', 'jovin-status.json')):
                continue
            source.append((path, path.relative_to(ROOT).as_posix()))
    for filename in ('workbench.py', 'pyproject.toml', 'requirements.lock.txt', 'README.md', 'THIRD_PARTY_NOTICES.md',
                     'PRIVATE_DISTRIBUTION.md', 'SECURITY.md', 'CONTRIBUTING.md', '.gitignore', '.gitattributes'):
        source.append((ROOT / filename, filename))
    source_zip = DIST / 'RenigmaWorkbench-0.1.0-Source.zip'
    portable = DIST / 'RenigmaWorkbench-0.1.0-Portable.zip'
    create_archive(source_zip, source)
    create_archive(portable, [(p, p.relative_to(DIST).as_posix()) for p in app.rglob('*') if p.is_file()])
    installer = DIST / 'RenigmaWorkbench-0.1.0-Setup.exe'
    artifacts = [source_zip, portable, installer]
    rows = [{'file': p.name, 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in artifacts]
    validation = json.loads((app / '_internal/evidence/release-validation.json').read_text(encoding='utf-8-sig'))
    installer_qa = {'passed': False, 'reason': 'No matching installer test report'}
    qa_path = Path(os.environ.get('RENIGMA_INSTALLER_QA', ROOT / 'evidence/installer-smoke.json'))
    if qa_path.is_file():
        qa = json.loads(qa_path.read_text(encoding='utf-8-sig'))
        if qa.get('passed') and qa.get('installer_sha256') == rows[-1]['sha256']:
            installer_qa = {'passed': True, 'clean_machine': False, 'scope': qa['scope'], 'evidence': 'evidence/installer-smoke.json in the source archive'}
    manifest = DIST / 'release-manifest.json'
    manifest.write_text(json.dumps({'version': '0.1.0', 'private': True, 'signed': False,
                                    'source': source_provenance(),
                                    'validation_status': validation['status'], 'installer_qa': installer_qa,
                                    'artifacts': rows}, indent=2))
    checksums = DIST / 'SHA256SUMS.txt'
    checksums.write_text(''.join(f"{row['sha256']}  {row['file']}\n" for row in rows))
    bundle = DIST / 'RenigmaWorkbench-0.1.0-Private-Release.zip'
    create_archive(bundle, [(p, p.name) for p in [*artifacts, manifest, checksums]], zipfile.ZIP_STORED)
    print(json.dumps({'release': str(bundle), 'sha256': sha(bundle), 'artifacts': rows}, indent=2))


if __name__ == '__main__':
    main()
