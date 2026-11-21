import hashlib
import json
from pathlib import Path

import pytest

from scripts.prepare_github_assets import prepare, sha256
from scripts.restore_private_bundle import restore
from scripts import publish_private_release as publisher


def fixture_release(tmp_path):
    component = tmp_path / 'RenigmaWorkbench-0.1.0-Setup.exe'
    component.write_bytes(b'fixture installer')
    bundle = tmp_path / 'RenigmaWorkbench-0.1.0-Private-Release.zip'
    bundle.write_bytes(bytes(range(256)) * 9)
    manifest = {'version': '0.1.0', 'private': True,
                'source': {'commit': 'a' * 40, 'modified_source_files': []},
                'installer_qa': {'passed': True},
                'artifacts': [{'file': component.name, 'bytes': component.stat().st_size,
                               'sha256': sha256(component)}]}
    (tmp_path / 'release-manifest.json').write_text(json.dumps(manifest))
    (tmp_path / 'SHA256SUMS.txt').write_text(f'{sha256(component)}  {component.name}\n')
    (tmp_path / 'release-integrity.json').write_text(json.dumps(
        {'passed': True, 'bundle': bundle.name, 'sha256': sha256(bundle)}))
    return bundle


def test_split_restores_exact_bytes_and_rejects_overwrite(tmp_path):
    bundle = fixture_release(tmp_path)
    result = prepare(tmp_path, part_bytes=700)
    assert [row['bytes'] for row in result['bundle']['parts']] == [700, 700, 700, 204]
    restored = restore(tmp_path / 'github-assets')
    assert restored.read_bytes() == bundle.read_bytes()
    with pytest.raises(FileExistsError):
        restore(tmp_path / 'github-assets')
    assert restored.read_bytes() == bundle.read_bytes()


def test_corrupt_part_fails_and_removes_partial_result(tmp_path):
    bundle = fixture_release(tmp_path)
    result = prepare(tmp_path, part_bytes=700)
    directory = tmp_path / 'github-assets'
    (directory / result['bundle']['parts'][1]['file']).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Part verification'):
        restore(directory)
    assert not (directory / bundle.name).exists()


@pytest.mark.parametrize('name', ['../escape.exe', 'C:escape.exe', 'sub\\file.exe', '/root.exe'])
def test_manifest_paths_are_confined(tmp_path, name):
    fixture_release(tmp_path)
    path = tmp_path / 'release-manifest.json'
    manifest = json.loads(path.read_text())
    manifest['artifacts'][0]['file'] = name
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Unsafe asset'):
        prepare(tmp_path)


def test_mismatched_component_fails_before_asset_publication(tmp_path):
    fixture_release(tmp_path)
    (tmp_path / 'RenigmaWorkbench-0.1.0-Setup.exe').write_bytes(b'changed')
    with pytest.raises(ValueError, match='differs'):
        prepare(tmp_path)


def test_public_repository_is_rejected_before_mutation(tmp_path, monkeypatch):
    fixture_release(tmp_path)
    prepare(tmp_path, part_bytes=700)
    calls = []
    def fake_gh(*args, **kwargs):
        calls.append(args)
        return {'isPrivate': False}
    monkeypatch.setattr(publisher, 'gh', fake_gh)
    with pytest.raises(ValueError, match='private repository'):
        publisher.publish('owner/repo', 'v0.1.0-rc.1', tmp_path / 'github-assets')
    assert len(calls) == 1 and calls[0][:2] == ('repo', 'view')


def test_corrupted_prepared_asset_prevents_remote_mutation(tmp_path, monkeypatch):
    fixture_release(tmp_path)
    prepare(tmp_path, part_bytes=700)
    (tmp_path / 'github-assets/RenigmaWorkbench-0.1.0-Setup.exe').write_bytes(b'tampered')
    calls = []
    def fake_gh(*args, **kwargs):
        calls.append(args)
        return {'isPrivate': True}
    monkeypatch.setattr(publisher, 'gh', fake_gh)
    with pytest.raises(ValueError, match='Asset verification'):
        publisher.publish('owner/repo', 'v0.1.0-rc.1', tmp_path / 'github-assets')
    assert len(calls) == 1


def test_source_must_be_committed_before_publication(tmp_path, monkeypatch):
    fixture_release(tmp_path)
    path = tmp_path / 'release-manifest.json'
    manifest = json.loads(path.read_text())
    manifest['source']['modified_source_files'] = ['backend/worker.py']
    path.write_text(json.dumps(manifest))
    prepare(tmp_path, part_bytes=700)
    monkeypatch.setattr(publisher, 'gh', lambda *a, **k: {'isPrivate': True})
    with pytest.raises(ValueError, match='Commit source'):
        publisher.publish('owner/repo', 'v0.1.0-rc.1', tmp_path / 'github-assets')
