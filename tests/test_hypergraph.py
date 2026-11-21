import json
from pathlib import Path
import subprocess
import sys

import pytest

from verification.hypergraph import (VerificationError, build, canonical, confined,
                                     purified_ast, read_json, sha, verify)


def project(tmp_path):
    (tmp_path / 'backend').mkdir()
    (tmp_path / 'backend/engine.py').write_text('def add(a, b):\n    return a + b\n')
    return tmp_path


def test_formatting_can_share_ast_but_never_reuse_raw_source_acceptance(tmp_path):
    root = project(tmp_path)
    old = build(root)
    first_ast = purified_ast((root / 'backend/engine.py').read_bytes())
    (root / 'backend/engine.py').write_text('# revised formatting\ndef add(a,b):\n return a+b\n')
    assert first_ast == purified_ast((root / 'backend/engine.py').read_bytes())
    with pytest.raises(VerificationError, match='changed'):
        verify(root, old)
    assert build(root)['source_manifest_sha256'] != old['source_manifest_sha256']


def test_cli_saved_json_roundtrip_verifies_in_a_fresh_process(tmp_path):
    root = project(tmp_path)
    document = root / 'evidence/context.json'
    repository = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-B', '-m', 'verification.hypergraph']
    built = subprocess.run([*command, 'build', '--root', str(root), '--output', str(document)],
                           cwd=repository, capture_output=True, text=True, check=True)
    assert json.loads(built.stdout)['status'] == 'context_only'
    assert read_json(document) == build(root)
    checked = subprocess.run([*command, 'verify', '--root', str(root), '--document', str(document)],
                             cwd=repository, capture_output=True, text=True, check=True)
    assert json.loads(checked.stdout)['passed'] is True


def test_ast_preserves_semantics_and_never_executes_submitted_module(tmp_path):
    marker = tmp_path / 'must-not-exist'
    source = f'"""a retained docstring"""\nopen({str(marker)!r}, "w").write("executed")\n'
    result = purified_ast(source.encode())
    assert not marker.exists()
    assert 'a retained docstring' in result['tree']
    assert sha(canonical(result)) != sha(canonical(purified_ast(source.replace('executed', 'changed').encode())))


def test_control_verdict_cannot_be_forged_by_resealing_graph(tmp_path):
    root = project(tmp_path)
    document = build(root)
    assert document['context_passed'] and not document['harness_qualified']
    assert {item['layer'] for item in document['nodes']} == {'context', 'control'}
    assert any(len(edge['members']) >= 3 for edge in document['hyperedges'])
    document['harness_qualified'] = True
    document['sha256'] = sha(canonical({key: value for key, value in document.items() if key != 'sha256'}))
    with pytest.raises(VerificationError, match='changed'):
        verify(root, document, require_jovin=True)


def test_ci_policy_and_vendor_source_changes_invalidate_graph(tmp_path):
    root = project(tmp_path)
    document = build(root)
    workflow = root / '.github/workflows/ci.yml'
    workflow.parent.mkdir(parents=True)
    workflow.write_text('name: altered release policy\n')
    with pytest.raises(VerificationError, match='changed'):
        verify(root, document)
    document = build(root)
    (root / 'vendor').mkdir()
    (root / 'vendor/solver.c').write_text('int solver(void){return 1;}')
    with pytest.raises(VerificationError, match='changed'):
        verify(root, document)


def test_syntax_errors_remain_failed_and_no_native_receipt_means_blocked(tmp_path):
    root = project(tmp_path)
    (root / 'backend/engine.py').write_text('def broken(:\n')
    document = build(root)
    assert not document['context_passed'] and not document['harness_qualified']
    assert any(gate['status'] == 'failed' for gate in document['gates'])
    with pytest.raises(VerificationError):
        verify(root, document, require_jovin=True)


def test_missing_jovin_evidence_cannot_clear_native_or_ast_gates(tmp_path):
    root = project(tmp_path)
    document = build(root, root / '.cache/no-receipts', require_jovin=True)
    assert document['status'] == 'blocked'
    assert not document['harness_qualified']
    assert len([gate for gate in document['gates'] if gate['id'].endswith(':jovin_integrity')]) == 2
    with pytest.raises(VerificationError):
        verify(root, document, require_jovin=True)


def test_weaker_enrollment_cannot_omit_required_ffi_and_native_gates(tmp_path, monkeypatch):
    root = project(tmp_path)
    def weaker(*args):
        return {'gates': [{'id': name, 'status': 'passed'} for name in ('native_ast', 'process_trace', 'network_trace')],
                'receipts': [], 'compiler_graph': None, 'runtime_graph': None, 'compiler_profile_note': 'test profile'}
    monkeypatch.setattr('verification.hypergraph._jovin_component', weaker)
    document = build(root, root / '.cache/weaker-enrollment', require_jovin=True)
    assert not document['harness_qualified']
    statuses = {gate['id']: gate['status'] for gate in document['gates']}
    assert statuses['renigma:python_ffi'] == 'blocked'
    assert statuses['spatial:cli'] == 'blocked'
    assert statuses['renigma:native_cpu'] == 'blocked'


def test_unsealed_edits_and_ambiguous_json_are_rejected(tmp_path):
    root = project(tmp_path)
    document = build(root)
    document['notice'] = 'forged'
    with pytest.raises(VerificationError, match='hash'):
        verify(root, document)
    file = root / 'ambiguous.json'
    for text in ('{"passed":true,"passed":false}', '{"weight":NaN}'):
        file.write_text(text)
        with pytest.raises(VerificationError):
            read_json(file)


@pytest.mark.parametrize('path', ['../outside', '/absolute', 'C:/absolute', 'backend\\escape'])
def test_untrusted_evidence_paths_cannot_escape_scope(tmp_path, path):
    with pytest.raises(VerificationError):
        confined(tmp_path, path)
