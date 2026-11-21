"""Content-addressed context, execution and control hypergraph for Jovin evidence.

Purification here means canonical Python AST serialization without locations or
comments. It never rewrites or executes code and is not a security proof.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path, PurePosixPath
import sys
import tokenize

FORMAT = 'renigma-workbench.hypergraph.v1'
ROOTS = ('backend', 'frontend', 'native', 'scripts', 'tests', 'verification',
         'vendor', '.github', 'docs', 'archives')
IGNORED = {'.git', '.cache', '.venv', 'node_modules', '__pycache__', '.pytest_cache',
           'outputs', '.pnpm-store'}
PYTHON_AST_ROOTS = {'backend', 'scripts', 'verification'}
REQUIRED_NATIVE_GATES = {'renigma': {'native_cpu', 'python_ffi', 'native_ast', 'process_trace', 'network_trace'},
                         'spatial': {'native_cpu', 'cli', 'native_ast', 'process_trace', 'network_trace'}}
MAX_DOCUMENT_BYTES = 128 * 1024 * 1024
MAX_AST_BYTES = 2 * 1024 * 1024
MAX_SOURCE_BYTES = 100 * 1024 * 1024
NOTICE = ('Static AST/CFG relationships, recorded execution and release control are distinct evidence kinds. '
          'Canonicalization does not purify behavior, prove correctness or establish complete runtime coverage. '
          'Hashes are not signatures; a trusted external chain head is needed to detect wholesale store rewriting.')


class VerificationError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise VerificationError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def read_json(path, maximum=MAX_DOCUMENT_BYTES):
    if path.stat().st_size > maximum:
        raise VerificationError(f'JSON exceeds the {maximum} byte limit: {path.name}')
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(VerificationError(f'Nonfinite JSON: {value}')))


def confined(root, relative):
    value = PurePosixPath(relative)
    if value.is_absolute() or not value.parts or any(part in ('..', '.', '') or ':' in part or '\\' in part for part in value.parts):
        raise VerificationError(f'Unsafe relative path: {relative}')
    path = root.joinpath(*value.parts)
    if not path.resolve().is_relative_to(root.resolve()) or any(parent.is_symlink() for parent in (path, *path.parents) if parent.is_relative_to(root)):
        raise VerificationError(f'Linked or escaped path: {relative}')
    return path


def source_inventory(root):
    root = root.resolve()
    files = []
    candidates = [path for path in root.iterdir() if path.is_file() and
                  (path.suffix in ('.py', '.toml', '.txt', '.md') or path.name.startswith(('LICENSE', '.git')))]
    for folder in ROOTS:
        directory = root / folder
        if directory.is_dir():
            candidates.extend(path for path in directory.rglob('*') if path.is_file())
    for path in sorted(set(candidates), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        parts = relative.parts
        if IGNORED.intersection(parts) or path.suffix in ('.pyc', '.log'):
            continue
        if parts[0] == 'native' and len(parts) > 1 and (parts[1].startswith('build') or parts[1] in ('tools', 'cuda')):
            continue
        if parts[:2] == ('frontend', 'dist'):
            continue
        if parts[0] == 'native' and path.name == 'jovin-status.json':
            continue
        path = confined(root, relative.as_posix())
        if path.stat().st_size > MAX_SOURCE_BYTES:
            raise VerificationError(f'Source file exceeds inventory limit: {relative}')
        raw = path.read_bytes()
        files.append({'path': relative.as_posix(), 'bytes': len(raw), 'sha256': sha(raw)})
    if not files:
        raise VerificationError('The configured source scope is empty')
    return files


def purified_ast(raw):
    if len(raw) > MAX_AST_BYTES:
        raise VerificationError('Python module exceeds the AST size limit')
    # tokenize honors the source encoding without importing the module.
    import io
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    tree = ast.parse(raw.decode(encoding))
    return {'format': 'python.ast.dump.v1', 'parser': platform.python_version(),
            'policy': 'Preserve identifiers, literals, docstrings and field order; omit locations and comments.',
            'tree': ast.dump(tree, annotate_fields=True, include_attributes=False),
            'node_count': sum(1 for _ in ast.walk(tree))}


def _jovin_component(root, directory, inventory):
    """Use Jovin's own read-only validators, not report-supplied success booleans."""
    try:
        import jovin_harness
        from jovin_harness.tools import Harness
        from jovin_harness.projects import _baseline, _capture
        from jovin_harness.native import verified_native_gates
        from jovin_harness.native_ast import verified_ast_gate
        from jovin_harness.tracing import verified_trace_gates
    except ImportError as error:
        raise VerificationError('Run with the pinned external Jovin Python environment to validate native evidence') from error
    summary = read_json(directory / 'project.json')
    status = read_json(directory / 'native_status.json')
    settings = {'JOVIN_HARNESS_DATA_DIR': str(directory / 'receipts_data'),
                'JOVIN_HARNESS_RUNTIME': status['runtime'], 'JOVIN_HARNESS_NATIVE_IMAGE': status['image']}
    harness = Harness.from_environment(settings)
    chain = harness.store.verify_chain()
    if not chain['valid'] or not chain['count']:
        raise VerificationError(f'Jovin chain is invalid: {chain.get("problems")}')
    final = harness.get_receipt(summary['receipt_id'])
    if not harness.store.verify(final)['valid'] or final.get('tool') != 'project_check':
        raise VerificationError('The project summary does not identify a valid project_check receipt')
    if summary.get('receipt_sha256') != final['sha256']:
        raise VerificationError('The project summary differs from the stored receipt')
    baseline_id = final['inputs']['baseline_receipt_id']
    baseline = _baseline(harness, baseline_id)
    snapshot_root = Path(baseline['inputs']['root']).resolve()
    if not snapshot_root.is_relative_to(directory.resolve()):
        raise VerificationError('Jovin snapshot is outside its configured evidence directory')
    project, snapshot = _capture(snapshot_root, baseline['inputs']['manifest_path'])
    if snapshot['problems'] or project != baseline['project'] or snapshot['source_manifest_sha256'] != baseline['snapshot']['source_manifest_sha256']:
        raise VerificationError('The Jovin source snapshot drifted from its baseline')
    snapshot_files = {row['path']: row['sha256'] for row in snapshot['files']}
    bindings = read_json(snapshot_root / 'source_hashes.json')
    expected = set(snapshot_files) - {'native_plan.json', 'native_ast_plan.json', 'native_trace_plan.json', 'source_hashes.json'}
    if {row['path'] for row in bindings} != expected or len({row['path'] for row in bindings}) != len(bindings):
        raise VerificationError('The native snapshot mapping is incomplete or duplicated')
    current = {row['path']: row['sha256'] for row in inventory}
    for row in bindings:
        original = confined(root, row['original'])
        if (row['original'] not in current or current[row['original']] != row['sha256']
                or snapshot_files[row['path']] != row['sha256'] or sha(original.read_bytes()) != row['sha256']):
            raise VerificationError(f'Current source no longer matches the Jovin snapshot: {row["original"]}')
    native_id = final['result'].get('native_receipt_id')
    ast_id = final['result'].get('ast_receipt_id')
    trace_id = final['result'].get('trace_receipt_id')
    gates = verified_native_gates(harness, native_id, baseline, snapshot) if native_id else [
        {'id': 'native_cpu', 'status': 'blocked', 'reason': 'No native execution receipt'}]
    gates.append(verified_ast_gate(harness, ast_id, baseline, snapshot) if ast_id else
                 {'id': 'native_ast', 'status': 'blocked', 'reason': 'No compiler AST receipt'})
    gates.extend(verified_trace_gates(harness, trace_id, baseline, snapshot) if trace_id else [
        {'id': 'process_trace', 'status': 'blocked', 'reason': 'No governed process trace receipt'},
        {'id': 'network_trace', 'status': 'blocked', 'reason': 'No governed socket/FD syscall trace receipt'}])
    # Retain failed/blocked project gates. Native success cannot replace missing AST evidence.
    for gate in final['result']['gates']:
        if gate['status'] != 'passed':
            gates.append(gate)
    native = harness.get_receipt(native_id) if native_id else None
    compiler = harness.get_receipt(ast_id) if ast_id else None
    trace = harness.get_receipt(trace_id) if trace_id else None
    referenced = [baseline, final, *([native] if native else []), *([compiler] if compiler else []), *([trace] if trace else [])]
    compiler_graph = compiler['result'].get('graph') if compiler else None
    runtime_graph = trace['result'].get('graph') if trace else None
    if runtime_graph and compiler_graph:
        static_nodes = {item['id'] for item in compiler_graph['nodes']}
        static_edges = {canonical(item) for item in compiler_graph['edges']}
        runtime_graph = {**runtime_graph, 'nodes': [item for item in runtime_graph['nodes'] if item['id'] not in static_nodes],
                         'edges': [item for item in runtime_graph['edges'] if canonical(item) not in static_edges]}

    def summary(receipt):
        result = {key: value for key, value in receipt['result'].items() if key != 'graph'}
        if receipt['result'].get('graph'):
            result['graph_sha256'] = sha(canonical(receipt['result']['graph']))
        return {'id': receipt['id'], 'sha256': receipt['sha256'], 'tool': receipt['tool'], 'result': result}

    return {'directory': directory.relative_to(root).as_posix(), 'harness_version': jovin_harness.__version__,
            'validator_sources': {name: sha((Path(jovin_harness.__file__).parent / name).read_bytes())
                                  for name in ('projects.py', 'native.py', 'native_ast.py', 'tracing.py', 'receipts.py', 'tools.py', 'config.py')},
            'chain': chain, 'source_bindings': bindings, 'gates': gates,
            'receipts': [summary(receipt) for receipt in referenced],
            'compiler_graph': compiler_graph, 'runtime_graph': runtime_graph,
            'compiler_profile_note': 'Jovin currently parses native .c files in its explicit Clang C++20 profile. Executed native builds remain C11. This does not certify all C11 or Windows/CUDA compilation contexts.'}


def build(root, jovin_root=None, require_jovin=False):
    root = root.resolve()
    inventory = source_inventory(root)
    nodes, edges, gates = {}, [], []

    def node(layer, kind, value):
        body = {'layer': layer, 'kind': kind, 'value': value}
        identity = 'urn:renigma:hg:' + sha(canonical(body))
        nodes[identity] = {'id': identity, **body}
        return identity

    def edge(layer, kind, members, evidence_kind, attributes=None):
        body = {'layer': layer, 'kind': kind, 'members': members, 'evidence_kind': evidence_kind}
        if attributes:
            body['attributes'] = attributes
        edges.append({'id': 'urn:renigma:he:' + sha(canonical(body)), **body})

    context = node('context', 'source_inventory', {'files': inventory, 'sha256': sha(canonical(inventory)),
                   'scope': {'roots': list(ROOTS), 'python_ast_roots': sorted(PYTHON_AST_ROOTS)}})
    ast_ids = []
    for row in inventory:
        file_id = node('context', 'source', row)
        if (PurePosixPath(row['path']).parts[0] in PYTHON_AST_ROOTS or row['path'] == 'workbench.py') and row['path'].endswith('.py'):
            try:
                raw = confined(root, row['path']).read_bytes()
                if sha(raw) != row['sha256']:
                    raise VerificationError('Source changed between inventory and AST capture')
                value = purified_ast(raw)
                ast_id = node('context', 'canonical_python_ast', {'path': row['path'], **value})
                ast_ids.append(ast_id)
                edge('context', 'source_ast_binding', [{'role': 'inventory', 'node': context},
                     {'role': 'raw_source', 'node': file_id}, {'role': 'ast', 'node': ast_id}], 'static_python_ast')
            except (SyntaxError, UnicodeError, VerificationError, RecursionError) as error:
                gates.append({'id': 'python_ast:' + row['path'], 'status': 'failed', 'reason': str(error)[:500]})
    gates.append({'id': 'python_ast', 'status': 'passed' if ast_ids and not gates else 'failed',
                  'reason': f'{len(ast_ids)} owned Python modules represented as canonical ASTs'})
    imported = []
    if jovin_root:
        directory = jovin_root.resolve()
        if not directory.is_relative_to(root):
            raise VerificationError('Jovin evidence must be inside the workbench root')
        for name in ('renigma', 'spatial'):
            try:
                record = _jovin_component(root, directory / name, inventory)
                present = {gate['id'] for gate in record['gates']}
                record['gates'].extend({'id': gate, 'status': 'blocked', 'reason': 'Required workbench gate omitted by the enrolled native plan'}
                                       for gate in sorted(REQUIRED_NATIVE_GATES[name] - present))
                imported.append(record)
                for gate in record['gates']:
                    gates.append({**gate, 'id': name + ':' + gate['id']})
                receipt_nodes = [node('execution' if receipt['tool'] in ('native_check', 'trace_check') else 'context',
                                      'jovin_receipt', receipt) for receipt in record['receipts']]
                compiler_graph = node('context', 'jovin_compiler_ast_cfg', {'component': name,
                    'graph_sha256': sha(canonical(record['compiler_graph'])), 'note': record['compiler_profile_note']})
                graph_nodes = {}
                if record['compiler_graph']:
                    for item in record['compiler_graph']['nodes']:
                        layer = 'control' if item['kind'] == 'cfg_block' else 'context'
                        graph_nodes[item['id']] = node(layer, 'jovin_static_' + item['kind'], {'component': name, **item})
                    for relation in record['compiler_graph']['edges']:
                        layer = 'control' if relation['kind'] in ('compiler_cfg_successor', 'has_cfg_block') else 'context'
                        edge(layer, relation['kind'], [
                            {'role': 'compiler_context', 'node': compiler_graph},
                            {'role': 'source', 'node': graph_nodes[relation['from']]},
                            {'role': 'target', 'node': graph_nodes[relation['to']]}], 'static_compiler_projection',
                            {key: value for key, value in relation.items() if key not in ('from', 'to', 'kind')})
                if record['runtime_graph']:
                    trace_context = node('execution', 'jovin_runtime_trace', {'component': name,
                        'scope': 'native_build_and_checks', 'graph_sha256': sha(canonical(record['runtime_graph'])),
                        'notice': record['runtime_graph']['notice']})
                    for item in record['runtime_graph']['nodes']:
                        graph_nodes[item['id']] = node('execution', 'jovin_' + item['kind'], {'component': name, **item})
                    for relation in record['runtime_graph']['edges']:
                        kind = 'declared_static_scope' if relation['kind'].startswith('static_') else 'observed_runtime_projection'
                        edge('execution', relation['kind'], [{'role': 'trace_scope', 'node': trace_context},
                             {'role': 'source', 'node': graph_nodes[relation['from']]},
                             {'role': 'target', 'node': graph_nodes[relation['to']]}], kind,
                             {key: value for key, value in relation.items() if key not in ('from', 'to', 'kind')})
                edge('execution', 'receipted_native_evidence', [{'role': 'source_context', 'node': context},
                     *[{'role': 'jovin_receipt', 'node': value} for value in receipt_nodes],
                     {'role': 'compiler_projection', 'node': compiler_graph}], 'source_bound_jovin_receipts')
            except Exception as error:
                gates.append({'id': name + ':jovin_integrity', 'status': 'failed', 'reason': f'{type(error).__name__}: {str(error)[:1000]}'})
    else:
        gates.append({'id': 'jovin', 'status': 'blocked', 'reason': 'No current Jovin evidence supplied; context-only result'})
    static_ok = next(gate for gate in gates if gate['id'] == 'python_ast')['status'] == 'passed'
    qualified = static_ok and len(imported) == 2 and all(gate['status'] == 'passed' for gate in gates)
    gate_nodes = [node('control', 'gate', gate) for gate in gates]
    acceptance = node('control', 'harness_qualification', {'operator': 'all', 'passed': qualified,
        'scope': 'Source/context ASTs and the declared Renigma/spatial Jovin native, compiler-profile and governed process/socket syscall trace gates. Windows, CUDA, package, rights and publication gates remain separate CI prerequisites.'})
    edge('control', 'qualification_requires_all', [{'role': 'current_source', 'node': context},
         *[{'role': 'required_gate', 'node': value} for value in gate_nodes],
         {'role': 'conclusion', 'node': acceptance}], 'release_policy_conjunction')
    result = {'format': FORMAT, 'notice': NOTICE, 'source_manifest_sha256': sha(canonical(inventory)),
              'parser': platform.python_version(), 'jovin_root': jovin_root.resolve().relative_to(root).as_posix() if jovin_root else None,
              'required_jovin': require_jovin, 'qualification_scope': 'native_harness' if jovin_root else 'context_only',
              'harness_qualified': qualified, 'context_passed': static_ok,
              'coverage': {'python_ast': sorted(row['path'] for row in inventory if (PurePosixPath(row['path']).parts[0] in PYTHON_AST_ROOTS or row['path'] == 'workbench.py') and row['path'].endswith('.py')),
                           'other_sources': 'Hashed as opaque context; compiler coverage exists only for imported explicit Jovin units. PowerShell, TypeScript/TSX, CUDA and third-party Python are not claimed as purified Python ASTs.'},
              'status': 'passed' if qualified else 'context_only' if static_ok and not jovin_root else 'blocked',
              'gates': gates, 'jovin': imported, 'nodes': sorted(nodes.values(), key=lambda item: item['id']),
              'hyperedges': sorted(edges, key=lambda item: item['id'])}
    result['sha256'] = sha(canonical(result))
    if len(canonical(result)) > MAX_DOCUMENT_BYTES:
        raise VerificationError('Hypergraph exceeds the document ceiling; no truncated graph is accepted')
    return result


def verify(root, document, require_jovin=False):
    if document.get('format') != FORMAT:
        raise VerificationError('Unknown hypergraph format')
    body = {key: value for key, value in document.items() if key != 'sha256'}
    if document.get('sha256') != sha(canonical(body)):
        raise VerificationError('Hypergraph content hash does not match')
    location = document.get('jovin_root')
    directory = confined(root.resolve(), location) if location else None
    expected = build(root, directory, document.get('required_jovin', False))
    if document != expected:
        raise VerificationError('Source, AST parser, receipt chain or hypergraph changed; rebuild and revalidate evidence')
    if require_jovin and not document['harness_qualified']:
        raise VerificationError('Current native execution and compiler AST receipts are required')
    if not document['context_passed']:
        raise VerificationError('Context AST analysis failed')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('build', 'verify'):
        command = commands.add_parser(name)
        command.add_argument('--root', type=Path, default=Path.cwd())
        command.add_argument('--require-jovin', action='store_true')
        command.add_argument('--output' if name == 'build' else '--document', type=Path, required=True)
        if name == 'build':
            command.add_argument('--jovin-root', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'build':
            document = build(args.root, args.jovin_root, args.require_jovin)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(canonical(document))
            passed = document['context_passed'] and (not args.require_jovin or document['harness_qualified'])
        else:
            document = read_json(args.document)
            passed = verify(args.root, document, args.require_jovin)
        print(json.dumps({'passed': passed, 'status': document['status'], 'harness_qualified': document['harness_qualified'],
                          'source_manifest_sha256': document['source_manifest_sha256'], 'sha256': document['sha256'],
                          'nodes': len(document['nodes']), 'hyperedges': len(document['hyperedges'])}))
        return 0 if passed else 1
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
        print(json.dumps({'passed': False, 'error': str(error)}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
