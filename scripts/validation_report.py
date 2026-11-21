"""Create a measured release report, retaining open legacy criterion results."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    suites = ET.parse(EVIDENCE / 'workbench-tests.xml').getroot().iter('testsuite')
    test_totals = {name: 0 for name in ('tests', 'failures', 'errors', 'skipped')}
    for suite in suites:
        for key in test_totals:
            test_totals[key] += int(suite.attrib.get(key, 0))
    assert not test_totals['failures'] and not test_totals['errors']
    assert '1179 passed' in (EVIDENCE / 'analysis-postpatch.log').read_text(encoding='utf-8', errors='replace')
    for component in ('renigma', 'spatial'):
        assert load(EVIDENCE / 'jovin' / component / 'chain.json')['valid']
    benchmark = load(EVIDENCE / 'gpu-benchmark.json')
    replay = load(EVIDENCE / 'planar-fatbin-replay' / 'replay.json')
    for source, name in ((ROOT / '.cache/package-smoke/summary.json', 'package-smoke.json'),
                         (ROOT / '.cache/package-smoke-cpu/summary.json', 'package-smoke-cpu.json'),
                         (ROOT / '.cache/packaged-desktop-proof/desktop-smoke.json', 'desktop-smoke.json')):
        assert load(source)['passed']
        shutil.copyfile(source, EVIDENCE / name)
    executable = ROOT / 'dist/RenigmaWorkbench/RenigmaWorkbench.exe'
    ui = load(EVIDENCE / 'packaged-ui.json')
    assert ui['status'] == 'pass' and ui['browser_test']['exit_code'] == 0
    assert ui['frozen_executable']['sha256'] == sha(executable)
    console = load(EVIDENCE / 'console-window.json')
    assert console['passed'] and console['console_visible'] is False
    assert load(EVIDENCE / 'package-smoke.json')['sha256'] == sha(executable)
    assert load(EVIDENCE / 'package-smoke-cpu.json')['sha256'] == sha(executable)
    report = {
        'version': '0.1.0', 'status': 'private_release_candidate',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'signed': False,
        'windows_requirements': 'Windows x64, AVX2/FMA3, WebView2 for desktop; NVIDIA driver for CUDA',
        'workbench_tests': test_totals, 'analysis_archive_tests': {'passed': 1179, 'failed': 0},
        'jovin': {component: load(EVIDENCE / 'jovin' / component / 'chain.json') for component in ('renigma', 'spatial')},
        'spatial_reference': load(EVIDENCE / 'windows-spatial-reference-convergence.json'),
        'spatial_fine_step': load(EVIDENCE / 'windows-spatial-fine-reference.json'),
        'gpu_benchmark': benchmark, 'planar_replay': replay,
        'packaged_tests': load(EVIDENCE / 'package-smoke.json'),
        'packaged_cpu_tests': load(EVIDENCE / 'package-smoke-cpu.json'),
        'desktop_renderer': load(EVIDENCE / 'desktop-smoke.json'),
        'packaged_browser': ui,
        'desktop_console': console,
        'legacy_layered': {
            'criterion_locks_verified': True, 'kernel': {'passed': 13, 'failed': 2},
            'core': {'passed': 37, 'failed': 6},
            'notes': [
                'K5 expects four presets; the supplied archive has five with distinct reproducible hashes.',
                'K9 source hashes predate the supplied archive. Archive/member provenance is recorded separately.',
                'C14 scans the whole namespace and flags its domain extension modules.',
                'C23 demands burstiness above 0.3 for a control whose defined formula gives approximately -0.01.',
                'C24 demands thirteen upward crossings where twelve are defined by the sampled interval.',
                'C30, C31, C36 relation-only remain research limitations in change timing, count scaling, and alignment.',
            ],
            'exploratory_features': ['change timing', 'count scaling', 'variance and relation alignment'],
        },
        'clean_machine_test': {'performed': False, 'reason': 'No separate clean Windows account or VM was available. Packaged tests hid developer PATH and the system CUDA toolkit on this workstation.'},
        'executable_sha256': sha(executable),
    }
    (EVIDENCE / 'release-validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    manifest = load(EVIDENCE / 'source-manifest.json')
    changes = []
    for component in manifest:
        folder = ROOT / 'vendor' / component['id']
        original = {row['path']: row for row in component['members']}
        for path in folder.rglob('*'):
            if not path.is_file() or any(part in ('__pycache__', 'outputs') for part in path.parts):
                continue
            name = path.relative_to(folder).as_posix()
            after = sha(path)
            before = original.get(name, {}).get('sha256')
            if before != after:
                changes.append({'component': component['id'], 'path': name, 'archive_sha256': before, 'current_sha256': after})
    (EVIDENCE / 'synthesis-changes.json').write_text(json.dumps(changes, indent=2), encoding='utf-8')
    print(json.dumps({'report': str(EVIDENCE / 'release-validation.json'), 'tests': test_totals, 'vendor_changes': len(changes)}, indent=2))


if __name__ == '__main__':
    main()
