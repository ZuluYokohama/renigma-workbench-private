"""Independently integrate the precise binary64 initial state produced on Windows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests' / 'reference'))
from cartesian_taylor import trajectory, body_difference, lift, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('precision', type=int, choices=(106, 122))
    args = parser.parse_args()
    mp.mp.dps = args.precision
    runner = ROOT / 'native' / 'build' / 'spatial-runner.exe'
    native = json.loads(subprocess.check_output([str(runner), 'kozai', 'full', '100', 'trace']))
    assert native['ok'] and len(native['checkpoints']) == 4501
    initial = {'G': '0x1p+0', 'mass': ['0x1p+0', '0x1p+0', '0x1p+1'],
               'q': native['checkpoints'][0]['q'], 'p': native['checkpoints'][0]['p']}
    degree, tolerance = {106: (66, '1e-102'), 122: (74, '1e-118')}[args.precision]
    calendar = [mp.mpf(i) / 100 for i in range(4501)]
    rows, metrics = trajectory(initial, calendar, degree, mp.mpf(tolerance))
    errors = []
    for actual, ref in zip(native['checkpoints'], rows, strict=True):
        # Native clock at these indexed checkpoints is exactly the target binary64.
        assert float.fromhex(actual['achieved']) == float(ref['t'])
        q = [[mp.mpf(x) for x in body] for body in ref['q']]
        v = [[mp.mpf(x) for x in body] for body in ref['v']]
        shift = lift(actual['achieved']) - mp.mpf(ref['t'])
        corrected = [[x + speed * shift for x, speed in zip(body, velocity, strict=True)]
                     for body, velocity in zip(q, v, strict=True)]
        errors.append(body_difference([[lift(x) for x in body] for body in actual['q']], corrected))
    report = {'working_dps': args.precision, 'taylor_degree': degree, 'initial': initial,
              'checkpoints': rows, 'metrics': metrics,
              'runner_sha256': sha256(runner), 'oracle_sha256': sha256(ROOT / 'tests/reference/cartesian_taylor.py'),
              'final_position_error': mp.nstr(errors[-1], 24), 'max_position_error': mp.nstr(max(errors), 24),
              'passed': bool(errors[-1] <= mp.mpf('1e-11'))}
    output = ROOT / 'evidence' / f'windows-spatial-reference-{args.precision}.json'
    output.write_text(json.dumps(report, separators=(',', ':')), encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key not in ('checkpoints', 'initial')}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
