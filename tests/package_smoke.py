"""Exercise the frozen app with developer paths and the system CUDA toolkit hidden."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    executable = args.exe.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'RENIGMA_WORKBENCH_ROOT'):
        env.pop(key, None)
    env.update(PATH=r'C:\Windows\System32;C:\Windows', CUDA_PATH=r'D:\missing-toolkit',
               CUPY_CACHE_DIR=str(output / 'cupy-cache'), CUDA_CACHE_PATH=str(output / 'cuda-cache'))
    if args.cpu_only:
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    cases = [('layered', 'run', 'cpu', 0), ('analysis', 'analyze', 'cpu', 0),
             ('analysis', 'precision', 'cpu', 0), ('analysis', 'diffusion', 'cpu', 0),
             ('analysis', 'multiscale', 'cpu', 0), ('analysis', 'sheaf', 'cpu', 0),
             ('analysis', 'involvement', 'cpu', 0), ('renigma', 'walkforward', 'cpu', 0),
             ('renigma', 'orbitlock', 'cpu', 0), ('renigma', 'veriseam', 'cpu', 0),
             ('spatial', 'run', 'cpu', 0), ('planar', 'run', 'cpu', 0)]
    if not args.cpu_only:
        cases += [(engine, operation, 'gpu', device) for device in (0, 1)
                  for engine, operation in (('analysis', 'precision'), ('analysis', 'diffusion'),
                                            ('planar', 'run'), ('planar', 'verify'))]
    report = []
    for index, (engine, operation, backend, device) in enumerate(cases):
        directory = output / f'{index:02d}-{engine}-{operation}-{backend}{device}'
        directory.mkdir(exist_ok=True)
        request = {'engine': engine, 'operation': operation, 'backend': backend, 'device': device,
                   'inputs': {}, 'parameters': {}, 'output_dir': str(directory)}
        request_path, result_path = directory / 'request.json', directory / 'result.json'
        request_path.write_text(json.dumps(request), encoding='utf-8')
        start = time.perf_counter()
        process = subprocess.run([str(executable), '--worker', engine, str(request_path), str(result_path)],
                                 cwd=output, env=env, capture_output=True, text=True, encoding='utf-8',
                                 errors='replace', timeout=180)
        (directory / 'worker.log').write_text(process.stdout + process.stderr, encoding='utf-8')
        if process.returncode or not result_path.is_file():
            raise RuntimeError(f'{engine}/{operation}/{backend}{device} failed: {process.stderr[-2500:]}')
        result = json.loads(result_path.read_text(encoding='utf-8'))
        assert result['status'] == 'ok' and result['backend']['used'] == backend, result
        assert all(Path(path).is_file() and Path(path).is_relative_to(directory)
                   for path in result['artifacts'].values())
        row = {'engine': engine, 'operation': operation, 'backend': result['backend'],
               'seconds': time.perf_counter() - start, 'passed': True}
        report.append(row)
        print(json.dumps(row), flush=True)
    result = {'executable': str(executable), 'sha256': hashlib.sha256(executable.read_bytes()).hexdigest(),
              'developer_paths_hidden': True, 'system_toolkit_hidden': True,
              'cpu_only': args.cpu_only, 'cases': report, 'passed': True}
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
