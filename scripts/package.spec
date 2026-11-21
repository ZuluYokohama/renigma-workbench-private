# PyInstaller specification for a private directory-based Windows application.
from pathlib import Path
from importlib.metadata import distributions
from PyInstaller.utils.hooks import collect_all, collect_submodules

root = Path(SPECPATH).parent
datas = []
binaries = []
hiddenimports = ['backend.server', 'backend.gpu', 'backend.engine_ops', 'graphlib', 'uvicorn.logging',
                 'uvicorn.loops.auto', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.websockets.auto',
                 'uvicorn.lifespan.on', 'numpy', 'scipy.linalg', 'scipy.sparse', 'scipy.sparse.linalg',
                 'scipy.integrate', 'scipy.optimize', 'scipy.spatial', 'scipy.special', 'scipy.signal',
                 'networkx', 'sympy', 'mpmath', 'jsonschema', 'psutil']
for name in ('webview', 'cupy', 'cupy_backends', 'cupyx', 'cuda', 'pythonnet', 'clr_loader'):
    try:
        extra_data, extra_binaries, extra_hidden = collect_all(name)
        datas += extra_data
        binaries += extra_binaries
        hiddenimports += extra_hidden
    except ImportError:
        pass
for directory in ('backend', 'frontend/dist', 'vendor', 'evidence'):
    folder = root / directory
    for file in folder.rglob('*'):
        if not file.is_file() or '__pycache__' in file.parts or file.suffix in ('.pyc', '.log'):
            continue
        if directory == 'evidence' and file.name not in ('source-manifest.json', 'lineage.json', 'release-validation.json'):
            continue
        relative = file.relative_to(root)
        datas.append((str(file), str(relative.parent)))
for file in (root / 'native' / 'build').glob('*'):
    if file.suffix.lower() in ('.dll', '.exe'):
        datas.append((str(file), 'native/build'))
runtime = root / 'native' / 'cuda'
if runtime.is_dir():
    datas.append((str(runtime), 'native/cuda'))
for name in ('README.md', 'THIRD_PARTY_NOTICES.md', 'PRIVATE_DISTRIBUTION.md', 'requirements.lock.txt'):
    if (root / name).is_file():
        datas.append((str(root / name), '.'))
for distribution in distributions():
    metadata = Path(distribution._path)
    if metadata.is_dir():
        for file in metadata.rglob('*'):
            if file.is_file() and (file.name in ('METADATA', 'LICENSE', 'NOTICE', 'COPYING') or 'licenses' in file.parts):
                datas.append((str(file), str(Path('licenses') / metadata.name / file.relative_to(metadata).parent)))
a = Analysis([str(root / 'workbench.py')], pathex=[str(root)], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=['PyQt6', 'PyQt5', 'PySide2', 'PySide6',
                                                   'playwright', 'pytest', 'IPython', 'matplotlib.tests'],
             noarchive=False)
# Keep CUDA libraries in a toolkit-shaped directory. Flattening NVRTC into the
# application root makes CuPy's runtime discovery infer a nonexistent bin folder.
cuda_names = {path.name.lower() for path in (runtime / 'bin' / 'x64').glob('*.dll')}
a.binaries = [entry for entry in a.binaries
              if not (Path(entry[0]).name.lower() in cuda_names and
                      not entry[0].replace('\\', '/').startswith('native/cuda/'))]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='RenigmaWorkbench',
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
          console=True, hide_console='hide-early')
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='RenigmaWorkbench')
