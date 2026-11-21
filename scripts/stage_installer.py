"""Stage the CPU installer without omitting similarly named dependency folders."""
import os
import shutil
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'dist' / 'RenigmaWorkbench'
target = ROOT / '.cache' / ('installer-payload-' + uuid4().hex)
if not (source / 'RenigmaWorkbench.exe').is_file():
    raise RuntimeError('Frozen app is missing')
target.mkdir(parents=True)
for file in source.rglob('*'):
    if not file.is_file():
        continue
    relative = file.relative_to(source)
    if relative.parts[:3] == ('_internal', 'native', 'cuda'):
        continue
    destination = target / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(file, destination)
    except OSError:
        shutil.copy2(file, destination)
print(target)
