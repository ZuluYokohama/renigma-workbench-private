"""Check the Renigma public export contract in a fresh Linux build."""

import ctypes
from pathlib import Path
import subprocess
import sys

from ctypes import c_int32, c_size_t, c_void_p


def main() -> None:
    library_path = Path(sys.argv[1])
    exports = Path(sys.argv[2]).read_text(encoding="utf-8").split("EXPORTS", maxsplit=1)[1].split()
    library = ctypes.CDLL(str(library_path))
    for name in exports:
        getattr(library, name)
    library.renigma_ctx_sizeof.argtypes = []
    library.renigma_ctx_sizeof.restype = c_size_t
    size = library.renigma_ctx_sizeof()
    assert size == 7672
    library.renigma_engine_init.argtypes = [c_void_p, c_int32, c_int32, c_void_p, c_void_p, c_void_p]
    library.renigma_engine_init.restype = c_int32
    context = ctypes.create_string_buffer(size)
    assert library.renigma_engine_init(context, 0, 0, None, None, None) != 0

    undefined = subprocess.check_output(["/usr/bin/nm", "-u", str(library_path)], text=True)
    symbols = {line.split()[-1].split("@", maxsplit=1)[0] for line in undefined.splitlines() if line.strip()}
    forbidden = {"malloc", "calloc", "realloc", "free", "aligned_alloc", "posix_memalign", "printf", "fprintf", "fopen"}
    assert not symbols.intersection(forbidden)
    print(f"Validated {len(exports)} exports, a {size}-byte context, and the undefined-symbol scan.")


if __name__ == "__main__":
    main()
