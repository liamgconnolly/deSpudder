"""Compile upstream SVDLUT's CPU kernel as torch extensions into ~/.cache/clearvideo/parity-build."""
import os

from torch.utils.cpp_extension import load

from common import BUILD, HERE

os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(BUILD / "ext"))
for name, sources, sub in (("bilateral2D_slicing_LUTTransform", ["svd/cpu.cpp", "svd/bind.cpp"], "svd"),):
    (BUILD / sub).mkdir(parents=True, exist_ok=True)
    load(name, [str(HERE / s) for s in sources], build_directory=str(BUILD / sub), extra_cflags=["-O2"])
print("OK", BUILD)
