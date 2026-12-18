"""Expose NVIDIA CUDA wheel DLLs to CuPy on Windows."""
import ctypes
from importlib.metadata import distribution, PackageNotFoundError
import os

_DLL_DIRS = []
_LIBRARIES = []


def configure_cuda():
    if os.name != "nt":
        return
    wheels = {
        "nvidia-cuda-runtime-cu12": ("cuda_runtime", "cudart64_12.dll"),
        "nvidia-cufft-cu12": ("cufft", "cufft64_11.dll"),
        "nvidia-cuda-nvrtc-cu12": ("cuda_nvrtc", "nvrtc64_120_0.dll"),
    }
    paths = []
    for package, (folder, filename) in wheels.items():
        try:
            root = distribution(package).locate_file(f"nvidia/{folder}")
        except PackageNotFoundError:
            continue
        if folder == "cuda_runtime":
            os.environ.setdefault("CUDA_PATH", str(root))
        binary = root / "bin"
        paths.append(binary / filename)
        _DLL_DIRS.append(os.add_dll_directory(str(binary)))
    os.environ["PATH"] = os.pathsep.join([*(str(path.parent) for path in paths), os.environ["PATH"]])
    for path in paths:
        _LIBRARIES.append(ctypes.WinDLL(str(path)))
