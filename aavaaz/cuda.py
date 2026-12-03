import ctypes
from importlib.util import find_spec
from pathlib import Path

WHEEL_LIBRARIES = ("cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn.so.9")


def load_cuda_libraries():
    nvidia = find_spec("nvidia")
    if nvidia is None:
        return
    nvidia_directory = Path(next(iter(nvidia.submodule_search_locations)))
    for library in WHEEL_LIBRARIES:
        path = nvidia_directory / library
        # whisper-cpu installs can still have other nvidia wheels, from torch for example
        if not path.exists():
            continue
        # ctranslate2 opens these by name, which matches an already loaded library first
        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
