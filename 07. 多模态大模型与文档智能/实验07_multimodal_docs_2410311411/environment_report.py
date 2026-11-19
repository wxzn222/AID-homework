"""Print the actual interpreter, CPU and dependency versions used by the lab."""

from __future__ import annotations

import importlib.metadata
import platform
import sys

import onnxruntime
import psutil
import pydantic


def main() -> None:
    print(f"PYTHON={sys.version.split()[0]}")
    print(f"EXECUTABLE={sys.executable}")
    print(f"PLATFORM={platform.platform()}")
    print(f"CPU_PHYSICAL_CORES={psutil.cpu_count(logical=False)}")
    print(f"CPU_LOGICAL_CORES={psutil.cpu_count(logical=True)}")
    print(f"RAM_GIB={psutil.virtual_memory().total / 1024**3:.1f}")
    print(f"PIL={importlib.metadata.version('pillow')}")
    print(f"PYDANTIC={pydantic.__version__}")
    print(f"ONNXRUNTIME={onnxruntime.__version__}")
    print(f"RAPIDOCR={importlib.metadata.version('rapidocr')}")
    print(f"OPENAI={importlib.metadata.version('openai')}")
    print(f"PSUTIL={psutil.__version__}")
    print(f"ONNX_DEVICE={onnxruntime.get_device()}")
    print(
        "PROVIDERS="
        + ",".join(onnxruntime.get_available_providers())
    )


if __name__ == "__main__":
    main()
