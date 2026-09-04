"""
Quantization Impact Analyzer - Environment Check
Run this FIRST, on the machine you plan to benchmark on.

Usage:  python check_environment.py
"""

import platform
import sys

# NVIDIA compute capability 7.0 (Volta) is the first generation with INT8 tensor cores.
MIN_COMPUTE_CAPABILITY_INT8 = 7


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    findings = {}

    # ---------------------------------------------------------------
    section("1. SYSTEM")
    print(f"OS            : {platform.system()} {platform.release()}")
    print(f"Machine       : {platform.machine()}")
    print(f"Processor     : {platform.processor() or 'unknown'}")
    print(f"Python        : {sys.version.split()[0]}")

    arch = platform.machine().lower()
    findings["arch"] = "arm" if arch in ("arm64", "aarch64") else "x86"

    # ---------------------------------------------------------------
    section("2. PYTORCH + GPU")
    try:
        import torch

        print(f"torch version : {torch.__version__}")
        findings["torch"] = True

        cuda = torch.cuda.is_available()
        print(f"CUDA available: {cuda}")
        findings["cuda"] = cuda

        if cuda:
            print(f"CUDA version  : {torch.version.cuda}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram = props.total_memory / 1024**3
                print(f"  GPU {i}: {props.name}")
                print(f"         VRAM        : {vram:.1f} GB")
                print(f"         Compute cap : {props.major}.{props.minor}")
                findings["int8_tensor_cores"] = props.major >= MIN_COMPUTE_CAPABILITY_INT8

        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            print("Apple MPS     : available (note: no INT8 support)")
            findings["mps"] = True

    except ImportError:
        print("torch NOT INSTALLED")
        findings["torch"] = False

    # ---------------------------------------------------------------
    section("3. PYTORCH QUANTIZATION BACKENDS (CPU)")
    try:
        import torch

        engines = torch.backends.quantized.supported_engines
        print(f"Supported     : {engines}")
        for e in engines:
            note = {
                "fbgemm": "x86 server CPUs - what you want on Intel/AMD",
                "x86": "newer unified x86 backend (preferred if present)",
                "qnnpack": "ARM CPUs (Apple Silicon, Raspberry Pi, phones)",
                "onednn": "Intel oneDNN backend",
                "none": "no quantized execution",
            }.get(e, "")
            if note:
                print(f"  - {e:8s}: {note}")
        findings["quant_engines"] = list(engines)
    except Exception as exc:
        print(f"could not query backends: {exc}")

    # ---------------------------------------------------------------
    section("4. ONNX RUNTIME")
    try:
        import onnxruntime as ort

        print(f"ORT version   : {ort.__version__}")
        providers = ort.get_available_providers()
        print(f"Providers     : {providers}")
        findings["ort"] = True
        findings["ort_cuda"] = "CUDAExecutionProvider" in providers
        findings["ort_trt"] = "TensorrtExecutionProvider" in providers
    except ImportError:
        print("onnxruntime NOT INSTALLED")
        findings["ort"] = False

    # ---------------------------------------------------------------
    section("VERDICT")

    if not findings.get("torch"):
        print("[ ] Install PyTorch first: https://pytorch.org/get-started/locally/")
        return

    print("CPU target (INT8 via PyTorch AO):")
    engines = findings.get("quant_engines", [])
    if any(e in engines for e in ("fbgemm", "x86", "qnnpack", "onednn")):
        print("    OK - you can run quantized models on CPU.")
    else:
        print("    PROBLEM - no quantized CPU engine available.")

    print("\nGPU target (INT8):")
    if findings.get("cuda"):
        if findings.get("int8_tensor_cores"):
            print("    OK - NVIDIA GPU with INT8 tensor cores.")
        else:
            print("    NVIDIA GPU found, but older architecture.")
            print("    INT8 speedups will be modest - still valid data.")
        if not findings.get("ort"):
            print("    NEXT: pip install onnxruntime-gpu")
        elif not findings.get("ort_cuda"):
            print("    NEXT: you have CPU-only onnxruntime installed.")
            print("          Uninstall it, then: pip install onnxruntime-gpu")
        else:
            print("    ONNX Runtime CUDA provider ready.")
    elif findings.get("mps"):
        print("    Apple Silicon - no INT8 GPU path exists.")
        print("    Your GPU target will need to be a rented cloud GPU,")
        print("    or scope the project to CPU + ARM CPU as two targets.")
    else:
        print("    No CUDA GPU detected.")
        print("    Options: (a) rent a cloud GPU for benchmark runs,")
        print("             (b) use university lab hardware,")
        print("             (c) redefine target 2 as a different CPU.")
        print("    Discuss with your supervisor before Week 1 ends.")


if __name__ == "__main__":
    main()
