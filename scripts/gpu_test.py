import platform
import time
import torch


def check_mps():
    print("=" * 45)
    print("PyTorch & Apple Silicon MPS Check")
    print("=" * 45)
    print(f"System Architecture : {platform.machine()}")
    print(f"Python Version      : {platform.python_version()}")
    print(f"PyTorch Version     : {torch.__version__}")
    print("-" * 45)

    mps_built = torch.backends.mps.is_built()
    mps_avail = torch.backends.mps.is_available()

    print(f"MPS Built           : {mps_built}")
    print(f"MPS Available       : {mps_avail}")
    print("-" * 45)

    if mps_avail:
        device = torch.device("mps")
        # Run a matrix multiplication test on the GPU
        start = time.time()
        x = torch.randn(2000, 2000, device=device)
        y = torch.randn(2000, 2000, device=device)
        z = torch.matmul(x, y)
        torch.mps.synchronize()  # Wait for GPU execution to finish
        elapsed = (time.time() - start) * 1000

        print(f"Status              : SUCCESS ({z.device})")
        print(f"Benchmark Time      : {elapsed:.2f} ms (2000x2000 Matrix Multiplication)")
    else:
        print("Status              : MPS UNAVAILABLE (Falling back to CPU)")
        if platform.machine() != "arm64":
            print("Reason              : Python is not running in 'arm64' (Apple Silicon) mode.")
    print("=" * 45)


if __name__ == "__main__":
    check_mps()