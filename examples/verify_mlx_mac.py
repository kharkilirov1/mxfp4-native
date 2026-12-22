"""Run Apple GPU regression gates, then timed GEMM and small-batch dW comparisons."""
import argparse
import platform
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="short smoke run")
    parser.add_argument("--repeat", type=int, default=1, help="paired runs with successive seeds")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("requires Apple silicon and a native arm64 Python interpreter")
    import mlx.core as mx
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        parser.error("MLX must expose a Metal GPU as the default device")
    print("MLX", mx.__version__, mx.device_info(), flush=True)
    root = Path(__file__).resolve().parents[1]

    def command(*argv):
        print("+", sys.executable, "-m", *argv, flush=True)
        subprocess.run([sys.executable, "-m", *argv], cwd=root, check=True)

    command("pytest", "-q", "-rs", "tests_mlx")
    command("examples.compact_mlx", "--backend", "metal")
    for trial in range(args.repeat):
        for candidate, tokens in (("metal", 128 if args.quick else 1024), ("all", 32)):
            command("examples.bench_mlx", "--candidate", candidate, "--tokens", str(tokens),
                    "--width", "128" if args.quick else "1024",
                    "--warmup", "2" if args.quick else "5",
                    "--steps", "12" if args.quick else "50", "--seed", str(7 + trial))


if __name__ == "__main__":
    main()
