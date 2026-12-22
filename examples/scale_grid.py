"""Extra intermediate profiles, with exactly the scale_mlx CLI and guards.

Run a separate process at each size. Use this entry point again to resume
a checkpoint whose profile is defined here.
"""
from examples.decoder_mlx import PROFILES
from examples.scale_mlx import main


EXTRA = {
    "dense": {"750m": (1536, 27), "1.25b": (2048, 25), "1.75b": (2048, 35),
              "2.25b": (2048, 45), "2.5b": (2048, 50)},
    "moe": {"750m": (1024, 30), "1.25b": (1536, 22), "1.75b": (1536, 30),
            "2.25b": (2048, 22), "2.5b": (2048, 24)},
}


if __name__ == "__main__":
    for arch, extra in EXTRA.items():
        PROFILES[arch].update(extra)
    main()
