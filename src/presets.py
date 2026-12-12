"""List the model presets, what each needs, and which one "--preset auto" would pick here.

Run: uv run python src/presets.py
"""

from __future__ import annotations

import common
import config


def main() -> None:
    memory = common.gpu_memory_gb()
    print(f"GPU: {common.gpu_name()} ({memory:.0f} GB)\n")
    print(f"{'preset':<11} {'fits':<5} {'GPU GB':>6} {'download':>9}  about")
    for name, p in config.PRESETS.items():
        fits = "yes" if p["min_gpu_gb"] <= memory + 0.5 else "no"
        print(f"{name:<11} {fits:<5} {p['min_gpu_gb']:>6} {p['download_gb']:>7} GB  {p['about']}")
    fitting = [n for n in config.AUTO_ORDER if config.PRESETS[n]["min_gpu_gb"] <= memory + 0.5]
    print(f"\n--preset auto would use: {fitting[0] if fitting else 'nothing (no preset fits this GPU)'}")
    print(f"auto tries them in this order: {', '.join(config.AUTO_ORDER)}")


if __name__ == "__main__":
    main()
