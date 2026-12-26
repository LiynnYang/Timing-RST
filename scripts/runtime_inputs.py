"""Write matched NumPy and SALT batch files for the fixed-setting timing table."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from models.inference.data import inputs

ROOT = Path(__file__).resolve().parents[1]
HEADER = """
PARAMETERS

dbu_per_micron : 1000
unit_resistance : 1
unit_capacitance : 1
driver_resistance : 1
"""
SCALE = 1_000_000


def export(directory, name, points):
    grid = np.rint(points.astype(np.float64) * SCALE).astype(np.int64)
    degree = grid.shape[1]
    if any(len(np.unique(row, axis=0)) != degree for row in grid):
        raise ValueError(f"{name}: rounding would merge distinct pins")
    coords = (grid / SCALE).astype(np.float32)
    np.save(directory / f"{name}.npy", coords)
    with (directory / f"{name}.nets").open("w", encoding="ascii", newline="\n") as f:
        f.write(HEADER)
        for idx, net in enumerate(grid):
            f.write(f"Net {idx} {name} {degree} -cap\n")
            for pin, (x, y) in enumerate(net):
                f.write(f"{pin} {x} {y} 1\n")
    print(name, coords.shape, hashlib.sha256(coords.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/runtime")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    small = np.load(ROOT / "data/test_data/array_degree30_num10000.npy")[:1000]
    export(out, "small", small.astype(np.float32))
    for kind in ("uniform", "cluster"):
        export(out, kind, inputs(1000, 1000, 720000, kind))


if __name__ == "__main__":
    main()
