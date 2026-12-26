"""Select the strategy lazily so basement does not require enhancement modules."""

import json
import warnings
from pathlib import Path
from time import perf_counter
import torch
from models.inference.incremental import greedy
from .common import route


@torch.inference_mode()
def run(model, x, kind, args, predictor=greedy):
    if args.mode == "basement":
        from .basement import strategy
    else:
        from .enhancement import strategy
    j = round(args.weight * 10)
    calibrated = x.shape[1] == 1000 and args.capacity == 45
    if not calibrated:
        warnings.warn(
            "Using normalized risk thresholds outside the degree 1000 / capacity 45 calibration. Validate quality on your workload."
        )
    cfg = json.loads(Path(__file__).with_name("calibration.json").read_text())[
        f"{kind}_{j}"
    ]
    params = (model, x, kind, j, args.batch, strategy, cfg, args.capacity, predictor)
    route(*params)
    torch.cuda.synchronize()
    start = perf_counter()
    e, r, stats = route(*params)
    torch.cuda.synchronize()
    ms = (perf_counter() - start) * 1000 / len(x)
    return e, r, ms, dict(capacity=args.capacity, calibrated=calibrated, **stats)
