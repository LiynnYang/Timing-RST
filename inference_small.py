"""Direct inference on source-first nets using the shared Actor."""

from models.inference.cli import parser, datasets, save


def main():
    p = parser(__doc__)
    p.add_argument("--transform", type=int, choices=[1, 8], default=8)
    p.add_argument("--pack-views", type=int, choices=[1, 2, 4, 8], default=2)
    args = p.parse_args()
    import torch
    from models.inference.runtime import load_model
    from models.inference.augmentation import decode

    net = load_model(args.weight, args.device, args.checkpoint)
    rows = []
    with torch.inference_mode():
        for kind, x in datasets(args, 30):
            params = (net, x, args.weight, args.transform, args.batch, args.pack_views)
            decode(*params)
            stats = dict(transform=args.transform, sparse_rows=0, fallback_rows=0)
            e, r, gpu, ms = decode(*params, stats=stats)
            save(args, rows, kind, x, e, r, ms, dict(gpu_ms=gpu, **stats))


if __name__ == "__main__":
    main()
