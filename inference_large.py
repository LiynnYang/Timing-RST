"""Divide and merge with basement or enhancement routing."""

from models.inference.cli import parser, datasets, save


def main():
    p = parser(__doc__, large=True)
    p.add_argument("--mode", choices=["basement", "enhancement"], default="basement")
    p.add_argument("--capacity", type=int, default=45, metavar="3..64")
    args = p.parse_args()
    if not 3 <= args.capacity <= 64:
        p.error("capacity must be in [3,64]")
    from models.inference.runtime import load_model
    from large.runner import run

    model = load_model(args.weight, args.device, args.checkpoint)
    rows = []
    for kind, x in datasets(args, 1000):
        if x.shape[1] < 3:
            p.error("use inference_small.py for fewer than 3 pins")
        e, r, ms, stats = run(model, x, kind, args)
        save(args, rows, kind, x, e, r, ms, stats)


if __name__ == "__main__":
    main()
