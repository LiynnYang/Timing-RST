from pathlib import Path
import numpy as np
import torch
from models.model_sorted import Actor
from utils.distance import get_distance

ROOT = Path(__file__).resolve().parents[2]


def metrics(points, edges):
    # Recompute overlap-aware wirelength independently of the native scorer.
    p = points.astype(float)
    lo, hi = p.copy(), p.copy()
    tree = []
    for a, b in zip(edges[::2], edges[1::2]):
        for i, j, axis in [(a, b, 1), (b, a, 0)]:
            lo[i, axis] = min(lo[i, axis], p[j, axis])
            hi[i, axis] = max(hi[i, axis], p[j, axis])
        tree.append([tuple(p[a]), tuple(p[b])])
    return (hi - lo).sum(), get_distance(tree, tuple(p[0]))[1]


def load_model(weight, device="cuda", checkpoint=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Select an NVIDIA GPU via CUDA_VISIBLE_DEVICES")
    selected = torch.device(device)
    if selected.type != "cuda":
        raise ValueError("The shared Triton decoder requires a CUDA device")
    torch.cuda.set_device(
        selected.index if selected.index is not None else torch.cuda.current_device()
    )
    torch.set_num_threads(1)
    checkpoint = checkpoint or ROOT / f"save/beCalled/{weight}/trst30_{weight}b.pt"
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(
            f"Missing Actor checkpoint {checkpoint}. Supply --checkpoint or install the weights under save/beCalled."
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = Actor()
    net.load_state_dict(state["actor_state_dict"])
    return net.eval().cuda()


def verify(x, edges, scores):
    d = x.shape[1]
    if edges.shape != (len(x), 2 * d - 2) or scores.shape != (len(x), 2):
        raise ValueError("Wrong tree or score dimensions")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    worst = 0.0
    for i, (points, row) in enumerate(zip(x, edges)):
        parent = list(range(d))

        def root(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        e = row.tolist()
        for a, b in zip(e[::2], e[1::2]):
            if not (0 <= a < d and 0 <= b < d) or root(a) == root(b):
                raise ValueError(f"Invalid edge or cycle in net {i}")
            parent[root(a)] = root(b)
        if len({root(a) for a in range(d)}) != 1:
            raise ValueError(f"Disconnected net {i}")
        if d > 1:
            expected = metrics(points, e)
            worst = max(worst, float(np.max(np.abs(scores[i] - expected))))
    if worst >= 1e-5:
        raise ValueError(f"Independent score mismatch {worst}")
    return worst
