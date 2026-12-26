"""Single-weight objective with adaptive view scheduling and no extra refinement."""

alternatives = None


def weight(j):
    return j / 10


def after_merge(points, edges, scores):
    return edges, scores


def select(old, scores, keep, radius_budget, length_budget, tight):
    return keep


def finalize(x, y, r, kind, j):
    return y, r
