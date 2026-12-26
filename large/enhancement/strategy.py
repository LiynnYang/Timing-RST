"""Refined objective, alternative weights and post-merge refinement."""

import numpy as np
from ..native import enhance
from .refine_bridge import improve
from .pathfix import protect
from .extra import extra


def weight(j):
    return min(0.95, j / 10 + 0.1)


def after_merge(points, edges, scores):
    return enhance.shift(points, edges, 12, 32, 6)


def alternatives(w, tight):
    values = {min(0.99, w + 0.1), max(0, w - 0.1)}
    if tight:
        values.update([0.48, 0.72, 0.89, 0.97])
    return sorted(values)


def select(old, scores, keep, radius_budget, length_budget, tight):
    def penalty(z):
        return (1.5 if tight else 1.0) * np.maximum(
            0, z[:, 1] / radius_budget - 1
        ) + np.maximum(0, z[:, 0] / np.maximum(length_budget, 1e-9) - 1)

    a, c = penalty(old), penalty(scores)
    return (c < a - 1e-10) | ((np.abs(c - a) <= 1e-10) & keep)


def finalize(x, y, r, kind, j):
    y, r = enhance.guard(x, y, 6, 24, 6)
    y, r = enhance.wide(x, y, 8, 32, 6)
    y, r, _ = improve(x, y, j)
    y, r, _ = protect(x, y, r[:, :2].copy(), j)
    y, r, _ = extra(x, y, r, kind, j)
    return y, r
