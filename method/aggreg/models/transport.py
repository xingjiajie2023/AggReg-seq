"""Transport and observation-model wrappers (units per aggreg.ops)."""
import torch

from ..ops import count_observation, normalize_aggregation_gradient, semi_uot


def run_semi_uot(cost, n_hat, epsilon=0.05, tau_b=1.0, iterations=80):
    return semi_uot(cost, n_hat, epsilon=epsilon, tau_b=tau_b, iterations=iterations)


def observation_model(pi, source_counts, target_counts, eta=None, beta=None):
    """MVP: eta=1, beta=0. Returns (expected, deviance, raw grad w.r.t. Pi)."""
    return count_observation(pi, source_counts, target_counts, eta=eta, beta=beta)


def feedback_gradient(raw_grad, first_order=True, clip=5.0):
    return normalize_aggregation_gradient(raw_grad, first_order=first_order, clip=clip)
