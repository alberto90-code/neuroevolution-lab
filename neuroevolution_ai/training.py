"""Shared NumPy training kernel for the benchmark and Studio."""
import numpy as np

def train_candidate(width, generation, *, seed, Xtr, ytr, Xv, yv,
                    steps=2000, on_progress=None):
    """Train one width/restart; select checkpoints by validation MSE only."""
    if type(steps) is not int or steps < 25 or steps % 25:
        raise ValueError("steps must be a positive multiple of 25")
    local = np.random.default_rng(seed + width + 1000 * generation)
    W1 = local.normal(0, .35, (2, width))
    b1 = np.zeros((1, width))
    W2 = local.normal(0, .35, (width, 1))
    b2 = np.zeros((1, 1))
    params = [W1, b1, W2, b2]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    def predict(x):
        return np.tanh(x @ W1 + b1) @ W2 + b2
    def mse(x, target):
        return float(np.mean((predict(x) - target)**2))
    best = float("inf")
    best_params = None
    for step in range(1, steps + 1):
        h = np.tanh(Xtr @ W1 + b1)
        pred = h @ W2 + b2
        d = 2 * (pred - ytr) / len(Xtr)
        grads = [Xtr.T @ ((d @ W2.T) * (1 - h*h)),
                 ((d @ W2.T) * (1 - h*h)).sum(axis=0, keepdims=True),
                 h.T @ d, d.sum(axis=0, keepdims=True)]
        for i, (p, g) in enumerate(zip(params, grads)):
            mom[i] = .9*mom[i] + .1*g
            vel[i] = .999*vel[i] + .001*g*g
            p -= .01*(mom[i]/(1-.9**step))/(np.sqrt(vel[i]/(1-.999**step))+1e-8)
        if step % 25 == 0:
            val = mse(Xv, yv)
            if on_progress is not None:
                on_progress(step, val)
            if val < best:
                best = val
                best_params = [p.copy() for p in params]
    if best_params is None:
        raise ValueError("Training did not produce a valid validation checkpoint")
    for p, saved in zip(params, best_params):
        p[:] = saved
    return best, best_params

