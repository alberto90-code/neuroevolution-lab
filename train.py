"""Compare neural-network widths using a fixed validation split."""
import json
import platform
from pathlib import Path
import numpy as np
from neuroevolution_ai.training import train_candidate

SEED = 42
rng = np.random.default_rng(SEED)
n_train, n_val, n_test = 1200, 300, 300
X = rng.uniform(-1, 1, (n_train + n_val + n_test, 2))
y = X[:, :1] * X[:, 1:2]
Xtr, Xv, Xt = np.split(X, [n_train, n_train + n_val])
ytr, yv, yt = np.split(y, [n_train, n_train + n_val])
out = Path("artifacts")
out.mkdir(exist_ok=True)

def train_width(width, generation):
    return train_candidate(width, generation, seed=SEED, Xtr=Xtr, ytr=ytr,
                           Xv=Xv, yv=yv)

candidates = []
winner = None
for generation in range(3):
  for width in (8, 16, 32):
    val, weights = train_width(width, generation)
    candidates.append({"generation": generation, "hidden_width": width, "validation_mse": val})
    if winner is None or val < winner["validation_mse"]:
        winner = {"generation": generation, "hidden_width": width, "validation_mse": val,
                  "weights": weights}
W1, b1, W2, b2 = winner["weights"]
test_predictions = np.tanh(Xt @ W1 + b1) @ W2 + b2
test_mse = float(np.mean((test_predictions - yt)**2))
np.savez(out/"best_weights.npz",
         **dict(zip(("W1", "b1", "W2", "b2"), winner["weights"])))
results = {"seed": SEED, "python_version": platform.python_version(),
           "numpy_version": np.__version__,
           "dataset_sizes": {"train": n_train, "validation": n_val, "test": n_test},
           "best_generation": winner["generation"], "best_validation_mse": winner["validation_mse"],
           "test_mse": test_mse,
           "best_hidden_width": winner["hidden_width"],
           "candidates": candidates}
(out/"history.json").write_text(json.dumps(candidates, indent=2) + "\n")
(out/"metrics.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
