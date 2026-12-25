"""Bounded validation-only experiments sharing the original training kernel."""
from dataclasses import dataclass
import math
import platform
import re
from pathlib import Path
import threading
import uuid
import numpy as np
from neuroevolution_ai.training import train_candidate
from studio.checkpoint import (
    checkpoint_document, decode_checkpoint, read_checkpoint, valid_model_name, write_checkpoint,
)

WIDTHS = (8, 16, 32)


@dataclass(frozen=True)
class Config:
    seed: int
    widths: tuple[int, ...]
    restarts: int
    steps: int

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or set(raw) != {"seed", "widths", "restarts", "steps"}:
            raise ValueError("Provide seed, widths, restarts and steps")
        seed, widths, restarts, steps = (raw[key] for key in ("seed", "widths", "restarts", "steps"))
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("Seed must be an integer from 0 to 4294967295")
        if (not isinstance(widths, list) or not widths or
                any(type(w) is not int or w not in WIDTHS for w in widths) or
                len(set(widths)) != len(widths)):
            raise ValueError("Select unique widths from 8, 16, 32")
        if type(restarts) is not int or not 1 <= restarts <= 3:
            raise ValueError("Restarts must be between 1 and 3")
        if type(steps) is not int or not 25 <= steps <= 2000 or steps % 25:
            raise ValueError("Steps must be a multiple of 25, up to 2000")
        return cls(seed, tuple(sorted(widths)), restarts, steps)


class Experiment:
    """One bounded job at a time; no held-out test data is created or read."""
    def __init__(self, state_file=None, models_dir=None):
        self.lock = threading.Lock()
        self.state = {"status": "idle"}
        self.weights = None
        self.state_file = Path(state_file) if state_file is not None else None
        self.models_dir = Path(models_dir) if models_dir is not None else None
        if self.models_dir is not None:
            if self.state_file is None:
                raise ValueError("--models-dir requires --state-file")
            if self.models_dir.resolve() == self.state_file.parent.resolve():
                raise ValueError("Use a separate directory for the model library")
            self.models_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.state_file is not None:
            restored = read_checkpoint(self.state_file, Config.parse)
            if restored is not None:
                state, weights = restored
                if self.models_dir is not None:
                    archived = self._model_path(state["id"])
                    if self._deleted_path(archived).exists():
                        return
                    if not archived.exists():
                        write_checkpoint(archived, state, weights)
                self.state, self.weights = state, weights

    def _model_path(self, model_id):
        if self.models_dir is None:
            raise RuntimeError("Model library is disabled")
        if not isinstance(model_id, str) or re.fullmatch(r"[a-f0-9]{32}", model_id) is None:
            raise ValueError("Invalid model ID")
        return self.models_dir / f"{model_id}.json"

    def _deleted_path(self, path):
        return self.models_dir / ".deleted" / path.name

    def _read_model(self, path):
        restored = read_checkpoint(path, Config.parse)
        if restored is None:
            raise FileNotFoundError("Saved model not found")
        if restored[0]["id"] != path.stem:
            raise ValueError("Checkpoint does not match the model ID")
        return restored

    def _require_idle_library(self):
        if self.state["status"] == "running":
            raise RuntimeError("Training is already running")

    def models(self):
        if self.models_dir is None:
            return {"enabled": False, "models": [], "deleted": []}
        return {"enabled": True, "models": self._list_models(self.models_dir),
                "deleted": self._list_models(self.models_dir / ".deleted")}

    def _list_models(self, directory):
        models = []
        for path in directory.glob("*.json"):
            try:
                self._model_path(path.stem)
                state, _ = self._read_model(path)
                models.append({"id": path.stem, "seed": state["config"]["seed"],
                               "steps": state["total_updates"], "winner": state["winner"],
                               "name": state.get("model_name"),
                               "saved_at": state.get("model_saved_at", path.stat().st_mtime)})
            except (OSError, ValueError):
                continue
        models.sort(key=lambda model: (model["saved_at"], model["id"]), reverse=True)
        return models

    def load_model(self, model_id):
        with self.lock:
            self._require_idle_library()
            state, weights = self._read_model(self._model_path(model_id))
            state.pop("model_name", None)
            state.pop("model_saved_at", None)
            write_checkpoint(self.state_file, state, weights)
            self.state, self.weights = state, weights
            return {"id": model_id, "config": state["config"]}

    def rename_model(self, model_id, name):
        if not valid_model_name(name):
            raise ValueError("Enter a name of 1 to 80 printable characters")
        with self.lock:
            self._require_idle_library()
            path = self._model_path(model_id)
            state, weights = self._read_model(path)
            state.setdefault("model_saved_at", path.stat().st_mtime)
            state["model_name"] = name.strip()
            write_checkpoint(path, state, weights)
            return {"id": model_id, "name": state["model_name"]}

    def delete_model(self, model_id):
        with self.lock:
            self._require_idle_library()
            path = self._model_path(model_id)
            self._read_model(path)
            deleted = self._deleted_path(path)
            deleted.parent.mkdir(mode=0o700, exist_ok=True)
            if deleted.exists():
                raise RuntimeError("A deleted copy already exists")
            path.replace(deleted)
            if self.state.get("id") == model_id:
                self.state, self.weights = {"status": "idle"}, None
            return {"id": model_id}

    def restore_model(self, model_id):
        with self.lock:
            self._require_idle_library()
            path = self._model_path(model_id)
            deleted = self._deleted_path(path)
            self._read_model(deleted)
            if path.exists():
                raise RuntimeError("A model with this ID already exists")
            active = read_checkpoint(self.state_file, Config.parse)
            if active is not None and active[0]["id"] == model_id:
                # The deleted archive already holds these weights. Clear the
                # stale selection so restoring alone does not activate it.
                self.state_file.unlink()
            deleted.replace(path)
            return {"id": model_id}

    def export_model(self, model_id):
        with self.lock:
            path = self._model_path(model_id)
            state, weights = self._read_model(path)
            state.setdefault("model_saved_at", path.stat().st_mtime)
            return checkpoint_document(state, weights)

    def import_model(self, raw):
        state, weights = decode_checkpoint(raw, Config.parse)
        with self.lock:
            self._require_idle_library()
            model_id = state["id"]
            path = self._model_path(model_id)
            if path.exists() or self._deleted_path(path).exists():
                raise RuntimeError("Model already exists in the library or Recently Deleted")
            write_checkpoint(path, state, weights)
            return {"id": model_id}

    def start(self, config):
        with self.lock:
            if self.state["status"] == "running":
                raise RuntimeError("Training is already running")
            self.weights = None
            self.state = {
                "id": uuid.uuid4().hex, "status": "running",
                "config": {"seed": config.seed, "widths": list(config.widths),
                           "restarts": config.restarts, "steps": config.steps},
                "environment": {"python": platform.python_version(), "numpy": np.__version__},
                "dataset_sizes": {"train": 1200, "validation": 300},
                "total_updates": len(config.widths) * config.restarts * config.steps,
                "completed_updates": 0, "active": None, "history": [],
                "candidates": [], "winner": None,
            }
            job_id = self.state["id"]
        threading.Thread(target=self._run, args=(config,), daemon=True).start()
        return job_id

    def snapshot(self):
        import copy
        with self.lock:
            return copy.deepcopy(self.state)

    def _run(self, config):
        try:
            rng = np.random.default_rng(config.seed)
            X = rng.uniform(-1, 1, (1500, 2))
            y = X[:, :1] * X[:, 1:2]
            Xtr, Xv = np.split(X, [1200])
            ytr, yv = np.split(y, [1200])
            completed = 0
            for generation in range(config.restarts):
                for width in config.widths:
                    with self.lock:
                        self.state["active"] = {"width": width, "restart": generation + 1}
                        self.state["history"] = []

                    def progress(step, val):
                        if not math.isfinite(val) or val < 0:
                            raise ValueError("Non-finite or negative validation MSE")
                        with self.lock:
                            self.state["history"].append({"step": step, "validation_mse": val})
                            self.state["completed_updates"] = completed + step

                    val, weights = train_candidate(
                        width, generation, seed=config.seed, Xtr=Xtr, ytr=ytr,
                        Xv=Xv, yv=yv, steps=config.steps, on_progress=progress)
                    if not math.isfinite(val) or not all(np.isfinite(p).all() for p in weights):
                        raise ValueError("Training returned non-finite result")
                    completed += config.steps
                    candidate = {"width": width, "restart": generation + 1,
                                 "parameters": 4 * width + 1, "validation_mse": val}
                    with self.lock:
                        self.state["candidates"].append(candidate)
                        winner = self.state["winner"]
                        if winner is None or val < winner["validation_mse"]:
                            self.state["winner"] = candidate.copy()
                            self.weights = [p.copy() for p in weights]
            completed_state = self.snapshot()
            completed_state.update(status="completed", active=None)
            if self.models_dir is not None:
                write_checkpoint(self._model_path(completed_state["id"]), completed_state, self.weights)
            if self.state_file is not None:
                write_checkpoint(self.state_file, completed_state, self.weights)
            with self.lock:
                self.state = completed_state
        except Exception as exc:
            with self.lock:
                self.state["status"] = "failed"
                self.state["error"] = str(exc)[:300]
                self.weights = None

    def predict(self, raw):
        if not isinstance(raw, dict) or set(raw) != {"x1", "x2"}:
            raise ValueError("Provide x1 and x2")
        values = [raw["x1"], raw["x2"]]
        if any(type(x) not in (int, float) or not -1 <= x <= 1 for x in values):
            raise ValueError("Inputs must be finite numbers from -1 to 1")
        with self.lock:
            if self.state["status"] != "completed" or self.weights is None:
                raise RuntimeError("Complete training first")
            W1, b1, W2, b2 = self.weights
            prediction = float((np.tanh(np.array([values]) @ W1 + b1) @ W2 + b2)[0, 0])
        if not math.isfinite(prediction):
            raise RuntimeError("Model produced a non-finite prediction")
        target = float(values[0] * values[1])
        return {"prediction": prediction, "target": target,
                "absolute_error": abs(prediction - target)}
