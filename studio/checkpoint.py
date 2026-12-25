"""Store the most recent completed Studio experiment as a versioned JSON file."""
import json
import math
import os
from tempfile import NamedTemporaryFile

import numpy as np


MAX_BYTES = 64 * 1024
FORMAT_VERSION = 1


def checkpoint_document(state, weights):
    return {"version": FORMAT_VERSION, "experiment": state,
            "weights": [array.tolist() for array in weights]}


def write_checkpoint(path, state, weights):
    raw = json.dumps(checkpoint_document(state, weights), allow_nan=False).encode("utf-8")
    if len(raw) > MAX_BYTES:
        raise ValueError("Studio checkpoint is too large")
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent,
                                prefix=f".{path.name}.", delete=False) as stream:
            temporary = stream.name
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def read_checkpoint(path, parse_config):
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except FileNotFoundError:
        if not path.parent.is_dir():
            raise
        return None
    return decode_checkpoint(raw, parse_config)


def decode_checkpoint(raw, parse_config):
    if len(raw) > MAX_BYTES:
        raise ValueError("Studio checkpoint is too large")
    try:
        doc = json.loads(raw)
        version = doc["version"]
        if type(version) is not int or version != FORMAT_VERSION:
            raise ValueError("Unsupported Studio checkpoint version")
        state = doc["experiment"]
        config = parse_config(state["config"])
        validate_experiment(state, config)
        if "model_name" in state and not valid_model_name(state["model_name"]):
            raise ValueError("Invalid checkpoint model name")
        if "model_saved_at" in state and not valid_mse(state["model_saved_at"]):
            raise ValueError("Invalid checkpoint save time")
        json.dumps(state, allow_nan=False)
        width = state["winner"]["width"]
        shapes = ((2, width), (1, width), (width, 1), (1, 1))
        weights = []
        for raw_array, shape in zip(doc["weights"], shapes, strict=True):
            array = np.asarray(raw_array)
            if array.shape != shape or array.dtype.kind not in "iuf":
                raise ValueError("Invalid checkpoint weights")
            array = array.astype(np.float64)
            if not np.isfinite(array).all():
                raise ValueError("Non-finite checkpoint weights")
            weights.append(array)
    except (KeyError, TypeError, OverflowError, RecursionError, ValueError) as exc:
        raise ValueError(f"Invalid Studio checkpoint: {exc}") from exc
    return state, weights


def validate_experiment(state, config):
    runs = [(width, restart) for restart in range(1, config.restarts + 1)
            for width in config.widths]
    updates = len(runs) * config.steps
    if (state["status"] != "completed" or state["active"] is not None
            or not isinstance(state["id"], str) or not state["id"]
            or state["completed_updates"] != updates or state["total_updates"] != updates):
        raise ValueError("Expected a complete Studio experiment")

    candidates = state["candidates"]
    for row, (width, restart) in zip(candidates, runs, strict=True):
        if (type(row["width"]) is not int or row["width"] != width
                or type(row["restart"]) is not int or row["restart"] != restart
                or row["parameters"] != 4 * width + 1
                or not valid_mse(row["validation_mse"])):
            raise ValueError("Invalid checkpoint candidate")
    winner = min(candidates, key=lambda row: row["validation_mse"])
    if state["winner"] != winner or type(state["winner"]["width"]) is not int:
        raise ValueError("Invalid checkpoint winner")
    for point, step in zip(state["history"], range(25, config.steps + 1, 25), strict=True):
        if point["step"] != step or not valid_mse(point["validation_mse"]):
            raise ValueError("Invalid checkpoint validation history")


def valid_mse(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0

def valid_model_name(name):
    return isinstance(name, str) and 1 <= len(name.strip()) <= 80 and name.strip().isprintable()
