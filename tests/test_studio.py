"""Small, offline integration tests for Studio and its shared trainer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from studio.engine import Config, Experiment
from studio.__main__ import StudioServer
from neuroevolution_ai.training import train_candidate


CONFIG = {"seed": 42, "widths": [8, 16], "restarts": 1, "steps": 50}


def wait_for(experiment):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = experiment.snapshot()
        if status["status"] != "running":
            return status
        time.sleep(0.01)
    raise AssertionError("Training timed out")


class StudioTests(unittest.TestCase):
    def test_strict_config_fields_and_bounds(self):
        for updates in ({"seed": True}, {"seed": -1}, {"widths": []},
                        {"widths": [8, 8]}, {"widths": [True]}, {"widths": [64]},
                        {"restarts": 4}, {"steps": 26}, {"steps": 2025},
                        {"steps": 0}, {"unknown": 1}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                Config.parse(CONFIG | updates)
        self.assertEqual(Config.parse(CONFIG | {"widths": [16, 8]}).widths, (8, 16))

    def test_real_training_and_selection_reproducible(self):
        config = Config.parse(CONFIG)
        outcomes = []
        for _ in range(2):
            experiment = Experiment()
            experiment.start(config)
            result = wait_for(experiment)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(result["completed_updates"], 100)
            self.assertEqual(result["dataset_sizes"], {"train": 1200, "validation": 300})
            self.assertEqual(len(result["candidates"]), 2)
            self.assertEqual(result["winner"], min(result["candidates"], key=lambda c: c["validation_mse"]))
            self.assertNotIn("test_mse", json.dumps(result))
            prediction = experiment.predict({"x1": 0.5, "x2": -0.5})
            self.assertEqual(prediction["target"], -0.25)
            self.assertTrue(np.isfinite(prediction["prediction"]))
            self.assertEqual(prediction["absolute_error"], abs(prediction["prediction"] + 0.25))
            outcomes.append((result["candidates"], prediction))
        self.assertEqual(outcomes[0], outcomes[1])

    def test_prediction_before_training_and_invalid_values(self):
        experiment = Experiment()
        with self.assertRaises(RuntimeError):
            experiment.predict({"x1": 0, "x2": 1})
        for x in (True, "1", float("nan"), float("inf"), 1.01):
            with self.subTest(x=x), self.assertRaises(ValueError):
                experiment.predict({"x1": x, "x2": 1})

    def test_training_rejects_invalid_checkpoint_interval(self):
        X = np.zeros((2, 2))
        y = np.zeros((2, 1))
        with self.assertRaises(ValueError):
            train_candidate(8, 0, seed=42, Xtr=X, ytr=y, Xv=X, yv=y, steps=1)

    def test_checkpoint_round_trip_preserves_predictions(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "studio.json"
            with StudioServer(0, checkpoint) as server:
                self.assertEqual(server.experiment.snapshot(), {"status": "idle"})
                server.experiment.start(Config.parse(CONFIG))
                expected = wait_for(server.experiment)
                self.assertEqual(expected["status"], "completed", expected)
                inputs = {"x1": 0.5, "x2": -0.5}
                prediction = server.experiment.predict(inputs)

            with StudioServer(0, checkpoint) as restored:
                self.assertEqual(restored.experiment.snapshot(), expected)
                self.assertEqual(restored.experiment.predict(inputs), prediction)

    def test_failed_checkpoint_replacement_preserves_previous_run(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "studio.json"
            experiment = Experiment(checkpoint)
            experiment.start(Config.parse(CONFIG))
            completed = wait_for(experiment)
            self.assertEqual(completed["status"], "completed", completed)
            original = checkpoint.read_bytes()
            with patch("studio.checkpoint.os.replace", side_effect=OSError("could not save")):
                experiment.start(Config.parse(CONFIG | {"seed": 123}))
                failed = wait_for(experiment)
            self.assertEqual(failed["status"], "failed", failed)
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertEqual(list(checkpoint.parent.iterdir()), [checkpoint])
            self.assertEqual(Experiment(checkpoint).snapshot(), completed)

    def test_checkpoint_rejects_bad_version_and_nonfinite_weights(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "studio.json"
            experiment = Experiment(checkpoint)
            experiment.start(Config.parse(CONFIG))
            completed = wait_for(experiment)
            self.assertEqual(completed["status"], "completed", completed)
            original = json.loads(checkpoint.read_text())
            checkpoint.write_text(json.dumps(original | {"version": 999}))
            with self.assertRaisesRegex(ValueError, "version"):
                Experiment(checkpoint)
            original["weights"][0][0][0] = float("inf")
            checkpoint.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                Experiment(checkpoint)

    def test_library_migrates_saves_and_switches_without_training(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "studio.json"
            models = Path(directory) / "models"
            legacy = Experiment(checkpoint)
            first = legacy.start(Config.parse(CONFIG))
            first_state = wait_for(legacy)
            inputs = {"x1": 0.5, "x2": -0.5}
            first_prediction = legacy.predict(inputs)

            experiment = Experiment(checkpoint, models)
            self.assertEqual([row["id"] for row in experiment.models()["models"]], [first])
            second = experiment.start(Config.parse(CONFIG | {"seed": 123}))
            second_state = wait_for(experiment)
            self.assertNotEqual(first_prediction, experiment.predict(inputs))
            self.assertEqual({row["id"] for row in experiment.models()["models"]}, {first, second})
            with self.assertRaises(ValueError):
                experiment.load_model("../studio")
            with self.assertRaises(FileNotFoundError):
                experiment.load_model("0" * 32)
            with patch("studio.engine.train_candidate", side_effect=AssertionError("unexpected training")):
                self.assertEqual(experiment.load_model(first),
                                 {"id": first, "config": CONFIG})
                self.assertEqual(experiment.snapshot(), first_state)
                self.assertEqual(experiment.predict(inputs), first_prediction)
                restored = Experiment(checkpoint, models)
                self.assertEqual(restored.snapshot(), first_state)
                self.assertEqual(restored.load_model(second),
                                 {"id": second, "config": CONFIG | {"seed": 123}})
                self.assertEqual(restored.snapshot(), second_state)

    def test_rename_and_delete_persist_without_recreating_deleted_model(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "studio.json"
            models = Path(directory) / "models"
            experiment = Experiment(checkpoint, models)
            model = experiment.start(Config.parse(CONFIG))
            completed = wait_for(experiment)
            self.assertEqual(completed["status"], "completed", completed)
            prior = experiment.models()["models"][0]
            with self.assertRaises(ValueError):
                experiment.rename_model(model, "  ")
            experiment.rename_model(model, "  Опыт 42  ")
            reopened = Experiment(checkpoint, models)
            renamed = reopened.models()["models"][0]
            self.assertEqual(renamed, prior | {"name": "Опыт 42"})
            self.assertEqual(reopened.snapshot(), completed)
            reopened.delete_model(model)
            self.assertEqual(reopened.snapshot(), {"status": "idle"})
            self.assertEqual(reopened.models()["models"], [])
            self.assertEqual(Experiment(checkpoint, models).snapshot(), {"status": "idle"})
            with self.assertRaises(FileNotFoundError):
                reopened.load_model(model)
            archived = models / ".deleted" / f"{model}.json"
            self.assertTrue(archived.is_file())
            self.assertEqual(reopened.models()["deleted"][0]["id"], model)
            reopened.restore_model(model)
            self.assertFalse(archived.exists())
            self.assertEqual(reopened.models()["deleted"], [])
            restored = Experiment(checkpoint, models)
            self.assertEqual(restored.snapshot(), {"status": "idle"})
            self.assertEqual(restored.models()["models"][0]["name"], "Опыт 42")
            restored.load_model(model)
            self.assertEqual(restored.snapshot(), completed)
            self.assertEqual(Experiment(checkpoint, models).snapshot(), completed)

    def test_portable_model_round_trip_preserves_weights_and_rejects_replacement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = Experiment(root / "source.json", root / "source-models")
            model = source.start(Config.parse(CONFIG))
            completed = wait_for(source)
            self.assertEqual(completed["status"], "completed", completed)
            source.rename_model(model, "Portable")
            doc = source.export_model(model)
            payload = json.dumps(doc).encode()
            target = Experiment(root / "target.json", root / "target-models")
            self.assertEqual(target.import_model(payload), {"id": model})
            self.assertEqual(target.snapshot(), {"status": "idle"})
            self.assertEqual(target.export_model(model), doc)
            with self.assertRaises(RuntimeError):
                target.import_model(payload)
            with self.assertRaises(ValueError):
                target.import_model(json.dumps(completed).encode())
            with self.assertRaises(ValueError):
                target.import_model(b" " * (64 * 1024 + 1))
            self.assertEqual(len(target.models()["models"]), 1)
            target.load_model(model)
            inputs = {"x1": 0.5, "x2": -0.5}
            self.assertEqual(target.predict(inputs), source.predict(inputs))
            target.delete_model(model)
            with self.assertRaises(RuntimeError):
                target.import_model(payload)

    def test_http_lifecycle_and_origin(self):
        with StudioServer(0) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def request(path, data=None, headers=None):
                headers = headers or {}
                body = None if data is None else json.dumps(data).encode()
                if body is not None:
                    headers = {"Content-Type": "application/json"} | headers
                with urlopen(Request(base + path, data=body, headers=headers), timeout=5) as response:
                    return response.status, response.read(), response.headers

            try:
                status, html, _ = request("/")
                self.assertEqual(status, 200)
                self.assertIn(b"NeuroEvolution Studio", html)
                with self.assertRaises(HTTPError) as err:
                    request("/api/start", CONFIG, {"Origin": "https://example.com"})
                self.assertEqual(err.exception.code, 403)
                with self.assertRaises(HTTPError) as err:
                    request("/api/status", headers={"Host": "example.com"})
                self.assertEqual(err.exception.code, 403)
                with self.assertRaises(HTTPError) as err:
                    request("/api/export")
                self.assertEqual(err.exception.code, 409)
                self.assertEqual(request("/api/start", CONFIG)[0], 202)
                result = wait_for(server.experiment)
                self.assertEqual(result["status"], "completed", result)
                status, body, headers = request("/api/export")
                self.assertEqual(status, 200)
                self.assertIn("attachment", headers["Content-Disposition"])
                self.assertEqual(json.loads(body)["winner"], result["winner"])
                self.assertEqual(request("/api/predict", {"x1": 1, "x2": 0})[0], 200)
            finally:
                server.shutdown()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
