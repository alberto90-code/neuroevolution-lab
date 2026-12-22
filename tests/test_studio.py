"""Small, offline integration tests for Studio and its shared trainer."""
import json
import threading
import time
import unittest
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
