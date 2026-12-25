"""Run with python -m studio; serves only localhost."""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

# Configure before loading NumPy; keep the existing benchmark unaffected.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")
from studio.checkpoint import MAX_BYTES
from studio.engine import Config, Experiment

HTML = Path(__file__).with_name("index.html")


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port=8765, state_file=None, models_dir=None):
        self.experiment = Experiment(state_file, models_dir)
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def _trusted(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        return (self.headers.get("Host") in hosts and
                self.headers.get("Origin") in ({None} | {"http://" + h for h in hosts}))

    def _send(self, status, body, content_type, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, obj, extra=None):
        self._send(status, json.dumps(obj, allow_nan=False).encode(), "application/json", extra)

    def do_GET(self):
        if not self._trusted():
            return self._json(403, {"error": "Local origin required"})
        if self.path == "/":
            return self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self._json(200, self.server.experiment.snapshot())
        if self.path == "/api/models":
            return self._json(200, self.server.experiment.models())
        path, _, query = self.path.partition("?")
        if path == "/api/models/export":
            values = parse_qs(query)
            if set(values) != {"id"} or len(values["id"]) != 1:
                return self._json(400, {"error": "Provide a model ID"})
            model_id = values["id"][0]
            try:
                document = self.server.experiment.export_model(model_id)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)[:300]})
            except FileNotFoundError:
                return self._json(404, {"error": "Saved model not found"})
            except OSError:
                return self._json(500, {"error": "Could not read the model"})
            except RuntimeError as exc:
                return self._json(409, {"error": str(exc)})
            return self._json(200, document, {
                "Content-Disposition": f'attachment; filename="studio-model-{model_id}.json"'
            })
        if self.path == "/api/export":
            state = self.server.experiment.snapshot()
            if state["status"] != "completed":
                return self._json(409, {"error": "Complete training first"})
            return self._json(200, state, {"Content-Disposition": 'attachment; filename="neuroevolution-experiment.json"'})
        self._json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._trusted():
            return self._json(403, {"error": "Local origin required"})
        experiment = self.server.experiment
        actions = {"/api/models/load": (experiment.load_model, {"id"}),
                   "/api/models/rename": (experiment.rename_model, {"id", "name"}),
                   "/api/models/delete": (experiment.delete_model, {"id"}),
                   "/api/models/restore": (experiment.restore_model, {"id"})}
        if self.path not in ("/api/start", "/api/predict", "/api/models/import") and self.path not in actions:
            return self._json(404, {"error": "Not found"})
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Expected application/json")
            n = int(self.headers.get("Content-Length", "0"))
            importing = self.path == "/api/models/import"
            if not 0 < n <= (MAX_BYTES if importing else 4096):
                raise ValueError("Invalid request size")
            raw = self.rfile.read(n)
            if importing:
                return self._json(201, experiment.import_model(raw))
            data = json.loads(raw)
            if self.path == "/api/start":
                self._json(202, {"id": self.server.experiment.start(Config.parse(data))})
            elif self.path in actions:
                action, fields = actions[self.path]
                if not isinstance(data, dict) or set(data) != fields:
                    raise ValueError("Invalid model request")
                args = (data["id"], data["name"]) if "name" in fields else (data["id"],)
                self._json(200, action(*args))
            else:
                self._json(200, self.server.experiment.predict(data))
        except (ValueError, UnicodeError) as exc:
            self._json(400, {"error": str(exc)[:300]})
        except FileNotFoundError:
            self._json(404, {"error": "Saved model not found"})
        except OSError:
            self._json(500, {"error": "Could not read or save the model"})
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})

    def log_message(self, fmt, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--state-file", type=Path, help="Save and reload the last completed run")
    parser.add_argument("--models-dir", type=Path, help="Keep a browser-selectable library of completed runs")
    args = parser.parse_args()
    try:
        studio = StudioServer(args.port, args.state_file, args.models_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with studio as server:
        print(f"NeuroEvolution Studio: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
