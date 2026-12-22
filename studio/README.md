# NeuroEvolution Studio

Local browser application for the NumPy research project.

From repository root, with Python and the project's dependencies installed:

```bash
python -m pip install -r requirements.txt
python -m studio
```

Open http://127.0.0.1:8765 on the **same computer**. Stop with Ctrl+C.
Use `python -m studio --port 8766` if needed.

Select a seed, widths, restarts and steps, start training, compare validation MSE
and inspect a model's prediction for two inputs. The JSON export contains the
configuration, versions, validation scores and last candidate's progress. The
model stays in memory; this prototype does not save weights or reload results.

Studio uses the same NumPy training kernel as `train.py`. Its independent
experiments use 1200 training and 300 validation examples and never compute
held-out test metrics. The original CLI benchmark continues to use its original
split, fixed seed, checkpoint selection, artifact format and quality gate.
Widths are compared at the same gradient step count, not equal FLOP budgets.

This is a local research prototype, not a hosted service, an LLM, or a full
evolutionary engine. The server binds to loopback only, allows one bounded
training job at a time, and makes no external API calls. Do not expose it to
the internet. Python/NumPy/platform differences can affect numeric results.
