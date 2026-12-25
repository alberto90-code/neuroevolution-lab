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
model stays in memory by default. To save and reload the last completed run,
pass a path in an existing directory:

```bash
python -m studio --state-file ./studio-checkpoint.json
```

On restart, use the same path to restore validation results and predictions
without retraining. A new successful run replaces the file atomically. An
interrupted or failed run leaves the previous checkpoint available for restart.
The checkpoint includes the winner's weights. The browser's JSON export
continues to contain experiment metrics only.

Pass a separate model library directory to keep the winning model of each
completed experiment and select it from **Сохранённые модели** in the browser:

```bash
python -m studio --state-file ./studio-checkpoint.json --models-dir ./studio-models
```

Studio adds an existing checkpoint to the library on first launch. Selecting a
saved model restores its results and makes it the active model after a restart.
Previous models remain in the library. Model switching is unavailable during
training.

Use **Название модели** to rename a saved model, or **Удалить модель** to
remove it from the list. Deleting the active model clears its selection.
Open **Недавно удалённые**, select a checkpoint and click
**Восстановить модель** to return it to the saved models list. To make
it active, select it in that list and click **Загрузить модель**.
Deleted checkpoints are kept in `.deleted` inside the model directory.

**Скачать модель JSON** exports the selected checkpoint, including weights,
name, and experiment results. Choose that file under **Файл модели JSON** and
click **Импортировать модель** to add it to another library without training.
Then select **Загрузить модель** to activate it. Existing IDs, including
deleted models, are preserved. The separate metrics-only JSON export does
not contain weights and cannot be imported as a model.

Studio uses the same NumPy training kernel as `train.py`. Its independent
experiments use 1200 training and 300 validation examples and never compute
held-out test metrics. The original CLI benchmark continues to use its original
split, fixed seed, checkpoint selection, artifact format and quality gate.
Widths are compared at the same gradient step count, not equal FLOP budgets.

This is a local research prototype, not a hosted service, an LLM, or a full
evolutionary engine. The server binds to loopback only, allows one bounded
training job at a time, and makes no external API calls. Do not expose it to
the internet. Python/NumPy/platform differences can affect numeric results.
