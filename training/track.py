"""Records each training run and registers the model it made, with MLflow in a local file.

Needs: uv sync --group mlops        Without it, training still works and records nothing.
Look:  uv run --group mlops python -m training.track
Add the runs that were made before tracking existed:
       uv run --group mlops --env-file .env python -m training.track import
"""

import contextlib
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from adrian.settings import ROOT, data_dir, models_dir

IN_USE = "in-use"


def _client():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # nothing leaves this computer
    os.environ.setdefault("DO_NOT_TRACK", "true")
    try:
        import mlflow
    except ImportError:
        return None
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.WARNING)
    where = data_dir()
    mlflow.set_tracking_uri(f"sqlite:///{(where / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("adrian") is None:
        mlflow.create_experiment("adrian", artifact_location=(where / "mlflow").as_uri())
    mlflow.set_experiment("adrian")
    return mlflow


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _commit() -> str:
    done = subprocess.run(  # noqa: S603
        ["git", "describe", "--always", "--dirty"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip() or "unknown"


def track(name: str, params: dict, metrics: dict[str, float], file: Path, **tags: str) -> None:
    """One run, and a new version of `name` that is marked as the one in use."""
    mlflow = _client()
    if mlflow is None:
        print("not recorded: MLflow is not installed (uv sync --group mlops)")
        return
    from mlflow.exceptions import MlflowException

    client = mlflow.MlflowClient()
    marks = {"git": _commit(), "sha256": digest(file), "file": str(file)} | tags
    with mlflow.start_run(run_name=name, tags=marks) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if file.stat().st_size < 20_000_000:  # larger ones stay where they are
            mlflow.log_artifact(str(file))
    with contextlib.suppress(MlflowException):  # it may have earlier versions
        client.create_registered_model(name)
    source = f"{run.info.artifact_uri}/{file.name}"
    version = client.create_model_version(name, source, run.info.run_id, tags=marks)
    client.set_registered_model_alias(name, IN_USE, version.version)
    print(f"recorded {name}, version {version.version}")


def show() -> None:
    mlflow = _client()
    if mlflow is None:
        sys.exit("MLflow is not installed: uv sync --group mlops")
    client = mlflow.MlflowClient()
    for model in client.search_registered_models():
        used = client.get_model_version_by_alias(model.name, IN_USE).version
        for version in client.search_model_versions(f"name='{model.name}'"):
            run = client.get_run(version.run_id)
            file = Path(version.tags["file"])
            same = file.exists() and digest(file) == version.tags["sha256"]
            state = "in use" if version.version == used else "older"
            if version.version == used and not same:
                state = "IN USE, BUT THE FILE HAS CHANGED"
            scores = " ".join(f"{k}={v:.3g}" for k, v in sorted(run.data.metrics.items()))
            print(f"{model.name} v{version.version} [{state}] {version.tags['git']} {scores}")


def bring_in() -> None:
    """Runs recorded in the training.json that fine-tuning leaves beside each model."""
    for card in sorted(models_dir().glob("*/seed-*/training.json"), reverse=True):
        facts = json.loads(card.read_text(encoding="utf-8"))
        last = facts.pop("history")[-1]
        name = f"distilbert-{card.parent.parent.name}"
        file = card.parent / "model.safetensors"
        track(name, facts, last, file, git="not recorded", added="after training")


if __name__ == "__main__":
    bring_in() if sys.argv[1:] == ["import"] else show()
