import io
import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from ..boosting import GradientBoostingMSE
from ..random_forest import RandomForestMSE
from .schemas import (ConvergenceHistoryResponse, ExistingExperimentsResponse, ExperimentConfig,
                      NeedsTrainingResponse)
app = FastAPI()
SEED = 67
MODELS = {"Random Forest": RandomForestMSE, "Gradient Boosting": GradientBoostingMSE}


def get_runs_dir() -> Path:
    """Return the directory where experiments are stored."""
    return Path.cwd() / "runs"


def load_config(path: Path) -> ExperimentConfig:
    """Read the experiment config from its directory."""
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Experiment {path.name} not found")

    try:
        config = ExperimentConfig.model_validate_json((path / "config.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValidationError) as error:
        raise HTTPException(status_code=500, detail="Cannot read the config") from error

    return config


def to_tree_max_features(max_features: str | int | float) -> str | int | float | None:
    """Convert max_features from the web interface to the DecisionTreeRegressor format."""
    if max_features == "all":
        return None

    return max_features


@app.get("/existing_experiments/")
async def existing_experiments() -> ExistingExperimentsResponse:
    """
    Get information about existing experiments.

    This endpoint scans the directory where experiments are stored and returns a list of
    existing experiments along with their absolute paths. Each experiment is stored as
    a directory in the host filesystem.

    Returns:
        ExistingExperimentsResponse: A response containing the location of the experiments
        directory, absolute paths of the experiment directories, and the names of the experiments.
    """
    path = get_runs_dir()
    response = ExistingExperimentsResponse(location=path)
    if not path.exists():
        return response
    response.abs_paths = [obj for obj in path.iterdir() if obj.is_dir()]
    response.experiment_names = [filepath.stem for filepath in response.abs_paths]
    return response


@app.post("/register_experiment")
def register_experiment(
    config: Annotated[str, Form()],
    train_file: Annotated[UploadFile, File()],
) -> ExperimentConfig:
    """Register a new experiment: save its config and training data to the runs directory."""

    try:
        experiment_config = ExperimentConfig.model_validate_json(config)

    except ValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    path = get_runs_dir() / experiment_config.name

    if path.exists():
        raise HTTPException(status_code=400, detail=f"Experiment {experiment_config.name} already exists")

    data = train_file.file.read()

    try:
        columns = pd.read_csv(io.BytesIO(data), nrows=0).columns
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise HTTPException(status_code=400, detail="Cannot read the CSV file") from error

    if experiment_config.target_column not in columns:
        raise HTTPException(status_code=400,
                            detail=f"Column {experiment_config.target_column} not found in the file")

    path.mkdir(parents=True)
    (path / "config.json").write_text(experiment_config.model_dump_json(), encoding="utf-8")
    (path / "train.csv").write_bytes(data)

    return experiment_config


@app.get("/load_experiment_config")
def load_experiment_config(experiment_name: Annotated[str, Query()]) -> ExperimentConfig:
    """Return the config of an existing experiment."""

    return load_config(get_runs_dir() / experiment_name)


@app.get("/needs_training")
def needs_training(experiment_name: Annotated[str, Query()]) -> NeedsTrainingResponse:
    """Check whether the model of the experiment has not been trained yet."""
    path = get_runs_dir() / experiment_name

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_name} not found")

    return NeedsTrainingResponse(response=not (path / "model").exists())


@app.post("/train_model")
def train_model(experiment_name: Annotated[str, Query()]) -> ExperimentConfig:
    """Train the model of the experiment and save it with its learning curves."""
    path = get_runs_dir() / experiment_name
    config = load_config(path)

    if (path / "model").exists():
        raise HTTPException(status_code=400, detail=f"Experiment {experiment_name} is already trained")

    data = pd.read_csv(path / "train.csv")
    y = data[config.target_column].to_numpy(dtype=np.float64)
    features_df = data.drop(columns=[config.target_column]).select_dtypes(include="number")

    features = list(features_df.columns)
    X = features_df.to_numpy(dtype=np.float64)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)

    model = MODELS[config.ml_model](config.n_estimators, {
        "max_depth": config.max_depth,
        "max_features": to_tree_max_features(config.max_features),
    })
    history = model.fit(X_train, y_train, X_val, y_val)

    (path / "features.json").write_text(json.dumps(features), encoding="utf-8")
    (path / "history.json").write_text(json.dumps({key: history[key] for key in ("train", "val")}),
                                       encoding="utf-8")
    model.dump(str(path / "model"))

    return config


@app.get("/convergence_history")
def convergence_history(experiment_name: Annotated[str, Query()]) -> ConvergenceHistoryResponse:
    """Return the learning curves of a trained experiment."""
    path = get_runs_dir() / experiment_name

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Experiment {path.name} not found")

    if not (path / "history.json").exists():
        raise HTTPException(status_code=400, detail=f"Experiment {path.name} is not trained yet")

    try:
        history = ConvergenceHistoryResponse.model_validate_json((path / "history.json").read_text(encoding="utf-8"))
    except ValidationError as error:
        raise HTTPException(status_code=500, detail="Cannot read the history") from error

    return history


@app.post("/predict")
def predict(experiment_name: Annotated[str, Query()], test_file: Annotated[UploadFile, File()]) -> list[float]:
    """Predict the target for objects from the uploaded CSV file with the trained model."""
    path = get_runs_dir() / experiment_name
    config = load_config(path)

    if not (path / "model").exists():
        raise HTTPException(status_code=400, detail=f"Experiment {experiment_name} is not trained yet")

    features = json.loads((path / "features.json").read_text(encoding="utf-8"))
    data = pd.read_csv(test_file.file)

    missing = [column for column in features if column not in data.columns]

    if missing:
        raise HTTPException(status_code=400, detail=f"Columns not found in the file: {missing}")

    model = MODELS[config.ml_model].load(str(path / "model"))
    return model.predict(data[features].to_numpy(dtype=np.float64)).tolist()
