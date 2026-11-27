from pathlib import Path

from pydantic import BaseModel


class ExistingExperimentsResponse(BaseModel):
    """
    Response model for existing experiments.

    Attributes:
        location (Path): The directory path where the experiments are stored.
        experiment_names (list[str]): A list of names of the existing experiments. Defaults to an empty list.
        abs_paths (list[Path]): A list of absolute paths to the experiment directories. Defaults to an empty list.
    """

    location: Path
    experiment_names: list[str] = []
    abs_paths: list[Path] = []


class ExperimentConfig(BaseModel):
    """Config of a single experiment chosen by the user in the web interface."""

    name: str
    ml_model: str
    n_estimators: int
    max_depth: int
    max_features: str | int | float
    target_column: str


class ConvergenceHistoryResponse(BaseModel):
    """Learning curves of a trained model: RMSLE after each tree."""

    train: list[float]
    val: list[float] | None = None


class NeedsTrainingResponse(BaseModel):
    """Whether the model of the experiment still has to be trained."""

    response: bool
