import pandas as pd

from ...core.config import settings


def load_dataset() -> pd.DataFrame:
    """
    Load the evaluation dataset as a pandas DataFrame.
    """
    path = settings.dataset_path
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Please create it with columns ['section_number', 'content']."
        )
    return pd.read_csv(path)
