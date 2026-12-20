"""TabPOINT: a tabular foundation model for classification and regression (inference package)."""
from .estimators import TabPOINTClassifier, TabPOINTRegressor, load_weights, set_speed_options, warm_up

__version__ = "0.1.0.dev0"
__all__ = ["TabPOINTClassifier", "TabPOINTRegressor", "load_weights", "set_speed_options", "warm_up", "__version__"]
