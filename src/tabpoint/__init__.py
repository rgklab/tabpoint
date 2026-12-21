"""TabPOINT: a tabular foundation model for classification and regression (inference package)."""
from .estimators import TabPOINTClassifier, TabPOINTRegressor, load_weights, set_speed_options, speed_status, warm_up

__version__ = "0.1.0"
__all__ = ["TabPOINTClassifier", "TabPOINTRegressor", "load_weights", "set_speed_options", "speed_status", "warm_up", "__version__"]
