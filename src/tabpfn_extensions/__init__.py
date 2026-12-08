from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tabpfn-extensions")
except PackageNotFoundError:
    __version__ = "0.1.0.dev0"

# Import third party extensions
from tabpfn_common_utils.telemetry.interactive import opt_in

from .embedding import TabPFNEmbedding
from .hurdle import AutoHurdleRegressor
from .image import ImageTransformer, TabPFNWithImages
from .many_class import ManyClassClassifier
from .monotone import MonotoneTabPFNClassifier, MonotoneTabPFNRegressor
from .unsupervised import TabPFNUnsupervisedModel

# Import utilities and wrapped TabPFN classes
from .utils import TabPFNClassifier, TabPFNRegressor, is_tabpfn, set_backend

__all__ = [
    "AutoHurdleRegressor",
    "TabPFNClassifier",
    "TabPFNRegressor",
    "is_tabpfn",
    "set_backend",
    "TabPFNEmbedding",
    "ImageTransformer",
    "TabPFNWithImages",
    "ManyClassClassifier",
    "MonotoneTabPFNClassifier",
    "MonotoneTabPFNRegressor",
    "TabPFNUnsupervisedModel",
]

# Prompt the user to opt in for our newsletter
opt_in()
