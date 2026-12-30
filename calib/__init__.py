"""Stage 1: Multi-domain calibration corpus construction and routing activation capture."""
from .collector import PyTorchCollector, collect_from_module
from .corpus import DomainSpec, build_multidomain_corpus, iter_corpus_rows, validate_acts_dir
from .recorder import RoutingRecorder

__all__ = [
    "DomainSpec",
    "PyTorchCollector",
    "RoutingRecorder",
    "build_multidomain_corpus",
    "collect_from_module",
    "iter_corpus_rows",
    "validate_acts_dir",
]
