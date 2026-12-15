from __future__ import annotations

from typing import Any

from apdo.errors import (
    IntegrationError,
    IntegrationUnavailableError,
    UnsupportedIntegrationError,
)

from ._compat import INTEGRATION_PROTOCOL_VERSION, MEASUREMENT_SCOPE, IntegrationResult

__all__ = [
    "INTEGRATION_PROTOCOL_VERSION",
    "MEASUREMENT_SCOPE",
    "IntegrationError",
    "IntegrationResult",
    "IntegrationUnavailableError",
    "UnsupportedIntegrationError",
    "optimize_datamodule",
    "optimize_training_arguments",
    "profile_datamodule",
    "profile_training_arguments",
]


def __getattr__(name: str) -> Any:
    if name == "optimize_datamodule":
        from .lightning import optimize_datamodule

        return optimize_datamodule
    if name == "optimize_training_arguments":
        from .transformers import optimize_training_arguments

        return optimize_training_arguments
    if name == "profile_datamodule":
        from .lightning import profile_datamodule

        return profile_datamodule
    if name == "profile_training_arguments":
        from .transformers import profile_training_arguments

        return profile_training_arguments
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
