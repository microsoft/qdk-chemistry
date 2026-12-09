"""Build QSVT representations from native phases, or synthesize phases for a real polynomial."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from typing import TYPE_CHECKING, Any

from .builder import QSVTBuilder, QSVTBuilderSettings

if TYPE_CHECKING:
    from .phase_synthesis import QSVTPhasePlan, synthesize_qsvt_phases

__all__ = ["QSVTBuilder", "QSVTBuilderSettings", "QSVTPhasePlan", "synthesize_qsvt_phases"]


def __getattr__(name: str) -> Any:
    """Load numerical phase synthesis only for callers requesting it."""
    if name in ("QSVTPhasePlan", "synthesize_qsvt_phases"):
        from . import phase_synthesis  # noqa: PLC0415

        return getattr(phase_synthesis, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
