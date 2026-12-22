"""Regression tests for the cache-aware Q# table lookup."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import numpy as np
import pytest
from qdk.test_utils import dump_operation_on_state


class TestTableLookup:
    """Keep the vendored lookup equivalent to the standard-library operation."""

    @pytest.mark.parametrize(
        ("controls_on", "address_on"),
        [
            ([], [True, True, False]),
            ([True], [True, False, False]),
            ([True, True], [False, True, False]),
            ([True, True, True], [True, False, True]),
            ([True, False, True], [True, True, False]),
        ],
    )
    def test_simulation_matches_std(self, qsharp_test_utils, controls_on, address_on):
        """Zero, one, and multiple controls load the same data and preserve disabled controls."""
        operation = qsharp_test_utils.TableLookupTests.TestLookupSimulation
        reference = operation(False, controls_on, address_on)
        actual = operation(True, controls_on, address_on)
        assert actual == reference

    @pytest.mark.parametrize("num_controls", [0, 1, 2, 3])
    @pytest.mark.parametrize("inverse", [False, True], ids=["lookup", "unlookup"])
    def test_superposition_matches_std(self, qsharp_test_context, qsharp_test_utils, num_controls, inverse):
        """Compare relative phases across every address and control pattern, up to a global phase."""
        make_op = qsharp_test_utils.TableLookupTests.TestMakeSuperposedLookup
        reference, actual = (
            dump_operation_on_state(
                make_op(local, num_controls, inverse), num_controls + 5, context=qsharp_test_context
            )
            for local in (False, True)
        )
        assert abs(np.vdot(reference, actual)) == pytest.approx(1.0, abs=1e-10)

    @pytest.mark.parametrize("num_controls", [0, 1, 2, 3])
    @pytest.mark.parametrize("inverse", [False, True], ids=["lookup", "unlookup"])
    def test_cached_logical_counts_match_std(self, qsharp_test_context, qsharp_test_utils, num_controls, inverse):
        """Compare the cached cost of each specialization without charging for input preparation."""
        operation = qsharp_test_utils.TableLookupTests.TestLookupResourceProbe
        reference = qsharp_test_context.logical_counts(operation, False, num_controls, inverse)
        actual = qsharp_test_context.logical_counts(operation, True, num_controls, inverse)
        assert actual == reference
