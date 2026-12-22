"""Regression tests for the cache-aware Q# table lookup."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import pytest


class TestTableLookup:
    """Keep the vendored lookup equivalent to the standard-library operation."""

    @pytest.mark.parametrize(
        ("controls_on", "address_on"),
        [
            ([], [False, False, False]),
            ([True], [True, False, False]),
            ([True, True, True], [False, True, True]),
            ([True, False, True], [True, True, False]),
        ],
    )
    def test_simulation_matches_std(self, qsharp_test_utils, controls_on, address_on):
        """Zero, one, and multiple controls load the same data and preserve disabled controls."""
        operation = qsharp_test_utils.TableLookupTests.TestLookupSimulation
        reference = operation(False, controls_on, address_on)
        actual = operation(True, controls_on, address_on)
        assert actual == reference

    @pytest.mark.parametrize("num_controls", [0, 1, 3])
    def test_cached_logical_counts_match_std(self, qsharp_test_context, qsharp_test_utils, num_controls):
        """Cached logical estimates match Std for zero, one, and multiple controls."""
        operation = qsharp_test_utils.TableLookupTests.TestLookupResourceProbe
        reference = qsharp_test_context.logical_counts(operation, False, num_controls)
        actual = qsharp_test_context.logical_counts(operation, True, num_controls)
        assert actual == reference
