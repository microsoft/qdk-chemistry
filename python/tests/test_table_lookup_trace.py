"""Peak-qubit regression for repeated cache-aware table lookups."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

import pytest

_qre_application = pytest.importorskip("qdk.qre.application")


def test_uncached_peak_qubits_match_native_trace(qsharp_uncached_test_context):
    """An 8-entry plain lookup followed by a controlled lookup allocates every helper."""
    operation = qsharp_uncached_test_context.code.QDKChemistry.TestUtils.TableLookupTests.TestPlainThenControlledLookup
    counts = qsharp_uncached_test_context.logical_counts(operation, True)
    trace = _qre_application.QSharpApplication(operation, (True,), use_trace_backend=True).get_trace()
    assert counts["numQubits"] == trace.total_qubits
