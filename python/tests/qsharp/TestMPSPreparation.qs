// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.TestUtils.MPSPreparationTests {
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;

    /// Returns `op` on `[state | phaseGradient]` with its trailing `numGradientQubits` prepared and restored here.
    function TestMakeSharedPhaseGradientOp(op : Qubit[] => Unit, numGradientQubits : Int) : Qubit[] => Unit {
        (qs) => {
            within {
                PreparePhaseGradientState(qs[Length(qs) - numGradientQubits...]);
            } apply {
                op(qs);
            }
        }
    }
}
