// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.TestUtils.MPSPreparationTests {
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;

    operation TestMarkAllOnes(qs : Qubit[], flag : Qubit) : Unit is Adj {
        Controlled X(qs, flag);
    }

    /// Returns an operation that applies `op` and then its adjoint.
    function TestMakeRoundTripOp(op : Qubit[] => Unit is Adj) : Qubit[] => Unit {
        (qs) => {
            op(qs);
            Adjoint op(qs);
        }
    }

    /// Returns `op` on `[state | phaseGradient]` with its trailing `numGradientQubits` prepared and restored here.
    /// `CircuitComposition.MakeSharedAncillaOp` requires Ctl, which the measurement-based MPS operations lack.
    function TestMakeSharedPhaseGradientOp(op : Qubit[] => Unit is Adj, numGradientQubits : Int) : Qubit[] => Unit {
        (qs) => {
            within {
                PreparePhaseGradientState(qs[Length(qs) - numGradientQubits...]);
            } apply {
                op(qs);
            }
        }
    }
}
