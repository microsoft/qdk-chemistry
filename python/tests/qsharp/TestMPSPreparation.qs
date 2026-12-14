// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.TestUtils.MPSPreparationTests {
    import QDKChemistry.Utils.MPSStatePrep.MPSSequential;
    import QDKChemistry.Utils.MPSStatePrep.MPSSequentialParams;
    import QDKChemistry.Utils.MPSStatePrep.MPSSparse;
    import QDKChemistry.Utils.MPSStatePrep.MPSSparseParams;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;

    /// Returns `MPSSequential` on [state | bond] with its own phase gradient, leaving the bond register exposed.
    function TestMakeMPSSequentialOp(params : MPSSequentialParams) : Qubit[] => Unit {
        (qs) => {
            let numState = params.numQubitsPerSite * params.numSites;
            use phaseGradient = Qubit[params.rotationBitPrecision];
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                MPSSequential(params, qs[...numState - 1], qs[numState...], phaseGradient);
            }
        }
    }

    /// Returns `MPSSparse` on [state | bond] with its own phase gradient, leaving the bond register exposed.
    function TestMakeMPSSparseOp(params : MPSSparseParams) : Qubit[] => Unit {
        (qs) => {
            let numState = params.numQubitsPerSite * params.numSites;
            use phaseGradient = Qubit[params.rotationBitPrecision];
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                MPSSparse(params, qs[...numState - 1], qs[numState...], phaseGradient);
            }
        }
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
