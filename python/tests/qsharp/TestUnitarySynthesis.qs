// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.TestUtils.UnitarySynthesisTests {
    import Std.Arrays.IndexRange;
    import Std.Math.MaxI;
    import QDKChemistry.Utils.IsometrySynthesis.ApplyPermutationDeferred;
    import QDKChemistry.Utils.IsometrySynthesis.PermutationData;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;
    import QDKChemistry.Utils.UnitarySynthesis.ApplyMultiplexedRyDeferred;
    import QDKChemistry.Utils.UnitarySynthesis.ApplyRealUnitaryViaGivens;
    import QDKChemistry.Utils.UnitarySynthesis.ApplySignTable;
    import QDKChemistry.Utils.UnitarySynthesis.GivensDecomposition;
    import QDKChemistry.Utils.UnitarySynthesis.LoadWordDeferred;
    import QDKChemistry.Utils.UnitarySynthesis.QuantizeGivensDecomposition;

    /// Returns an operation that prepares Ry(prepAngles) and applies |i⟩ → |permutation[i]⟩, or its inverse.
    function TestMakePermutationOp(permutation : Int[], prepAngles : Double[], maxSwapBits : Int, inverse : Bool) : Qubit[] => Unit {
        (qs) => {
            for k in IndexRange(prepAngles) {
                Ry(prepAngles[k], qs[k]);
            }
            let (forwardData, inverseData) = PermutationData(permutation, Length(qs));
            let (data, undo) = inverse ? (inverseData, forwardData) | (forwardData, inverseData);
            let signs = ApplyPermutationDeferred(data, undo, maxSwapBits, qs, [false, size = Length(permutation)]);
            ApplySignTable(signs, qs);
        }
    }

    /// Sets the controls, prepares Ry(prepAngles) and applies `givens` on [controls | target].
    function TestMakeGivensOp(
        givens : GivensDecomposition,
        prepAngles : Double[],
        controlBits : Bool[],
        rotationBits : Int,
        maxSwapBits : Int,
    ) : Qubit[] => Unit {
        (qs) => {
            let numControls = Length(controlBits);
            let controls = qs[...numControls - 1];
            let target = qs[numControls...];
            for k in IndexRange(controlBits) {
                if controlBits[k] {
                    X(controls[k]);
                }
            }
            for k in IndexRange(prepAngles) {
                Ry(prepAngles[k], target[k]);
            }
            let numAddresses = 1 <<< MaxI(0, Length(target) - 1);
            use phaseGradient = Qubit[rotationBits];
            use angleReg = Qubit[rotationBits];
            let quantized = QuantizeGivensDecomposition(givens, numAddresses, rotationBits, maxSwapBits);
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                ApplyRealUnitaryViaGivens(quantized, controls, target, phaseGradient, angleReg);
            }
        }
    }

    /// Trace a deferred load at a fixed swap width, without the phase-gradient addition.
    operation TestDeferredLoadResourceProbe(words : Bool[][], width : Int, numControls : Int, numAddress : Int) : Unit {
        use (address, controls, target) = (Qubit[numAddress], Qubit[numControls], Qubit[Length(words[0])]);
        let _ = LoadWordDeferred(words, width, address, controls, target);
        ResetAll(target);
    }

    /// Trace a deferred rotation without the final sign correction.
    operation TestMultiplexedRyResourceProbe(words : Bool[][], maxSwapBits : Int, numControls : Int, numAddress : Int) : Unit {
        let bits = Length(words[0]);
        use (address, controls, target) = (Qubit[numAddress], Qubit[numControls], Qubit());
        use (phaseGradient, angleReg) = (Qubit[bits], Qubit[bits]);
        let _ = ApplyMultiplexedRyDeferred(words, maxSwapBits, address, controls, target, phaseGradient, angleReg);
    }
}
