// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Test-only drivers for `QDKChemistry.Utils.UnaryPhaseEstimation`.
///
/// The Python test layer evaluates this file into a throwaway context (see the
/// `qsharp_test_context` fixture in `tests/conftest.py`); it is never part of the
/// shipped `qdk_chemistry.utils.qsharp` project. Evaluating it onto that project —
/// rather than compiling it as a dependent Q# package — is what keeps the
/// `internal` `ApplySignedPowerSchedule` reachable from here.
namespace QDKChemistry.TestUtils.UnaryPhaseEstimationTests {

    import Std.Arrays.Reversed;
    import Std.Canon.ApplyQFT;
    import Std.Canon.ApplyXorInPlace;
    import Std.Math.AbsI;
    import Std.ResourceEstimation.EnableMemoryComputeArchitecture;
    import Std.ResourceEstimation.LeastRecentlyUsed;
    import Std.StatePreparation.PreparePureStateD;
    import QDKChemistry.Utils.UnaryIteration.AddressQubits;
    import QDKChemistry.Utils.UnaryIteration.UnaryIterationWithControl;
    import QDKChemistry.Utils.UnaryPhaseEstimation.ApplySignedPowerSchedule;
    import QDKChemistry.Utils.UnaryPhaseEstimation.MakeCachedBlockEncodingOp;
    import QDKChemistry.Utils.UnaryPhaseEstimation.MakeUnaryQPECircuit;

    /// Checks the generic schedule against the explicit walk power.
    function TestMakeSignedPowerScheduleAgainstWalkOp(
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        applyReflection : (Qubit[] => Unit is Adj + Ctl),
        numQueries : Int,
        addressValue : Int,
        systemAngle : Double,
    ) : (Qubit[] => Unit) {
        return qs => {
            let numAddressQubits = AddressQubits(numQueries + 1);
            let address = qs[0..numAddressQubits - 1];
            let targets = qs[numAddressQubits...];

            ApplyXorInPlace(addressValue, address);
            Ry(systemAngle, targets[0]);

            ApplySignedPowerSchedule(applyBlockEncoding, applyReflection, numQueries, address, targets);

            let walk = (register) => {
                applyBlockEncoding(register);
                applyReflection(register);
            };
            let power = numQueries - 2 * addressValue;
            for _ in 1..AbsI(power) {
                if power > 0 {
                    Adjoint walk(targets);
                } else {
                    walk(targets);
                }
            }

            ApplyXorInPlace(addressValue, address);
        };
    }

    operation TestSignedPowerScheduleResources(numQueries : Int, useOptimizedSchedule : Bool) : Unit {
        let numAddressQubits = AddressQubits(numQueries + 1);
        use qs = Qubit[numAddressQubits + 1];
        let address = qs[0..numAddressQubits - 1];
        let targets = qs[numAddressQubits...];
        let applyBlockEncoding = (register) => T(register[0]);
        let applyReflection = (register) => Z(register[0]);

        let block = useOptimizedSchedule
            ? MakeCachedBlockEncodingOp("TestUnaryBlockT", applyBlockEncoding)
            | applyBlockEncoding;
        ApplySignedPowerSchedule(block, applyReflection, numQueries, address, targets);

        ResetAll(qs);
    }

    /// The two SELECT terms of (X + Z)/2 and a reflection on the single index qubit.
    operation TestSignedPowerScheduleMemoryTraffic(
        numQueries : Int,
        computeCapacity : Int,
        useFactory : Bool
    ) : Unit {
        let applyBlockEncoding = (register) => {
            within {
                X(register[1]);
            } apply {
                CNOT(register[1], register[0]);
            }
            CZ(register[1], register[0]);
        };
        let applyReflection = (register) => Z(register[1]);
        if useFactory {
            let noop = QDKChemistry.Utils.PrepSelPrep.NoOpPrepare;
            let _ = MakeUnaryQPECircuit(
                noop, applyBlockEncoding, applyReflection, noop, noop, numQueries, 1, 1, 0, false, false, computeCapacity
            );
        } else {
            if computeCapacity > 0 {
                EnableMemoryComputeArchitecture(computeCapacity, LeastRecentlyUsed());
            }
            use phase = Qubit[AddressQubits(numQueries + 1)];
            use targets = Qubit[2];
            UnaryIterationWithControl(Reversed(phase), numQueries + 1, (slot, selected) => {
                within {
                    X(selected);
                } apply {
                    CZ(selected, targets[1]);
                }
                if slot < numQueries {
                    applyBlockEncoding(targets);
                }
            });
            Adjoint ApplyQFT(phase);
            for q in phase {
                let _ = MResetZ(q);
            }
            ResetAll(targets);
        }
    }

    /// Runs `MakeUnaryQPECircuit` on a synthetic one-qubit walk with an exact eigenphase.
    operation TestRunSyntheticWalkQpe(numQueries : Int, theta : Double, systemAngle : Double, window : Double[]) : Result[] {
        return MakeUnaryQPECircuit(
            (systems) => Ry(systemAngle, systems[0]),
            (qubits) => {
                Rz(-theta, qubits[0]);
                X(qubits[0]);
                Rz(theta, qubits[0]);
            },
            (qubits) => X(qubits[0]),
            PreparePureStateD(window, _),
            QDKChemistry.Utils.PrepSelPrep.NoOpPrepare,
            numQueries,
            1,
            0,
            0,
            false,
            false,
            -1
        );
    }
}
