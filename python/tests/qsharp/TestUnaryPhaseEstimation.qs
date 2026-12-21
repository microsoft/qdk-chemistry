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

    import Std.Canon.ApplyXorInPlace;
    import Std.Math.AbsI;
    import Std.StatePreparation.PreparePureStateD;
    import QDKChemistry.Utils.UnaryIteration.AddressQubits;
    import QDKChemistry.Utils.UnaryPhaseEstimation.ApplySignedPowerSchedule;
    import QDKChemistry.Utils.UnaryPhaseEstimation.MakeUnaryQPECircuit;
    import QDKChemistry.Utils.UnaryPhaseEstimation.MakeUnaryQPECircuitWithCacheNamespace;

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

            ApplySignedPowerSchedule(
                "TestSignedPowerSchedule",
                applyBlockEncoding,
                applyReflection,
                numQueries,
                address,
                targets
            );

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

    operation TestSignedPowerScheduleResources(numQueries : Int) : Unit {
        let numAddressQubits = AddressQubits(numQueries + 1);
        use qs = Qubit[numAddressQubits + 1];
        let address = qs[0..numAddressQubits - 1];
        let targets = qs[numAddressQubits...];
        let applyBlockEncoding = (register) => T(register[0]);
        let applyReflection = (register) => Z(register[0]);

        ApplySignedPowerSchedule("TestSignedPowerSchedule", applyBlockEncoding, applyReflection, numQueries, address, targets);

        ResetAll(qs);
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

    operation TestDistinctUnaryCaches() : Unit {
        let window = [1.0, 0.0, 0.0, 0.0];
        let reflection = (register) => X(register[0]);

        let first = MakeUnaryQPECircuitWithCacheNamespace(
            (register) => (),
            (register) => T(register[0]),
            reflection,
            PreparePureStateD(window, _),
            QDKChemistry.Utils.PrepSelPrep.NoOpPrepare,
            2,
            1,
            0,
            0,
            false,
            false,
            -1,
            "FirstWalk"
        );
        let second = MakeUnaryQPECircuitWithCacheNamespace(
            (register) => (),
            (register) => {
                T(register[0]);
                T(register[0]);
            },
            reflection,
            PreparePureStateD(window, _),
            QDKChemistry.Utils.PrepSelPrep.NoOpPrepare,
            2,
            1,
            0,
            0,
            false,
            false,
            -1,
            "SecondWalk"
        );
    }
}
