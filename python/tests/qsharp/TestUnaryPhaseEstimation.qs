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
    import QDKChemistry.Utils.UnaryPhaseEstimation.ApplySignedPowerSchedule;
    import QDKChemistry.Utils.UnaryPhaseEstimation.ApplySignedPowerScheduleDirect;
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

        if useOptimizedSchedule {
            ApplySignedPowerSchedule(applyBlockEncoding, applyReflection, numQueries, address, targets);
        } else {
            ApplySignedPowerScheduleDirect(applyBlockEncoding, applyReflection, numQueries, address, targets);
        }

        ResetAll(qs);
    }

    /// Compare the placement-enabled factory against a traversal with one action at each leaf.
    operation TestSignedPowerScheduleMemoryTraffic(
        numQueries : Int,
        computeCapacity : Int,
        approximateCaching : Bool,
        useFactory : Bool
    ) : Unit {
        let applyBlockEncoding = (register) => T(register[0]);
        let applyReflection = (register) => Z(register[0]);
        if useFactory {
            let noop = QDKChemistry.Utils.PrepSelPrep.NoOpPrepare;
            let _ = MakeUnaryQPECircuit(
                noop, applyBlockEncoding, applyReflection, noop, noop, numQueries, 1, 0, 0, false, false, computeCapacity, approximateCaching, "TestBlockEncoding"
            );
        } else {
            EnableMemoryComputeArchitecture(computeCapacity, LeastRecentlyUsed());
            use phase = Qubit[AddressQubits(numQueries + 1)];
            use targets = Qubit[1];
            ApplySignedPowerScheduleDirect(applyBlockEncoding, applyReflection, numQueries, Reversed(phase), targets);
            Adjoint ApplyQFT(phase);
            for q in phase {
                let _ = MResetZ(q);
            }
            ResetAll(targets);
        }
    }

    /// Runs the factory on two block encodings of one width, with one and with two T gates.
    operation TestBlockEncodingsOfOneWidth(numQueries : Int, computeCapacity : Int) : Unit {
        let applyReflection = (register) => Z(register[0]);
        let noop = QDKChemistry.Utils.PrepSelPrep.NoOpPrepare;
        let _ = MakeUnaryQPECircuit(
            noop, (register) => T(register[0]), applyReflection, noop, noop, numQueries, 1, 0, 0, false, false, computeCapacity, true, "TestOneT"
        );
        let _ = MakeUnaryQPECircuit(
            noop, (register) => { T(register[0]); T(register[0]); }, applyReflection, noop, noop, numQueries, 1, 0, 0, false, false, computeCapacity, true, "TestTwoT"
        );
    }

    /// A self-inverse stand-in for a block encoding that measures two qubits and applies Clifford corrections.
    operation TestMeasuringBlock(register : Qubit[]) : Unit is Adj {
        body ... {
            T(register[0]);
            for _ in 1..2 {
                use helper = Qubit();
                H(helper);
                if MResetZ(helper) == One {
                    Z(register[0]);
                }
            }
        }
        adjoint self;
    }

    /// Runs the factory on `TestMeasuringBlock`.
    operation TestMeasuringBlockEncoding(numQueries : Int, computeCapacity : Int, approximateCaching : Bool) : Unit {
        let applyReflection = (register) => Z(register[0]);
        let noop = QDKChemistry.Utils.PrepSelPrep.NoOpPrepare;
        let _ = MakeUnaryQPECircuit(
            noop, TestMeasuringBlock, applyReflection, noop, noop, numQueries, 1, 0, 0, false, false, computeCapacity, approximateCaching, "TestMeasuringBlockEncoding"
        );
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
            -1,
            false,
            "TestBlockEncoding"
        );
    }
}
