// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Test-only drivers for `QDKChemistry.Utils.PrepSelPrep`.
///
/// The Python test layer evaluates this file into a throwaway context (see the
/// `qsharp_test_context` fixture in `tests/conftest.py`); it is never part of the
/// shipped `qdk_chemistry.utils.qsharp` project.
namespace QDKChemistry.TestUtils.PrepSelPrepTests {

    import QDKChemistry.Utils.CircuitComposition.MakeRepeatedOp;
    import QDKChemistry.Utils.Loop.BeginEstimateCaching;
    import QDKChemistry.Utils.Loop.EndEstimateCaching;
    import QDKChemistry.Utils.PrepSelPrep.MakePrepSelPrepOp;
    import Std.Diagnostics.Fact;
    import Std.Diagnostics.StartCountingOperation;
    import Std.Diagnostics.StopCountingOperation;

    /// With estimate caching, allows a warm-up and a cache-fill evaluation but fails on a third.
    operation TestBudgetedSelect(ancilla : Qubit[], systems : Qubit[]) : Unit is Adj + Ctl {
        Fact(Length(ancilla) == 0, "A no-PREPARE SELECT needs no index qubits.");
        if BeginEstimateCaching("TestBudgetedSelect", 0) {
            EndEstimateCaching();
        } elif BeginEstimateCaching("TestBudgetedSelect", 1) {
            EndEstimateCaching();
        } else {
            fail "Standalone estimation evaluated SELECT more than twice.";
        }
        Rz(0.25, systems[0]);
    }

    operation TestBudgetedSelectStep(systems : Qubit[]) : Unit is Adj + Ctl {
        TestBudgetedSelect([], systems);
    }

    operation TestBudgetedSelectRepeatRotationCount(
        power : Int,
        isControlled : Bool,
        expectedRotations : Int
    ) : Unit {
        use control = Qubit();
        use systems = Qubit[1];
        let repeated = MakeRepeatedOp("TestBudgetedSelectRepeat", TestBudgetedSelectStep, power);
        StartCountingOperation(Rz);
        if isControlled {
            Controlled repeated([control], systems);
        } else {
            repeated(systems);
        }
        let rotations = StopCountingOperation(Rz);
        Fact(
            rotations == expectedRotations,
            $"Expected {expectedRotations} SELECT rotations, observed {rotations}."
        );
    }

    /// # Summary
    /// One-system-qubit, one-ancilla block encoding used to drive block-encoding-agnostic
    /// schedules from a test.
    function TestMakeBlockEncodingOp(theta : Double) : (Qubit[] => Unit is Adj + Ctl) {
        MakePrepSelPrepOp(
            (ancilla) => Ry(theta, ancilla[0]),
            (ancilla, system) => Controlled Z(ancilla, system[0]),
            1,
            1
        )
    }
}
