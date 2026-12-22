// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Test-only drivers for the cache-aware table lookup.
namespace QDKChemistry.TestUtils.TableLookupTests {

    import Std.Canon.ApplyToEach;
    import Std.Diagnostics.Fact;
    import Std.Measurement.MResetEachZ;

    function TestData() : Bool[][] {
        [
            [false, false],
            [true, false],
            [false, true],
            [true, true],
            [true, false],
            [false, true],
            [false, false],
            [true, true]
        ]
    }

    operation TestApplyLookup(
        local : Bool, inverse : Bool, controls : Qubit[], address : Qubit[], target : Qubit[]
    ) : Unit {
        let selectOp = local ? QDKChemistry.Utils.TableLookup.Select | Std.TableLookup.Select;
        let op = inverse ? Adjoint selectOp | selectOp;
        if Length(controls) == 0 {
            op(TestData(), address, target);
        } else {
            Controlled op(controls, (TestData(), address, target));
        }
    }

    operation TestLookupSimulation(local : Bool, controlsOn : Bool[], addressOn : Bool[]) : Result[] {
        Fact(Length(controlsOn) <= 3, "at most three controls are supported by this test");
        Fact(Length(addressOn) == 3, "this test requires three address bits");
        use controls = Qubit[Length(controlsOn)];
        use address = Qubit[Length(addressOn)];
        use target = Qubit[2];
        for i in 0..Length(controlsOn) - 1 {
            if controlsOn[i] {
                X(controls[i]);
            }
        }
        for i in 0..Length(addressOn) - 1 {
            if addressOn[i] {
                X(address[i]);
            }
        }
        TestApplyLookup(local, false, controls, address, target);
        MResetEachZ(controls + address + target)
    }

    function TestMakeSuperposedLookup(local : Bool, numControls : Int, inverse : Bool) : (Qubit[] => Unit) {
        qs => {
            let controls = qs[0..numControls - 1];
            let address = qs[numControls..numControls + 2];
            let target = qs[numControls + 3...];
            ApplyToEach(H, controls + address);
            if inverse {
                // Measurement-based unlookup requires a target holding the addressed word.
                TestApplyLookup(false, false, controls, address, target);
            }
            TestApplyLookup(local, inverse, controls, address, target);
        }
    }

    operation TestLookupResourceProbe(local : Bool, numControls : Int, inverse : Bool) : Unit {
        Fact(numControls >= 0 and numControls <= 3, "at most three controls are supported by this test");
        use controls = Qubit[numControls];
        use address = Qubit[3];
        use target = Qubit[2];
        TestApplyLookup(local, inverse, controls, address, target);
    }

    operation TestPlainThenControlledLookup(local : Bool) : Unit {
        use control = Qubit();
        use address = Qubit[3];
        use target = Qubit[2];
        TestApplyLookup(local, false, [], address, target);
        TestApplyLookup(local, false, [control], address, target);
    }
}
