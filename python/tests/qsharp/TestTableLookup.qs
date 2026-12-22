// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Test-only drivers for the cache-aware table lookup.
namespace QDKChemistry.TestUtils.TableLookupTests {

    import Std.Core.Length;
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

    operation TestLookupSimulation(local : Bool, controlsOn : Bool[], addressOn : Bool[]) : Result[] {
        Fact(Length(controlsOn) <= 3, "at most three controls are supported by this test");
        Fact(Length(addressOn) == 3, "this test requires three address bits");
        let data = TestData();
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
        if Length(controls) == 0 {
            if local {
                QDKChemistry.Utils.TableLookup.Select(data, address, target);
            } else {
                Std.TableLookup.Select(data, address, target);
            }
        } elif local {
            Controlled QDKChemistry.Utils.TableLookup.Select(controls, (data, address, target));
        } else {
            Controlled Std.TableLookup.Select(controls, (data, address, target));
        }
        MResetEachZ(controls + address + target)
    }

    operation TestLookupResourceProbe(local : Bool, numControls : Int) : Unit {
        Fact(numControls >= 0 and numControls <= 3, "at most three controls are supported by this test");
        let data = TestData();
        use controls = Qubit[numControls];
        use address = Qubit[3];
        use target = Qubit[2];
        if numControls == 0 {
            if local {
                QDKChemistry.Utils.TableLookup.Select(data, address, target);
            } else {
                Std.TableLookup.Select(data, address, target);
            }
        } elif local {
            Controlled QDKChemistry.Utils.TableLookup.Select(controls, (data, address, target));
        } else {
            Controlled Std.TableLookup.Select(controls, (data, address, target));
        }
    }

    operation TestPlainThenControlledLookup(local : Bool) : Unit {
        let data = TestData();
        use control = Qubit();
        use address = Qubit[3];
        use target = Qubit[2];
        if local {
            QDKChemistry.Utils.TableLookup.Select(data, address, target);
            Controlled QDKChemistry.Utils.TableLookup.Select([control], (data, address, target));
        } else {
            Std.TableLookup.Select(data, address, target);
            Controlled Std.TableLookup.Select([control], (data, address, target));
        }
    }
}
