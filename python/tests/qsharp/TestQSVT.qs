// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Phase-sensitive matrix probes and resource markers for the QSVT tests.
namespace QDKChemistry.TestUtils.QSVTTests {
    /// Reference every system column to the same identity branch, including its sign.
    function ReferenceBlock(
        operationToTest : Qubit[] => Unit is Adj + Ctl,
        numSystemQubits : Int,
        gradientWidth : Int,
        prepareGradient : Qubit[] => Unit is Adj,
    ) : (Qubit[] => Unit) {
        register => {
            let control = register[0];
            let labels = register[Length(register) - numSystemQubits...];
            let data = register[1..Length(register) - numSystemQubits - 1];
            H(control);
            for index in 0..numSystemQubits - 1 {
                H(labels[index]);
                CNOT(labels[index], data[index]);
            }
            within {
                if gradientWidth > 0 {
                    prepareGradient(data[Length(data) - gradientWidth...]);
                }
            } apply {
                Controlled operationToTest([control], data);
            }
        }
    }

    operation NegativeY(register : Qubit[]) : Unit is Adj + Ctl {
        X(register[0]);
        Y(register[0]);
        X(register[0]);
    }

    operation NonSelfAdjointBlock(register : Qubit[]) : Unit is Adj + Ctl {
        Ry(2.0 * Std.Math.PI() / 3.0, register[1]);
    }

    /// One T per query in the resource counter, independent of production oracle costs.
    operation QueryMarker(register : Qubit[]) : Unit is Adj + Ctl {
        T(register[0]);
    }

    /// A T gate whose adjoint costs three, so an estimate shared between directions is visible.
    operation AsymmetricMarker(register : Qubit[]) : Unit is Adj + Ctl {
        body ... {
            T(register[0]);
        }
        adjoint ... {
            Adjoint T(register[0]);
            Adjoint T(register[0]);
            T(register[0]);
        }
    }

    operation ApplyAdjointOnce(operationToTest : Qubit[] => Unit is Adj) : Unit {
        use target = Qubit[1];
        Adjoint operationToTest(target);
    }

    /// Mix forward, adjoint and controlled calls, beginning with the adjoint.
    operation FunctorPattern(operationToTest : Qubit[] => Unit is Adj + Ctl) : Unit {
        use (controls, target) = (Qubit[2], Qubit[1]);
        Adjoint operationToTest(target);
        operationToTest(target);
        Controlled operationToTest([controls[0]], target);
        Adjoint operationToTest(target);
        Controlled Adjoint operationToTest([controls[0]], target);
        Controlled operationToTest(controls, target);
        Controlled operationToTest([controls[0]], target);
        operationToTest(target);
        Controlled Adjoint operationToTest(controls, target);
        Controlled Adjoint operationToTest([controls[0]], target);
        Controlled operationToTest(controls, target);
    }

    /// Keep the first register live while the second operation allocates its scratch.
    operation RunBoth(
        first : Qubit[] => Unit is Adj,
        firstWidth : Int,
        second : Qubit[] => Unit is Adj,
        secondWidth : Int,
    ) : Unit {
        use firstRegister = Qubit[firstWidth];
        first(firstRegister);
        use secondRegister = Qubit[secondWidth];
        second(secondRegister);
        Adjoint second(secondRegister);
        Adjoint first(firstRegister);
    }
}
