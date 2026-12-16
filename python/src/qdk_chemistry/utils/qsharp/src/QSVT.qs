// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Coherent real-polynomial extraction for Hermitian block encodings.
namespace QDKChemistry.Utils.QSVT {
    import Std.Canon.ApplyToEachCA;
    import Std.Math.AbsD;
    import Std.Measurement.MResetEachZ;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;

    /// Apply exp(i phi (2 Pi - I)) and its inverse on the two flag branches,
    /// where Pi tests only the zero state of the block ancillas.
    internal operation ApplyFlagPhase(phase : Double, blockAncillas : Qubit[], flag : Qubit) : Unit is Adj + Ctl {
        if AbsD(phase) > 0.0 {
            within {
                ApplyToEachCA(X, blockAncillas);
            } apply {
                within {
                    Controlled X(blockAncillas, flag);
                } apply {
                    Rz(2.0 * phase, flag);
                }
            }
        }
    }

    /// Apply native projector phases in time order. The flag and block ancillas
    /// start at zero; their all-zero output block is the real polynomial response.
    operation ApplyQSVT(
        blockEncoding : Qubit[] => Unit is Adj + Ctl,
        phases : Double[],
        numSystemQubits : Int,
        numBlockAncillas : Int,
        register : Qubit[],
    ) : Unit is Adj + Ctl {
        let flagIndex = numSystemQubits + numBlockAncillas;
        let flag = register[flagIndex];
        let blockAncillas = register[numSystemQubits..flagIndex - 1];
        let oracleRegister = register[...flagIndex - 1] + register[flagIndex + 1...];
        within {
            H(flag);
        } apply {
            for index in 0..Length(phases) - 1 {
                if index % 2 == 1 {
                    blockEncoding(oracleRegister);
                } elif index > 0 {
                    Adjoint blockEncoding(oracleRegister);
                }
                ApplyFlagPhase(phases[index], blockAncillas, flag);
            }
        }
    }

    /// Compose on [system | block ancillas | flag | caller-prepared phase gradient].
    function MakeQSVTOp(
        blockEncoding : Qubit[] => Unit is Adj + Ctl,
        phases : Double[],
        numSystemQubits : Int,
        numBlockAncillas : Int,
    ) : (Qubit[] => Unit is Adj + Ctl) {
        ApplyQSVT(blockEncoding, phases, numSystemQubits, numBlockAncillas, _)
    }

    /// One standalone attempt on the zero input. Return system, block, and flag
    /// measurements in register order; neither postselect nor retry here.
    operation MakeQSVTCircuit(
        blockEncoding : Qubit[] => Unit is Adj + Ctl,
        phases : Double[],
        numSystemQubits : Int,
        numBlockAncillas : Int,
        numGradientQubits : Int,
    ) : Result[] {
        let numOutputs = numSystemQubits + numBlockAncillas + 1;
        use register = Qubit[numOutputs + numGradientQubits];
        within {
            if numGradientQubits > 0 {
                PreparePhaseGradientState(register[numOutputs...]);
            }
        } apply {
            ApplyQSVT(blockEncoding, phases, numSystemQubits, numBlockAncillas, register);
        }
        return MResetEachZ(register[...numOutputs - 1]);
    }
}
