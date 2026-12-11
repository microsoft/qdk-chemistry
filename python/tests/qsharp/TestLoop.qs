// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.TestUtils.LoopTests {
    import QDKChemistry.Utils.CircuitComposition.ApplyRepeated;
    import QDKChemistry.Utils.CircuitComposition.MakeRepeatedOp;
    import QDKChemistry.Utils.Loop.ResourceEstimateLoop;
    import QDKChemistry.Utils.Loop.ResourceEstimateLoopAdjoint;
    import QDKChemistry.Utils.PauliExp.PauliExp;
    import QDKChemistry.Utils.PauliExp.RepPauliExp;
    import QDKChemistry.Utils.PauliExp.RepPauliExpParams;
    import Std.ResourceEstimation.EnableMemoryComputeArchitecture;
    import Std.ResourceEstimation.LeastRecentlyUsed;

    operation TestRepeatedCompatibility(factory : Bool, unroll : Bool) : Unit {
        use qs = Qubit[1];
        let op = targets => Rz(0.125, targets[0]);
        if unroll {
            for _ in 1..3 {
                op(qs);
            }
        } elif factory {
            let repeated = MakeRepeatedOp("compatibility", op, 3);
            repeated(qs);
        } else {
            ApplyRepeated("compatibility", op, 3, qs);
        }
    }

    operation TestApplyExplicitPauli(params : RepPauliExpParams, systems : Qubit[]) : Unit is Adj + Ctl {
        let suffixStart = Length(params.pauliIndices) - params.numSuffixTerms;
        let prefix = 0..params.numPrefixTerms - 1;
        let step = params.numPrefixTerms..suffixStart - 1;
        let suffix = suffixStart..Length(params.pauliIndices) - 1;
        PauliExp(params.pauliIndices[prefix], params.pauliOps[prefix], params.pauliCoefficients[prefix], systems);
        for _ in 1..params.repetitions {
            PauliExp(params.pauliIndices[step], params.pauliOps[step], params.pauliCoefficients[step], systems);
        }
        PauliExp(params.pauliIndices[suffix], params.pauliOps[suffix], params.pauliCoefficients[suffix], systems);
    }

    operation TestPauliTraffic(
        repetitions : Int, capacity : Int, endpoints : Bool, variant : Int, unroll : Bool
    ) : Unit {
        EnableMemoryComputeArchitecture(capacity, LeastRecentlyUsed());
        use qs = Qubit[variant >= 2 ? 3 | 2];
        let params = new RepPauliExpParams {
            pauliIndices = (endpoints ? [[0]] | []) + [[0], [1]] + (endpoints ? [[1]] | []),
            pauliOps = (endpoints ? [[PauliX]] | []) + [[PauliX], [PauliZ]] + (endpoints ? [[PauliZ]] | []),
            pauliCoefficients = [0.125, size = endpoints ? 4 | 2],
            repetitions = repetitions,
            numPrefixTerms = endpoints ? 1 | 0,
            numSuffixTerms = endpoints ? 1 | 0,
        };
        let op = unroll ? TestApplyExplicitPauli(params, _) | RepPauliExp(params, _);
        if variant == 0 {
            op(qs[0..1]);
        } elif variant == 1 {
            Adjoint op(qs[0..1]);
        } elif variant == 2 {
            Controlled op([qs[2]], qs[0..1]);
        } else {
            Adjoint Controlled op([qs[2]], qs[0..1]);
        }
    }

    operation TestLoopTraffic(
        repetitions : Int, warmup : Int, capacity : Int, variant : Int, adjointOnly : Bool, unroll : Bool
    ) : Unit {
        EnableMemoryComputeArchitecture(capacity, LeastRecentlyUsed());
        use qs = Qubit[variant >= 2 ? 3 | 2];
        let systems = qs[0..1];
        let iteration = _ => {
            Rz(0.125, systems[0]);
            Rx(0.25, systems[1]);
        };
        let applyIteration = variant >= 2 ? (i => Controlled iteration([qs[2]], i)) | iteration;
        if unroll {
            for i in 0..repetitions - 1 {
                if variant % 2 == 1 {
                    Adjoint applyIteration(repetitions - 1 - i);
                } else {
                    applyIteration(i);
                }
            }
        } elif adjointOnly {
            if variant % 2 == 1 {
                Adjoint ResourceEstimateLoopAdjoint(repetitions, warmup, applyIteration);
            } else {
                ResourceEstimateLoopAdjoint(repetitions, warmup, applyIteration);
            }
        } else {
            if variant == 0 {
                ResourceEstimateLoop(repetitions, warmup, iteration);
            } elif variant == 1 {
                Adjoint ResourceEstimateLoop(repetitions, warmup, iteration);
            } elif variant == 2 {
                Controlled ResourceEstimateLoop([qs[2]], (repetitions, warmup, iteration));
            } else {
                Adjoint Controlled ResourceEstimateLoop([qs[2]], (repetitions, warmup, iteration));
            }
        }
    }
}
