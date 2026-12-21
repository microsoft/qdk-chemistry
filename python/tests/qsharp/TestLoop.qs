// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.TestUtils.LoopTests {
    import QDKChemistry.Utils.CircuitComposition.ApplyRepeated;
    import QDKChemistry.Utils.CircuitComposition.MakeRepeatedOp;
    import QDKChemistry.Utils.ControlledPauliExp.ControlledPauliLayers;
    import QDKChemistry.Utils.ControlledPauliExp.RepControlledPauliExp;
    import QDKChemistry.Utils.HammingWeightPhasing.ComputeHammingWeight;
    import QDKChemistry.Utils.Loop.ResourceEstimateLoop;
    import QDKChemistry.Utils.Loop.ResourceEstimateLoopAdjoint;
    import QDKChemistry.Utils.PauliExp.PauliExp;
    import QDKChemistry.Utils.PauliExp.RepPauliExp;
    import QDKChemistry.Utils.PauliExp.RepPauliExpParams;
    import QDKChemistry.Utils.PrepSelPrep.ApplyPrepSelPrepPower;
    import QDKChemistry.Utils.PrepSelPrep.NoOpPrepare;
    import QDKChemistry.Utils.TableLookup.Select;
    import Std.Diagnostics.Fact;
    import Std.Diagnostics.StartCountingOperation;
    import Std.Diagnostics.StopCountingOperation;
    import Std.Measurement.MResetZ;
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

    operation TestRepeatedTrace(psp : Bool, unroll : Bool) : Unit {
        use qs = Qubit[2];
        let step = targets => {
            Rz(0.125, targets[0]);
            Rx(0.25, targets[1]);
        };
        if unroll {
            for _ in 1..4 { step(qs); }
        } elif psp {
            ApplyPrepSelPrepPower(NoOpPrepare, (_, targets) => step(targets), qs, [], 0, [], false, 4);
        } else {
            ApplyRepeated("two rotations", step, 4, qs);
        }
    }

    operation TestCountedStep(qs : Qubit[]) : Unit is Adj + Ctl {
        Rz(0.125, qs[0]);
    }

    /// Fails unless the cached repetition and the repeated loop each evaluate their 4 steps as expected.
    operation TestEstimateCachingEvaluations(expectedRepeated : Int, expectedLooped : Int) : Unit {
        use qs = Qubit[1];
        StartCountingOperation(TestCountedStep);
        ApplyRepeated("TestCountedStep", TestCountedStep, 4, qs);
        let repeated = StopCountingOperation(TestCountedStep);
        StartCountingOperation(TestCountedStep);
        ResourceEstimateLoop(4, 1, _ => TestCountedStep(qs));
        let looped = StopCountingOperation(TestCountedStep);
        Fact(
            repeated == expectedRepeated and looped == expectedLooped,
            $"Evaluated {repeated} repeated and {looped} looped steps."
        );
    }

    /// A controlled lookup that reuses the singly controlled sublookups of an uncontrolled one.
    operation TestNestedLookups() : Unit {
        use control = Qubit();
        use address = Qubit[3];
        use target = Qubit[2];
        Select([[true, false], size = 8], address, target);
        Controlled Select([control], ([[false, true], size = 8], address, target));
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

    operation TestLayeredPauliTraffic(unroll : Bool) : Unit {
        EnableMemoryComputeArchitecture(2, LeastRecentlyUsed());
        use control = Qubit();
        use systems = Qubit[2];
        let params = new RepPauliExpParams {
            pauliIndices = [[0], [0], [1]],
            pauliOps = [[PauliZ], size = 3],
            pauliCoefficients = [0.125, size = 3],
            repetitions = 4,
            numPrefixTerms = 1,
            numSuffixTerms = 0,
        };
        if unroll {
            ControlledPauliLayers(params, [0, 1], false, -1, control, systems);
            for _ in 1..params.repetitions {
                ControlledPauliLayers(params, [1, 2, 3], false, -1, control, systems);
            }
        } else {
            RepControlledPauliExp(params, [0, 1, 2, 3], false, -1, control, systems);
        }
    }

    operation TestPhasedLayerTraffic(
        op : (Qubit, Qubit[]) => Unit is Adj, capacity : Int, expectedEvaluations : Int
    ) : Unit {
        if capacity > 0 {
            EnableMemoryComputeArchitecture(capacity, LeastRecentlyUsed());
        }
        use control = Qubit();
        use systems = Qubit[3];
        StartCountingOperation(ComputeHammingWeight);
        op(control, systems);
        let calls = StopCountingOperation(ComputeHammingWeight);
        Fact(calls == expectedEvaluations, $"Expected {expectedEvaluations} phased layers, evaluated {calls}.");
    }

    operation TestLoopAdjointOrder(unroll : Bool) : Result[] {
        use qs = Qubit[2];
        let iteration = i => {
            if i == 0 { X(qs[0]); } else { CNOT(qs[0], qs[1]); }
        };
        if unroll {
            for i in 1..-1..0 { Adjoint iteration(i); }
        } else {
            Adjoint ResourceEstimateLoopAdjoint(2, 1, iteration);
        }
        [MResetZ(qs[0]), MResetZ(qs[1])]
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
