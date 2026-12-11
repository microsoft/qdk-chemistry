// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Warm-up-aware repetition adapted from the QDK arithmetic library.
namespace QDKChemistry.Utils.Loop {

    import Std.Diagnostics.Fact;
    import Std.Math.MinI;
    import Std.ResourceEstimation.IsResourceEstimating;
    import Std.ResourceEstimation.RepeatEstimates;

    /// Counts warm-up iterations before extrapolating an iteration's stationary cost.
    /// The caller must choose enough warm-up for its placement pattern; simulation runs every iteration.
    operation ResourceEstimateLoop(
        numIterations : Int,
        numWarmupIterations : Int,
        iteration : (Int => Unit is Adj + Ctl)
    ) : Unit is Adj + Ctl {
        body (...) {
            ResourceEstimateLoopAdjoint(numIterations, numWarmupIterations, iteration);
        }
        adjoint auto;
        controlled (controls, ...) {
            ResourceEstimateLoopAdjoint(
                numIterations, numWarmupIterations, i => Controlled iteration(controls, i)
            );
        }
        controlled adjoint invert;
    }

    /// Counts warm-up iterations exactly before repeating an adjointable iteration's cost.
    operation ResourceEstimateLoopAdjoint(
        numIterations : Int,
        numWarmupIterations : Int,
        iteration : (Int => Unit is Adj)
    ) : Unit is Adj {
        body (...) {
            Fact(numIterations >= 0, "numIterations must be non-negative");
            Fact(numWarmupIterations >= 0, "numWarmupIterations must be non-negative");
            if IsResourceEstimating() {
                let numExact = MinI(numIterations, numWarmupIterations);
                for i in 0..numExact - 1 {
                    iteration(i);
                }
                if numIterations - numExact == 1 {
                    // RepeatEstimates(1) can serialize rotations on otherwise independent qubits.
                    iteration(numExact);
                } elif numIterations > numExact {
                    within {
                        RepeatEstimates(numIterations - numExact);
                    } apply {
                        iteration(numExact);
                    }
                }
            } else {
                for i in 0..numIterations - 1 {
                    iteration(i);
                }
            }
        }
        adjoint (...) {
            ResourceEstimateLoopAdjoint(
                numIterations, numWarmupIterations, i => Adjoint iteration(numIterations - 1 - i)
            );
        }
    }
}
