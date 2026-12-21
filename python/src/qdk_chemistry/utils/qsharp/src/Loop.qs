// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Warm-up-aware repetition adapted from the QDK arithmetic library.
namespace QDKChemistry.Utils.Loop {

    import Std.Core.ConfigValue;
    import Std.Diagnostics.Fact;
    import Std.Math.MinI;
    import Std.ResourceEstimation.IsResourceEstimating;
    import Std.ResourceEstimation.RepeatEstimates;

    /// Whether resource estimation may reuse costs through `BeginEstimateCaching` or `RepeatEstimates`.
    /// A context created with `create_qsharp_context(estimate_caching=False)` counts and traces every
    /// operation instead.
    function EstimateCachingEnabled() : Bool {
        ConfigValue("qdk_chemistry.estimate_caching", true)
    }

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
            RunIterations(numIterations, numWarmupIterations, iteration);
        }
        adjoint (...) {
            RunIterations(
                numIterations, numWarmupIterations, i => Adjoint iteration(numIterations - 1 - i)
            );
        }
    }

    // Calling the adjointable loop recursively with a new closure makes QIR specialization expensive.
    internal operation RunIterations(
        numIterations : Int, numWarmupIterations : Int, iteration : (Int => Unit)
    ) : Unit {
        Fact(numIterations >= 0, "numIterations must be non-negative");
        Fact(numWarmupIterations >= 0, "numWarmupIterations must be non-negative");
        let numExact = IsResourceEstimating() and EstimateCachingEnabled()
            ? MinI(numIterations, numWarmupIterations)
            | numIterations;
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
    }
}
