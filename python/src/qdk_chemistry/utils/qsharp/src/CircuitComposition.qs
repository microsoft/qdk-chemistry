// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.Utils.CircuitComposition {

    import QDKChemistry.Utils.Loop.EstimateCachingEnabled;
    import Std.Arrays.Subarray;
    import Std.Diagnostics.Fact;
    import Std.ResourceEstimation.BeginEstimateCaching;
    import Std.ResourceEstimation.EndEstimateCaching;

    /// Returns the controlled version of `op`, taking the control register as its first argument.
    function MakeControlledOp(op : Qubit[] => Unit is Adj + Ctl) : ((Qubit[], Qubit[]) => Unit is Adj + Ctl) {
        Controlled op
    }

    internal operation RepeatCached<'T>(
        cacheName : String, variant : Int, op : 'T => Unit, power : Int, target : 'T
    ) : Unit {
        Fact(power >= 0, "power must be non-negative");
        if power > 0 {
            op(target);
        }
        let cached = EstimateCachingEnabled();
        for _ in 2..power {
            if not cached {
                op(target);
            } elif BeginEstimateCaching(cacheName, variant) {
                op(target);
                EndEstimateCaching();
            }
        }
    }

    /// Applies `op` to `target` `power` times. The first iteration is exact; matching cache names
    /// may share subsequent logical estimates when the operation has the same steady-state cost.
    /// The direct trace backend visits each iteration so placement can account for its qubit accesses.
    operation ApplyRepeated<'T>(
        cacheName : String,
        op : 'T => Unit is Adj + Ctl,
        power : Int,
        target : 'T
    ) : Unit is Adj + Ctl {
        body (...) {
            RepeatCached(cacheName, 0, op, power, target);
        }
        adjoint (...) {
            RepeatCached(cacheName, 1, Adjoint op, power, target);
        }
        controlled (controls, ...) {
            RepeatCached(cacheName, 2 + 2 * Length(controls), Controlled op, power, (controls, target));
        }
        controlled adjoint (controls, ...) {
            RepeatCached(cacheName, 3 + 2 * Length(controls), Adjoint Controlled op, power, (controls, target));
        }
    }

    /// Returns an operation applying `op` `power` times.
    function MakeRepeatedOp(
        cacheName : String,
        op : Qubit[] => Unit is Adj + Ctl,
        power : Int
    ) : (Qubit[] => Unit is Adj + Ctl) {
        ApplyRepeated(cacheName, op, power, _)
    }

    /// Adapts a control-register operation to the single-control-qubit shape phase estimation takes.
    function MakeSingleControlOp(op : (Qubit[], Qubit[]) => Unit is Adj + Ctl) : ((Qubit, Qubit[]) => Unit is Adj + Ctl) {
        (control, target) => op([control], target)
    }

    /// Applies two operations sequentially on the same system register.
    operation ApplySequential(
        first : Qubit[] => Unit is Adj,
        second : Qubit[] => Unit is Adj,
        systems : Qubit[]
    ) : Unit is Adj {
        first(systems);
        second(systems);
    }

    /// Returns a composed operation that applies ``first`` and then ``second``.
    function MakeSequentialOp(first : Qubit[] => Unit is Adj, second : Qubit[] => Unit is Adj) : Qubit[] => Unit is Adj {
        ApplySequential(first, second, _)
    }

    /// Returns `op` wrapped so it prepares and restores its own trailing `numShared` ancillas.
    function MakeSharedAncillaOp(
        op : Qubit[] => Unit is Adj + Ctl,
        prepareShared : Qubit[] => Unit is Adj + Ctl,
        numShared : Int
    ) : Qubit[] => Unit is Adj + Ctl {
        (qs) => {
            within {
                if numShared > 0 {
                    prepareShared(qs[Length(qs) - numShared...]);
                }
            } apply {
                op(qs);
            }
        }
    }

    /// Returns the maximum element of the given array of integers.
    function MaxInt(values : Int[]) : Int {
        // Caller is responsible for not passing an empty array.
        mutable max = values[0];
        for idx in 1..Length(values) - 1 {
            let value = values[idx];
            if (value > max) {
                set max = value;
            }
        }
        return max;
    }

    /// Creates a circuit for sequentially applying two operations on the same target qubits.
    operation MakeSequentialCircuit(
        first : Qubit[] => Unit is Adj,
        second : Qubit[] => Unit is Adj,
        targets : Int[]
    ) : Unit is Adj {
        if (Length(targets) == 0) {
            // No target indices: do nothing.
        } else {
            // Allocate enough qubits so that all indices in 'targets' are valid.
            let maxTarget = MaxInt(targets);
            use qs = Qubit[1 + maxTarget];
            ApplySequential(first, second, Subarray(targets, qs));
        }
    }
}
