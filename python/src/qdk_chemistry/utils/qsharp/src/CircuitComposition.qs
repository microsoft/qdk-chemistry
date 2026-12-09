// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.Utils.CircuitComposition {

    import Std.Arrays.Subarray;
    import Std.ResourceEstimation.BeginEstimateCaching;
    import Std.ResourceEstimation.EndEstimateCaching;

    /// Returns the controlled version of `op`, taking the control register as its first argument.
    function MakeControlledOp(op : Qubit[] => Unit is Adj + Ctl) : ((Qubit[], Qubit[]) => Unit is Adj + Ctl) {
        Controlled op
    }

    /// Applies `op` to `target` `power` times.
    operation ApplyRepeated<'T>(
        cacheName : String,
        op : 'T => Unit is Adj + Ctl,
        power : Int,
        target : 'T
    ) : Unit is Adj + Ctl {
        for _ in 1..power {
            ApplyEstimateCached(cacheName, op, target);
        }
    }

    /// Returns an operation applying `op` `power` times.
    /// Parameters:
    /// - `cacheName`: A string used for caching the resource estimation
    function MakeRepeatedOp(
        cacheName : String,
        op : Qubit[] => Unit is Adj + Ctl,
        power : Int
    ) : (Qubit[] => Unit is Adj + Ctl) {
        ApplyRepeated(cacheName, op, power, _)
    }

    /// Applies `op`, letting the resource estimator trace each functor variant once per `cacheName`.
    operation ApplyEstimateCached<'T>(
        cacheName : String,
        op : 'T => Unit is Adj + Ctl,
        target : 'T
    ) : Unit is Adj + Ctl {
        // Explicit specializations: a generated adjoint would end the cache before applying `op`.
        body ... {
            if BeginEstimateCaching(cacheName, 0) {
                op(target);
                EndEstimateCaching();
            }
        }
        adjoint ... {
            if BeginEstimateCaching(cacheName, 1) {
                Adjoint op(target);
                EndEstimateCaching();
            }
        }
        controlled (controls, ...) {
            if BeginEstimateCaching(cacheName, 2 * Length(controls) + 2) {
                Controlled op(controls, target);
                EndEstimateCaching();
            }
        }
        controlled adjoint (controls, ...) {
            if BeginEstimateCaching(cacheName, 2 * Length(controls) + 3) {
                Controlled Adjoint op(controls, target);
                EndEstimateCaching();
            }
        }
    }

    /// Returns `op` with estimate caching. `cacheName` must identify `op` within a program.
    function MakeEstimateCachedOp(
        cacheName : String,
        op : Qubit[] => Unit is Adj + Ctl
    ) : (Qubit[] => Unit is Adj + Ctl) {
        ApplyEstimateCached(cacheName, op, _)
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
