// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// `Std.TableLookup.Select` whose resource-estimation cache follows `EstimateCachingEnabled`.
///
/// The lookup network is adapted from the QDK standard library, which caches every singly
/// controlled lookup by its entry count alone. With estimate caching enabled this applies the
/// same gates and the same cache entries; with it disabled, every lookup is counted.
namespace QDKChemistry.Utils.TableLookup {

    import QDKChemistry.Utils.Loop.EstimateCachingEnabled;
    import Std.Arrays.Head;
    import Std.Arrays.IndexRange;
    import Std.Arrays.MostAndTail;
    import Std.Arrays.Partitioned;
    import Std.Canon.ApplyPauliFromBitString;
    import Std.Convert.IntAsDouble;
    import Std.Diagnostics.Fact;
    import Std.Intrinsic.AND;
    import Std.Math.Ceiling;
    import Std.Math.Lg;
    import Std.ResourceEstimation.BeginEstimateCaching;
    import Std.ResourceEstimation.EndEstimateCaching;

    /// XORs `data[x]` into `target` for the little-endian `address` value x, as `Std.TableLookup.Select`.
    operation Select(data : Bool[][], address : Qubit[], target : Qubit[]) : Unit is Adj + Ctl {
        body (...) {
            let (N, n) = DimensionsForSelect(data, address);
            if N == 1 {
                WriteMemoryContents(Head(data), target);
            } else {
                let (most, tail) = MostAndTail(address[...n - 1]);
                let parts = Partitioned([2^(n - 1)], data);
                within {
                    X(tail);
                } apply {
                    SinglyControlledSelect(tail, parts[0], most, target);
                }
                SinglyControlledSelect(tail, parts[1], most, target);
            }
        }
        // The measurement-based unlookup has no estimate cache.
        adjoint (...) {
            Adjoint Std.TableLookup.Select(data, address, target);
        }
        controlled (ctls, ...) {
            let numCtls = Length(ctls);
            if numCtls == 0 {
                Select(data, address, target);
            } elif numCtls == 1 {
                SinglyControlledSelect(ctls[0], data, address, target);
            } else {
                use andTarget = Qubit();
                use helper = Qubit[numCtls - 2];
                within {
                    AndChain(ctls, helper, andTarget);
                } apply {
                    SinglyControlledSelect(andTarget, data, address, target);
                }
            }
        }
        controlled adjoint (ctls, ...) {
            Controlled Select(ctls, (data, address, target));
        }
    }

    internal operation SinglyControlledSelect(ctl : Qubit, data : Bool[][], address : Qubit[], target : Qubit[]) : Unit {
        let (N, n) = DimensionsForSelect(data, address);
        let cached = EstimateCachingEnabled();
        if not cached or BeginEstimateCaching("Std.TableLookup.SinglyControlledSelect", N) {
            if N == 1 {
                Controlled WriteMemoryContents([ctl], (Head(data), target));
            } else {
                use helper = Qubit();
                let (most, tail) = MostAndTail(address[...n - 1]);
                let parts = Partitioned([2^(n - 1)], data);
                within {
                    X(tail);
                } apply {
                    AND(ctl, tail, helper);
                }
                SinglyControlledSelect(helper, parts[0], most, target);
                CNOT(ctl, helper);
                SinglyControlledSelect(helper, parts[1], most, target);
                Adjoint AND(ctl, tail, helper);
            }
            if cached {
                EndEstimateCaching();
            }
        }
    }

    internal function DimensionsForSelect(data : Bool[][], address : Qubit[]) : (Int, Int) {
        let N = Length(data);
        Fact(N > 0, "data cannot be empty");
        let n = Ceiling(Lg(IntAsDouble(N)));
        Fact(Length(address) >= n, $"address register is too small, requires at least {n} qubits");
        (N, n)
    }

    internal operation WriteMemoryContents(value : Bool[], target : Qubit[]) : Unit is Adj + Ctl {
        Fact(Length(value) == Length(target), "number of data bits must equal number of target qubits");
        ApplyPauliFromBitString(PauliX, true, value, target);
    }

    /// Computes the AND of at least two `ctls` into `target`, keeping partial products in `helper`.
    internal operation AndChain(ctls : Qubit[], helper : Qubit[], target : Qubit) : Unit is Adj {
        let sources = [ctls[0]] + helper;
        let targets = helper + [target];
        for idx in IndexRange(targets) {
            AND(sources[idx], ctls[idx + 1], targets[idx]);
        }
    }
}
