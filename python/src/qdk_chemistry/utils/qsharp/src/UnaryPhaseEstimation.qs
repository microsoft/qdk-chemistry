// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.Utils.UnaryPhaseEstimation {

    import Std.Arrays.Reversed;
    import Std.Canon.ApplyQFT;
    import Std.Diagnostics.Fact;
    import Std.ResourceEstimation.BeginApproximateEstimateCachingWithArguments;
    import Std.ResourceEstimation.EnableMemoryComputeArchitecture;
    import Std.ResourceEstimation.EndEstimateCaching;
    import Std.ResourceEstimation.IsResourceEstimating;
    import Std.ResourceEstimation.LeastRecentlyUsed;
    import QDKChemistry.Utils.Loop.EstimateCachingEnabled;
    import QDKChemistry.Utils.Loop.ResourceEstimateLoopAdjoint;
    import QDKChemistry.Utils.UnaryIteration.AddressQubits;
    import QDKChemistry.Utils.UnaryIteration.UnaryIterationWithControl;

    /// Number of phase qubits required to address `numQueries + 1` reflection slots.
    function PhaseRegisterSize(numQueries : Int) : Int {
        Fact(numQueries > 0, "numQueries must be positive");
        return AddressQubits(numQueries + 1);
    }

    internal operation ApplySignedPowerSlot(
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        applyReflection : (Qubit[] => Unit is Adj + Ctl),
        includeBlockEncoding : Bool,
        selected : Qubit,
        allQubits : Qubit[],
    ) : Unit is Adj {
        within {
            X(selected);
        } apply {
            Controlled applyReflection([selected], allQubits);
        }
        if includeBlockEncoding {
            applyBlockEncoding(allQubits);
        }
    }

    /// Applies the block encoding to `register + sharedQubits` as a cached code fragment, so that
    /// the resource estimator executes each direction once and replays it afterwards. The block
    /// encoding measures qubits, so the replay repeats the operations that the measurement
    /// results of that execution selected and the estimates are approximate.
    /// The adjoint is written out because a generated one would run `EndEstimateCaching` before
    /// the block encoding and cache an empty estimate.
    internal operation ApplyCachedBlockEncoding(
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        cacheName : String,
        sharedQubits : Qubit[],
        register : Qubit[],
    ) : Unit is Adj {
        body ... {
            let qubits = register + sharedQubits;
            if BeginApproximateEstimateCachingWithArguments(cacheName, 0, [], qubits) {
                applyBlockEncoding(qubits);
                EndEstimateCaching();
            }
        }
        adjoint ... {
            let qubits = register + sharedQubits;
            if BeginApproximateEstimateCachingWithArguments(cacheName, 1, [], qubits) {
                Adjoint applyBlockEncoding(qubits);
                EndEstimateCaching();
            }
        }
    }

    internal operation ApplySignedPowerScheduleDirect(
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        applyReflection : (Qubit[] => Unit is Adj + Ctl),
        numQueries : Int,
        phaseReg : Qubit[],
        allQubits : Qubit[],
    ) : Unit is Adj {
        UnaryIterationWithControl(phaseReg, numQueries + 1, (slot, selected) => {
            ApplySignedPowerSlot(
                applyBlockEncoding,
                applyReflection,
                slot < numQueries,
                selected,
                allQubits
            );
        });
    }

    /// Applies `numQueries` self-inverse blocks, omitting the one reflection `phaseReg` selects.
    ///
    /// `phaseReg` must be supported on `0..numQueries`; addresses past that alias valid slots
    /// (see `UnaryIterationWithControl`) and realize a wrong walk power.
    internal operation ApplySignedPowerSchedule(
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        applyReflection : (Qubit[] => Unit is Adj + Ctl),
        numQueries : Int,
        phaseReg : Qubit[],
        allQubits : Qubit[],
    ) : Unit is Adj {
        Fact(numQueries > 0, "numQueries must be positive");
        if IsResourceEstimating() and EstimateCachingEnabled() {
            UnaryIterationWithControl(phaseReg, numQueries + 1, (slot, selected) => {
                if slot == 0 {
                    ResourceEstimateLoopAdjoint(numQueries, 2, _ =>
                        ApplySignedPowerSlot(applyBlockEncoding, applyReflection, true, selected, allQubits)
                    );
                } elif slot == numQueries {
                    ApplySignedPowerSlot(applyBlockEncoding, applyReflection, false, selected, allQubits);
                }
            });
        } else {
            ApplySignedPowerScheduleDirect(
                applyBlockEncoding,
                applyReflection,
                numQueries,
                phaseReg,
                allQubits
            );
        }
    }

    /// Build a unary-iteration QPE circuit for an arbitrary (non-power-of-two) query count.
    /// Lee et al. Even More Efficient Quantum Computations of Chemistry Through Tensor Hypercontraction.
    /// https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.2.030305
    ///
    /// `phaseQubitPrep` must put the window amplitude of slot `t` on the register value `t` with
    /// `phaseQubits[0]` as the most significant bit, as the schedule and the inverse QFT read it, and
    /// leave values past `numQueries` empty.
    ///
    /// `numAncillas` counts the block ancilla the walk reflects about. The `numSharedAncillas`
    /// shared qubits sit past them: `prepareSharedOp` initializes them once around the query
    /// schedule and whoever consumes them leaves them in that state. Set `statePrepUsesShared` or
    /// `blockEncodingUsesShared` for the component that expects them appended to its register.
    /// Set `computeCapacity` to a positive logical-qubit capacity to enable least-recently-used
    /// memory placement, or to -1 to keep all logical qubits in compute.
    /// With `approximateCaching` and memory placement, the resource estimator executes the block
    /// encoding in the first query and replays it in the others, see `ApplyCachedBlockEncoding`,
    /// unless `EstimateCachingEnabled` is false.
    /// `cacheName` keys that cache. It must identify the block encoding, so that distinct ones in
    /// one program are estimated separately.
    operation MakeUnaryQPECircuit(
        statePrep : Qubit[] => Unit,
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        applyReflection : (Qubit[] => Unit is Adj + Ctl),
        phaseQubitPrep : Qubit[] => Unit,
        prepareSharedOp : Qubit[] => Unit is Adj + Ctl,
        numQueries : Int,
        numSystemQubits : Int,
        numAncillas : Int,
        numSharedAncillas : Int,
        statePrepUsesShared : Bool,
        blockEncodingUsesShared : Bool,
        computeCapacity : Int,
        approximateCaching : Bool,
        cacheName : String,
    ) : Result[] {
        Fact(numSystemQubits > 0, "numSystemQubits must be positive");
        Fact(numAncillas >= 0, "numAncillas must be non-negative");
        Fact(numSharedAncillas >= 0, "numSharedAncillas must be non-negative");
        Fact(
            numSharedAncillas > 0 or not (statePrepUsesShared or blockEncodingUsesShared),
            "consuming shared ancilla requires a non-empty shared register"
        );
        Fact(computeCapacity == -1 or computeCapacity > 0, "computeCapacity must be -1 or positive");
        let numPhaseQubits = PhaseRegisterSize(numQueries);

        if computeCapacity > 0 {
            EnableMemoryComputeArchitecture(computeCapacity, LeastRecentlyUsed());
        }

        use qs = Qubit[numPhaseQubits + numSystemQubits + numAncillas + numSharedAncillas];
        let phaseQubits = qs[0..numPhaseQubits - 1];
        let systemQubits = qs[numPhaseQubits..numPhaseQubits + numSystemQubits - 1];
        let allTargets = qs[numPhaseQubits..numPhaseQubits + numSystemQubits + numAncillas - 1];
        let sharedQubits = qs[numPhaseQubits + numSystemQubits + numAncillas...];

        phaseQubitPrep(phaseQubits);

        within {
            if numSharedAncillas > 0 {
                prepareSharedOp(sharedQubits);
            }
        } apply {
            statePrep(statePrepUsesShared ? systemQubits + sharedQubits | systemQubits);
            let blockEncoding =
                blockEncodingUsesShared
                ? (register) => applyBlockEncoding(register + sharedQubits)
                | applyBlockEncoding;
            // Batching slots at the first leaf hides the unary tree's intervening memory accesses.
            if computeCapacity > 0 and approximateCaching and EstimateCachingEnabled() {
                let cachedBlockEncoding = ApplyCachedBlockEncoding(
                    applyBlockEncoding,
                    cacheName,
                    blockEncodingUsesShared ? sharedQubits | [],
                    _
                );
                ApplySignedPowerScheduleDirect(cachedBlockEncoding, applyReflection, numQueries, Reversed(phaseQubits), allTargets);
            } elif computeCapacity > 0 {
                ApplySignedPowerScheduleDirect(blockEncoding, applyReflection, numQueries, Reversed(phaseQubits), allTargets);
            } else {
                ApplySignedPowerSchedule(blockEncoding, applyReflection, numQueries, Reversed(phaseQubits), allTargets);
            }
        }

        Adjoint ApplyQFT(phaseQubits);

        mutable results = [Zero, size = numPhaseQubits];
        for idx in 0..numPhaseQubits - 1 {
            set results w/= idx <- MResetZ(phaseQubits[idx]);
        }

        ResetAll(qs[numPhaseQubits...]);
        return results;
    }
}
