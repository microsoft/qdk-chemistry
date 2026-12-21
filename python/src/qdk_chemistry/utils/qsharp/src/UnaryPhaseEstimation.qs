// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.Utils.UnaryPhaseEstimation {

    import Std.Arrays.Reversed;
    import Std.Canon.ApplyQFT;
    import Std.Diagnostics.Fact;
    import Std.ResourceEstimation.BeginEstimateCaching;
    import Std.ResourceEstimation.EnableMemoryComputeArchitecture;
    import Std.ResourceEstimation.EndEstimateCaching;
    import Std.ResourceEstimation.LeastRecentlyUsed;
    import QDKChemistry.Utils.Loop.EstimateCachingEnabled;
    import QDKChemistry.Utils.UnaryIteration.AddressQubits;
    import QDKChemistry.Utils.UnaryIteration.UnaryIterationWithControl;

    /// Number of phase qubits required to address `numQueries + 1` reflection slots.
    function PhaseRegisterSize(numQueries : Int) : Int {
        Fact(numQueries > 0, "numQueries must be positive");
        return AddressQubits(numQueries + 1);
    }

    /// Applies `op`, reusing its first logical cost under `name` unless estimate caching is disabled.
    /// Native traces visit every call.
    internal operation ApplyEstimateCached<'T>(name : String, op : 'T => Unit is Adj, input : 'T) : Unit is Adj {
        body (...) {
            if not EstimateCachingEnabled() {
                op(input);
            } elif BeginEstimateCaching(name, 0) {
                op(input);
                EndEstimateCaching();
            }
        }
        // A generated adjoint would end the cache region before applying the operation.
        adjoint (...) {
            if not EstimateCachingEnabled() {
                Adjoint op(input);
            } elif BeginEstimateCaching(name, 1) {
                Adjoint op(input);
                EndEstimateCaching();
            }
        }
    }

    /// Applies `numQueries` self-inverse blocks, omitting the one reflection `phaseReg` selects.
    ///
    /// `phaseReg` must be supported on `0..numQueries`; addresses past that alias valid slots
    /// (see `UnaryIterationWithControl`) and realize a wrong walk power. Logical counts reuse the
    /// cost of the first block and the first controlled reflection; an estimate cache lasts for one
    /// estimate, so fixed cache names suffice.
    internal operation ApplySignedPowerSchedule(
        applyBlockEncoding : (Qubit[] => Unit is Adj),
        applyReflection : (Qubit[] => Unit is Adj + Ctl),
        numQueries : Int,
        phaseReg : Qubit[],
        allQubits : Qubit[],
    ) : Unit is Adj {
        Fact(numQueries > 0, "numQueries must be positive");
        UnaryIterationWithControl(phaseReg, numQueries + 1, (slot, selected) => {
            within {
                X(selected);
            } apply {
                ApplyEstimateCached("UnaryPhaseEstimation.Reflection", Controlled applyReflection, ([selected], allQubits));
            }
            if slot < numQueries {
                ApplyEstimateCached("UnaryPhaseEstimation.BlockEncoding", applyBlockEncoding, allQubits);
            }
        });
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
            ApplySignedPowerSchedule(blockEncoding, applyReflection, numQueries, Reversed(phaseQubits), allTargets);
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
