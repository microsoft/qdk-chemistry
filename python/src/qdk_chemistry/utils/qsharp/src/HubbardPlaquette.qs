// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.Utils.HubbardPlaquette {

    import QDKChemistry.Utils.CircuitComposition.MaxInt;
    import QDKChemistry.Utils.HammingWeightPhasing.HammingWeightBatchSize;
    import QDKChemistry.Utils.HammingWeightPhasing.HammingWeightPhase;
    import QDKChemistry.Utils.HammingWeightPhasing.PrepareCatalyst;
    import Std.Arrays.Flattened;
    import Std.Arrays.Mapped;
    import Std.Arrays.Subarray;
    import Std.Convert.IntAsDouble;
    import Std.Diagnostics.Fact;
    import Std.Math.BitSizeI;
    import Std.Math.PI;
    import Std.ResourceEstimation.IsResourceEstimating;
    import Std.ResourceEstimation.RepeatEstimates;

    /// # Summary
    /// Parameters of a repeated plaquette evolution.
    struct HubbardPlaquetteParams {
        /// Number of lattice columns.
        width : Int,
        /// Number of lattice rows.
        height : Int,
        /// On-site pair angle for a full interaction layer.
        interactionAngle : Double,
        /// Twice the hopping amplitude times the step duration.
        hoppingAngle : Double,
        /// Number of repetitions of the body.
        repetitions : Int,
        /// Whether to phase each tower of equal-angle rotations through a Hamming-weight register.
        useHammingWeightPhasing : Bool,
        /// Largest tower phased through a single Hamming-weight register, or -1 for no cap.
        maxBatchSize : Int,
        /// Whether to add each Hamming weight into a catalyst instead of using the `Rz` ladder.
        useCatalyst : Bool,
    }

    /// # Summary
    /// Campbell's pink and gold four-cycle tilings of a periodic square lattice.
    ///
    /// # Input
    /// ## width
    /// Number of lattice columns.
    /// ## height
    /// Number of lattice rows.
    /// ## pink
    /// True for the first tiling, false for the second.
    ///
    /// # Output
    /// A list of plaquettes, each one an array of exactly 4 fermionic mode indices
    function PlaquetteSection(width : Int, height : Int, pink : Bool) : Int[][] {
        if not pink and width == 2 and height == 2 {
            return [];
        }
        let sites = width * height;
        let shift = pink ? 0 | 1;
        mutable cycles = [];
        for spin in 0..1 {
            let offset = spin * sites;
            for row in 0..2..height - 1 {
                for col in 0..2..width - 1 {
                    let top = (row + shift) % height;
                    let bottom = (row + shift + 1) % height;
                    let left = (col + shift) % width;
                    let right = (col + shift + 1) % width;
                    set cycles += [[
                        offset + top * width + left,
                        offset + top * width + right,
                        offset + bottom * width + right,
                        offset + bottom * width + left
                    ]];
                }
            }
        }
        return cycles;
    }

    /// One radix-2 butterfly of the fermionic fast Fourier transform.
    ///
    /// # Description
    /// The two modes must be adjacent in the Jordan-Wigner ordering.
    operation TwoModeFFFT(a : Int, b : Int, systems : Qubit[]) : Unit is Adj + Ctl {
        let lo = a < b ? a | b;
        let hi = a < b ? b | a;
        Fact(hi - lo == 1, "TwoModeFFFT needs two modes that are adjacent after routing.");
        let half = (a < b ? 1.0 | -1.0) * PI() / 8.0;
        let qs = systems[lo..hi];
        Exp([PauliX, PauliY], half, qs);
        Exp([PauliY, PauliX], -half, qs);
    }

    /// # Summary
    /// Groups of qubits at a fixed stride, one group per term of an equal-angle family.
    internal function StridedGroups(
        count : Int,
        width : Int,
        step : Int,
        stride : Int,
        systems : Qubit[]
    ) : Qubit[][] {
        mutable groups = [];
        for index in 0..count - 1 {
            mutable group = [];
            for offset in 0..width - 1 {
                set group += [systems[index * step + offset * stride]];
            }
            set groups += [group];
        }
        return groups;
    }

    /// The on-site layer, phased through a Hamming-weight register and, if nonempty, a catalyst
    /// prepared at `angle`.
    internal operation InteractionLayer(
        angle : Double,
        sites : Int,
        systems : Qubit[],
        useHammingWeightPhasing : Bool,
        maxBatchSize : Int,
        catalyst : Qubit[]
    ) : Unit is Adj + Ctl {
        // A zero angle skips the adder tree, which a hopping-only model would pay for nothing.
        if angle != 0.0 {
            HammingWeightPhase(
                angle,
                [[PauliZ, PauliZ], size = sites],
                StridedGroups(sites, 2, 1, sites, systems),
                useHammingWeightPhasing,
                maxBatchSize,
                catalyst
            );
        }
    }

    /// # Summary
    /// The mode order that puts every four-cycle of a tiling on adjacent positions.
    ///
    /// # Input
    /// ## blocks
    /// The four-cycles of a tiling, as returned by `PlaquetteSection`.
    /// ## count
    /// Total number of fermionic modes.
    ///
    /// # Output
    /// The mode at each position: each cycle `[a, b, c, d]` as `a, c, b, d`, then the unused modes in order.
    function TilingOrder(blocks : Int[][], count : Int) : Int[] {
        // Interleaving the diagonals embeds the FFFT's butterfly path (both diagonals, then the
        // surviving pair) in the line, so every butterfly acts on adjacent modes and no basis
        // change carries a Jordan-Wigner string. Unused modes follow in order.
        mutable target = [];
        for block in blocks {
            set target += [block[0], block[2], block[1], block[3]];
        }
        mutable placed = [false, size = count];
        for mode in target {
            set placed w/= mode <- true;
        }
        for mode in 0..count - 1 {
            if not placed[mode] {
                set target += [mode];
            }
        }
        return target;
    }

    /// The Jordan-Wigner mode order, which is where every evolution starts and ends.
    internal function IdentityOrder(count : Int) : Int[] {
        mutable order = [];
        for mode in 0..count - 1 {
            set order += [mode];
        }
        return order;
    }

    /// # Summary
    /// The adjacent fermionic swaps that rearrange the modes from one order to another.
    ///
    /// # Input
    /// ## current
    /// The mode at each position before routing.
    /// ## target
    /// The mode at each position after routing.
    /// ## listSwaps
    /// Whether to list the swaps, or only count them.
    ///
    /// # Output
    /// The swap count and, if `listSwaps`, the swaps in order of application, each as the lower position
    /// `p` of the pair `(p, p + 1)`.
    function RoutingSwaps(current : Int[], target : Int[], listSwaps : Bool) : (Int, Int[]) {
        let count = Length(current);
        Fact(Length(target) == count, "RoutingSwaps needs two orders of the same modes.");
        mutable targetPosition = [0, size = count];
        for position in 0..count - 1 {
            set targetPosition w/= target[position] <- position;
        }

        // order[position] is where the mode currently at that position must end up.
        mutable order = [0, size = count];
        for position in 0..count - 1 {
            set order w/= position <- targetPosition[current[position]];
        }

        // Every adjacent swap removes one inversion, so the swap count is the inversion count.
        // A Fenwick tree finds it in O(count log count), so a caller that only needs the count
        // skips the sort. Walking right to left, each element meets the already-inserted
        // elements to its right; those smaller than it are the inversions it takes part in.
        mutable tree = [0, size = count + 1];
        mutable inversions = 0;
        for index in count - 1..-1..0 {
            mutable lower = order[index];
            while lower > 0 {
                set inversions += tree[lower];
                set lower -= (lower &&& -lower);
            }
            mutable node = order[index] + 1;
            while node <= count {
                set tree w/= node <- tree[node] + 1;
                set node += (node &&& -node);
            }
        }

        // Odd-even transposition sort: disjoint adjacent swaps in each round, stopping once every
        // inversion is removed.
        mutable swaps = [];
        if listSwaps {
            mutable round = 0;
            while round < count and Length(swaps) < inversions {
                for position in round % 2..2..count - 2 {
                    if order[position] > order[position + 1] {
                        let held = order[position];
                        set order w/= position <- order[position + 1];
                        set order w/= position + 1 <- held;
                        set swaps += [position];
                    }
                }
                set round += 1;
            }
            Fact(Length(swaps) == inversions, "The routing swap count must match the swaps.");
        }
        return (inversions, swaps);
    }

    /// Applies the fermionic swaps that rearrange the modes from the `current` order to the `target` order.
    internal operation RouteModes(current : Int[], target : Int[], systems : Qubit[]) : Unit is Adj {
        let (_, swaps) = RoutingSwaps(current, target, true);
        for position in swaps {
            SWAP(systems[position], systems[position + 1]);
            CZ(systems[position], systems[position + 1]);
        }
    }

    /// # Summary
    /// One hopping tiling: every plaquette's fswap, ffft, then its momentum-basis phase.
    ///
    /// # Description
    /// The modes arrive in `order`, listing the mode at each position, and leave in it. A nonempty
    /// catalyst must be prepared at `-kappa / 2`, the angle of the momentum-basis tower.
    internal operation HoppingLayer(
        kappa : Double,
        blocks : Int[][],
        order : Int[],
        systems : Qubit[],
        useHammingWeightPhasing : Bool,
        maxBatchSize : Int,
        catalyst : Qubit[]
    ) : Unit is Adj + Ctl {
        // A zero angle or an empty tiling skips the routing, basis change and adders, which would
        // be paid for nothing.
        if kappa != 0.0 and Length(blocks) > 0 {
            within {
                RouteModes(order, TilingOrder(blocks, Length(systems)), systems);
                for index in 0..Length(blocks) - 1 {
                    let base = 4 * index;
                    TwoModeFFFT(base + 1, base + 0, systems);
                    TwoModeFFFT(base + 2, base + 3, systems);
                }
            } apply {
                // The third butterfly is fused into the phases, so the equal-angle family is the
                // middle pair of every plaquette: exp(i angle XX) exp(i angle YY) on each pair.
                HoppingPhases(
                    kappa / 2.0,
                    StridedGroups(Length(blocks), 2, 4, 1, systems[1...]),
                    useHammingWeightPhasing,
                    maxBatchSize,
                    catalyst
                );
            }
        }
    }

    /// # Summary
    /// The momentum-basis phases of one hopping tiling: exp(i angle XX) exp(i angle YY) on every pair.
    ///
    /// # Description
    /// XX and YY commute, so CNOT, H, CNOT sends XX to Z on the first qubit and YY to -Z on the
    /// second, and X removes that sign. The tiling then becomes one tower of twice as many
    /// equal-angle Z rotations, which with Hamming-weight phasing saves a place-value rotation
    /// over separate XX and YY towers. Without Hamming-weight phasing each pair takes its own
    /// two rotations, so the basis change is skipped rather than paid for nothing.
    internal operation HoppingPhases(
        angle : Double,
        pairs : Qubit[][],
        useHammingWeightPhasing : Bool,
        maxBatchSize : Int,
        catalyst : Qubit[]
    ) : Unit is Adj + Ctl {
        let count = 2 * Length(pairs);
        if not useHammingWeightPhasing {
            for pair in pairs {
                Exp([PauliX, PauliX], angle, pair);
                Exp([PauliY, PauliY], angle, pair);
            }
        } else {
            within {
                for pair in pairs {
                    CNOT(pair[0], pair[1]);
                    H(pair[0]);
                    CNOT(pair[0], pair[1]);
                    X(pair[1]);
                }
            } apply {
                HammingWeightPhase(
                    -angle,
                    [[PauliZ], size = count],
                    Mapped(q -> [q], Flattened(pairs)),
                    true,
                    maxBatchSize,
                    catalyst
                );
            }
        }
    }

    /// One PIG body, I^(1/2) G I^(1/2), followed by the given pink layer, on modes in `order`.
    /// The gold layer phases through the `hopping` catalyst and the pink layer through
    /// `pinkCatalyst`, each prepared for its angle by the caller.
    internal operation PlaquetteStepWithPinkAngle(
        params : HubbardPlaquetteParams,
        pinkAngle : Double,
        order : Int[],
        systems : Qubit[],
        interaction : Qubit[],
        hopping : Qubit[],
        pinkCatalyst : Qubit[]
    ) : Unit is Adj + Ctl {
        let sites = params.width * params.height;
        let pink = PlaquetteSection(params.width, params.height, true);
        let gold = PlaquetteSection(params.width, params.height, false);
        let useHwp = params.useHammingWeightPhasing;
        let cap = params.maxBatchSize;
        InteractionLayer(params.interactionAngle / 2.0, sites, systems, useHwp, cap, interaction);
        HoppingLayer(params.hoppingAngle, gold, order, systems, useHwp, cap, hopping);
        InteractionLayer(params.interactionAngle / 2.0, sites, systems, useHwp, cap, interaction);
        HoppingLayer(pinkAngle, pink, order, systems, useHwp, cap, pinkCatalyst);
    }

    /// One interior second-order Trotter body, I^(1/2) G I^(1/2) P, on modes in `order`.
    internal operation PlaquetteStep(
        params : HubbardPlaquetteParams,
        order : Int[],
        systems : Qubit[],
        interaction : Qubit[],
        hopping : Qubit[]
    ) : Unit is Adj + Ctl {
        PlaquetteStepWithPinkAngle(params, params.hoppingAngle, order, systems, interaction, hopping, hopping);
    }

    /// # Summary
    /// The whole evolution: the repeated body inside its one-time hopping boundary.
    ///
    /// # Description
    /// Each step is `pink(s/2) I(s/2) gold(s) I(s/2) pink(s/2)`, so the half-angle pink layers of
    /// neighbouring steps merge, leaving one half-angle pink boundary at each end. This is the "PIG"
    /// ordering of Eqs. (16a)-(16b) in :cite:`Apel2026`, which merges the more expensive hopping
    /// layers, not Eq. (D2) of :cite:`Campbell2022`, which puts the interaction outermost.
    ///
    /// The modes are routed into pink order at the start and back at the end, so only the gold
    /// layers route. Both orders keep the spin-up modes ahead of their spin-down partners, so the
    /// on-site pairs stay one register half apart.
    ///
    /// With a catalyst, one is prepared for the interaction layers and one for the hopping layers.
    /// Dropping the hopping catalyst's first qubit doubles its angle for the full-angle layers. The
    /// towers' constant phases are applied as one rotation at the end, since under control they
    /// would shift the energy.
    ///
    /// # Input
    /// ## params
    /// The lattice shape and the layer angles.
    /// ## systems
    /// The system register.
    operation RepPlaquetteExp(
        params : HubbardPlaquetteParams,
        systems : Qubit[]
    ) : Unit is Adj + Ctl {
        RepPlaquetteExpImpl(params, true, systems);
    }

    /// `RepPlaquetteExp`, where resource estimation with `estimateCaching` repeats one interior
    /// step's cost instead of running every step.
    internal operation RepPlaquetteExpImpl(
        params : HubbardPlaquetteParams,
        estimateCaching : Bool,
        systems : Qubit[]
    ) : Unit is Adj + Ctl {
        if params.repetitions > 0 {
            let sites = params.width * params.height;
            let pink = PlaquetteSection(params.width, params.height, true);
            let gold = PlaquetteSection(params.width, params.height, false);
            let cap = params.maxBatchSize;
            let catalyzed = params.useHammingWeightPhasing and params.useCatalyst;
            // Each catalyst holds a qubit per place value of its largest weight; the hopping one
            // holds one more if a full-angle layer runs, the qubit dropped to double its angle.
            let interactionPlaces = catalyzed and params.interactionAngle != 0.0
                ? BitSizeI(HammingWeightBatchSize(sites, cap)) | 0;
            let fullAngleHopping = Length(gold) > 0 or params.repetitions > 1;
            let hoppingPlaces = catalyzed and params.hoppingAngle != 0.0
                ? BitSizeI(HammingWeightBatchSize(2 * MaxInt([Length(pink), Length(gold)]), cap))
                + (fullAngleHopping ? 1 | 0)
                | 0;
            use interaction = Qubit[interactionPlaces];
            use hopping = Qubit[hoppingPlaces];
            let doubled = hoppingPlaces > 0 ? hopping[1...] | [];
            let identity = IdentityOrder(Length(systems));
            // A hopping-free model has no plaquette to keep local, so it skips the routing.
            let order = params.hoppingAngle != 0.0 ? TilingOrder(pink, Length(systems)) | identity;
            within {
                PrepareCatalyst(params.interactionAngle / 2.0, interaction);
                PrepareCatalyst(-params.hoppingAngle / 4.0, hopping);
                RouteModes(identity, order, systems);
            } apply {
                HoppingLayer(
                    params.hoppingAngle / 2.0,
                    pink,
                    order,
                    systems,
                    params.useHammingWeightPhasing,
                    cap,
                    hopping
                );

                if params.repetitions > 1 {
                    // Every interior step touches the same qubits in the same order.
                    if estimateCaching and IsResourceEstimating() {
                        within {
                            RepeatEstimates(params.repetitions - 1);
                        } apply {
                            PlaquetteStep(params, order, systems, interaction, doubled);
                        }
                    } else {
                        for _ in 1..params.repetitions - 1 {
                            PlaquetteStep(params, order, systems, interaction, doubled);
                        }
                    }
                }

                PlaquetteStepWithPinkAngle(
                    params,
                    params.hoppingAngle / 2.0,
                    order,
                    systems,
                    interaction,
                    doubled,
                    hopping
                );
            }
            if catalyzed {
                // Every interaction tower left out e^{-i·(interactionAngle/2)·sites} and every
                // hopping tower e^{i·kappa·plaquettes}, which sum to these per step; `R(PauliI, g)`
                // is e^{-ig/2}.
                let perStep = params.interactionAngle * IntAsDouble(sites)
                    - params.hoppingAngle * IntAsDouble(Length(pink) + Length(gold));
                if perStep != 0.0 {
                    R(PauliI, 2.0 * IntAsDouble(params.repetitions) * perStep, systems[0]);
                }
            }
        }
    }

    /// Returns a callable applying the evolution.
    function MakeRepPlaquetteExpOp(params : HubbardPlaquetteParams) : (Qubit[] => Unit is Adj + Ctl) {
        systems => RepPlaquetteExp(params, systems)
    }

    /// Builds the controlled evolution on the given qubit indices.
    operation MakeRepControlledPlaquetteExpCircuit(
        params : HubbardPlaquetteParams,
        control : Int,
        systems : Int[]
    ) : Unit {
        MakeRepControlledPlaquetteExpCircuitWithEstimateCaching(params, true, control, systems);
    }

    /// `MakeRepControlledPlaquetteExpCircuit` with a choice of how resource estimation runs the steps.
    ///
    /// With `estimateCaching`, resource estimation repeats one interior Trotter step's cost, which
    /// keeps estimation fast and a resource trace small. Otherwise it runs every step, so the trace
    /// lists every qubit access in execution order, as memory placement that does not expand repeated
    /// blocks needs, at an estimation time and trace size that grow with the step count.
    operation MakeRepControlledPlaquetteExpCircuitWithEstimateCaching(
        params : HubbardPlaquetteParams,
        estimateCaching : Bool,
        control : Int,
        systems : Int[]
    ) : Unit {
        use qs = Qubit[MaxInt([control] + systems) + 1];
        ControlledRepPlaquetteExpImpl(params, estimateCaching, qs[control], Subarray(systems, qs));
    }

    /// Applies the evolution controlled on `control`; `targets` holds the systems.
    operation ControlledRepPlaquetteExp(
        params : HubbardPlaquetteParams,
        control : Qubit,
        targets : Qubit[]
    ) : Unit is Adj + Ctl {
        ControlledRepPlaquetteExpImpl(params, true, control, targets);
    }

    internal operation ControlledRepPlaquetteExpImpl(
        params : HubbardPlaquetteParams,
        estimateCaching : Bool,
        control : Qubit,
        targets : Qubit[]
    ) : Unit is Adj + Ctl {
        let numSystems = 2 * params.width * params.height;
        Fact(
            Length(targets) >= numSystems,
            "The targets must hold the system register."
        );
        Controlled RepPlaquetteExpImpl([control], (params, estimateCaching, targets[0..numSystems - 1]));
    }

    /// Returns `ControlledRepPlaquetteExp` as a callable.
    function MakeRepControlledPlaquetteExpOp(
        params : HubbardPlaquetteParams
    ) : ((Qubit, Qubit[]) => Unit is Adj + Ctl) {
        ControlledRepPlaquetteExp(params, _, _)
    }

    /// Returns the controlled evolution as a callable, with the step choice of
    /// `MakeRepControlledPlaquetteExpCircuitWithEstimateCaching`.
    function MakeRepControlledPlaquetteExpOpWithEstimateCaching(
        params : HubbardPlaquetteParams,
        estimateCaching : Bool
    ) : ((Qubit, Qubit[]) => Unit is Adj + Ctl) {
        ControlledRepPlaquetteExpImpl(params, estimateCaching, _, _)
    }
}
