// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Forward-only circuits for isometries and unitary matrices from the C++ unitary synthesis
/// (Rupprecht & Wölk, arXiv:2605.28489).
///
/// Registers are little-endian, and row q · 2^n + a of an isometry is added state q and input
/// state a of the n-qubit input register followed by the added qubits.
///
/// Each `unitary_synthesis_*` circuit mapper uses these entry points with its prefix X
/// (`DenseIsometry` or `BlockSparseIsometry`):
/// - `XSynthesis` holds the circuit data from the C++ synthesis and the register widths;
/// - `ApplyX(synthesis, input, added, phaseGradient, angleReg)` applies the isometry;
/// - `MakeXOp(synthesis)` returns the operation on the target, with its own phase gradient;
/// - `MakeXOpWithPhaseGradient(synthesis)` returns it on the target and a prepared phase gradient;
/// - `MakeXCircuit(synthesis)` runs it.
namespace QDKChemistry.Utils.IsometrySynthesis {

    import Std.Arrays.All;
    import Std.Arrays.ForEach;
    import Std.Arrays.IndexRange;
    import Std.Arrays.IsEmpty;
    import Std.Arrays.Mapped;
    import Std.Arrays.MappedOverRange;
    import Std.Arrays.Reversed;
    import Std.Arrays.Zipped;
    import Std.Canon.ApplyToEachA;
    import Std.Convert.BoolArrayAsInt;
    import Std.Convert.IntAsBoolArray;
    import Std.Convert.ResultArrayAsBoolArray;
    import Std.Diagnostics.Fact;
    import Std.Measurement.MResetX;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;
    import QDKChemistry.Utils.UnitarySynthesis.ApplyGivensLayersDeferred;
    import QDKChemistry.Utils.UnitarySynthesis.ApplyMultiplexedRyDeferred;
    import QDKChemistry.Utils.UnitarySynthesis.ApplyRealUnitaryViaGivens;
    import QDKChemistry.Utils.UnitarySynthesis.ApplySignTable;
    import QDKChemistry.Utils.UnitarySynthesis.DeferredLoadCostAndWidth;
    import QDKChemistry.Utils.UnitarySynthesis.GivensDecomposition;
    import QDKChemistry.Utils.UnitarySynthesis.LoadWordDeferred;
    import QDKChemistry.Utils.UnitarySynthesis.MeasuredParity;
    import QDKChemistry.Utils.UnitarySynthesis.QuantizeGivensDecomposition;
    import QDKChemistry.Utils.UnitarySynthesis.QuantizeTrimmedRyAngles;
    import QDKChemistry.Utils.UnitarySynthesis.XorSigns;

    /// Circuit data of a dense real isometry from the C++
    /// `qdk::chemistry::utils::dense_isometry_synthesis`, applied as
    /// V → R₀ → CNOT → W₀ → R₁ → CNOT → W₁ → R₂ → B for two added qubits, V → R₀ → B for
    /// one, and B for none, where each Rⱼ is an Ry on one added qubit with an angle per input state.
    struct DenseIsometrySynthesis {
        /// Ry angles of each Rⱼ, one per input state.
        rotationAngles : Double[][],
        /// W₀ and W₁ on the input register; empty unless two qubits are added.
        mixingGivens : GivensDecomposition[],
        /// B on the joint input and added register.
        blockGivens : GivensDecomposition,
        /// V on the input register, or empty when V is omitted or no qubit is added.
        rightFactorGivens : GivensDecomposition[],
        /// Widest swap network of the angle lookups, -1 to let each loader's cost model choose.
        maxSwapBits : Int,
        /// Qubits of the input register, the low qubits of the target.
        numInputQubits : Int,
        /// Qubits added to the input register, the high qubits of the target.
        numAddedQubits : Int,
        rotationBitPrecision : Int,
    }

    /// Circuit data of a sparse real isometry U = P_r · B · P_c from the C++
    /// `qdk::chemistry::utils::block_sparse_isometry_synthesis`.
    struct BlockSparseIsometrySynthesis {
        /// P_c|c⟩ = |columnPermutation[c]⟩.
        columnPermutation : Int[],
        /// P_r|v⟩ = |rowPermutation[v]⟩.
        rowPermutation : Int[],
        /// Block-diagonal B.
        blockGivens : GivensDecomposition,
        /// Widest swap network of the angle lookups, -1 to let each loader's cost model choose.
        maxSwapBits : Int,
        /// Qubits of the input register, the low qubits of the target.
        numInputQubits : Int,
        /// Qubits added to the input register, the high qubits of the target.
        numAddedQubits : Int,
        rotationBitPrecision : Int,
    }

    /// Returns the bit-string tables of a permutation and of its inverse.
    function PermutationData(permTargets : Int[], numBits : Int) : (Bool[][], Bool[][]) {
        mutable inverse = Repeated(0, Length(permTargets));
        for source in IndexRange(permTargets) {
            set inverse w/= permTargets[source] <- source;
        }
        (Mapped(IntAsBoolArray(_, numBits), permTargets), Mapped(IntAsBoolArray(_, numBits), inverse))
    }

    /// Applies |i⟩ → |P(i)⟩ by QROAM and returns the permuted `signs` combined with the
    /// signs from measuring out the loads. Both permutation tables are little-endian.
    internal operation ApplyPermutationDeferred(
        permTargets : Bool[][],
        invPermTargets : Bool[][],
        maxSwapBits : Int,
        target : Qubit[],
        signs : Bool[]
    ) : Bool[] {
        if All(fixed -> fixed, MappedOverRange(state -> BoolArrayAsInt(permTargets[state]) == state, IndexRange(permTargets))) {
            // The identity needs no lookup.
            return signs;
        }
        use loaded = Qubit[Length(target)];
        let (_, swapBits) = DeferredLoadCostAndWidth(Length(permTargets), Length(target), false, maxSwapBits);
        let loadSigns = LoadWordDeferred(permTargets, swapBits, target, [], loaded);
        ApplyToEachA(SWAP, Zipped(target, loaded));
        // `loaded` now holds P⁻¹ of the permuted state.
        let measured = ResultArrayAsBoolArray(ForEach(MResetX, loaded));
        MappedOverRange(
            state -> {
                let source = BoolArrayAsInt(invPermTargets[state]);
                (signs[source] != loadSigns[source % Length(loadSigns)]) != MeasuredParity(measured, invPermTargets[state])
            },
            IndexRange(signs)
        )
    }

    /// Applies a dense isometry to the little-endian `input` and the `added` qubits in |0⟩,
    /// using the prepared `phaseGradient` and a clean `angleReg` of the same length.
    /// One final lookup corrects the signs, plus one after R₁ for two added qubits.
    operation ApplyDenseIsometry(
        synthesis : DenseIsometrySynthesis,
        input : Qubit[],
        added : Qubit[],
        phaseGradient : Qubit[],
        angleReg : Qubit[]
    ) : Unit {
        let numAdded = Length(added);
        Fact(numAdded <= 2, "Dense isometry synthesis adds at most two qubits.");
        Fact(
            Length(synthesis.rotationAngles) == (numAdded == 2 ? 3 | numAdded),
            "Dense isometry data needs one multiplexed rotation per added qubit, or three for two."
        );
        Fact(
            Length(synthesis.mixingGivens) == (numAdded == 2 ? 2 | 0),
            "Dense isometry data needs two mixing unitaries for two added qubits and none otherwise."
        );
        Fact(Length(synthesis.rightFactorGivens) <= 1, "Dense isometry data has at most one right factor.");
        Fact(numAdded > 0 or IsEmpty(synthesis.rightFactorGivens), "Dense isometry data has no right factor without added qubits.");
        let inputDim = 1 <<< Length(input);
        let rotationBitPrecision = Length(phaseGradient);
        let maxSwapBits = synthesis.maxSwapBits;
        // A Givens layer on an n-qubit register is addressed by its n - 1 upper qubits.
        let blockAddresses = (inputDim <<< numAdded) / 2;
        let blockGivens = QuantizeGivensDecomposition(synthesis.blockGivens, blockAddresses, rotationBitPrecision, maxSwapBits);
        // Givens operations take most-significant-first registers.
        let givensInput = Reversed(input);
        if numAdded == 0 {
            ApplyRealUnitaryViaGivens(blockGivens, [], givensInput, phaseGradient, angleReg);
            return ();
        }
        let rotations = Mapped(QuantizeTrimmedRyAngles(_, rotationBitPrecision), synthesis.rotationAngles);
        let quantize = QuantizeGivensDecomposition(_, inputDim / 2, rotationBitPrecision, maxSwapBits);
        // Pending signs are indexed by the input, then by the added qubits they depend on.
        mutable signs = [false, size = inputDim];
        for givens in synthesis.rightFactorGivens {
            set signs = ApplyGivensLayersDeferred(quantize(givens), [], givensInput, phaseGradient, angleReg, signs);
        }
        set signs = XorSigns(signs, ApplyMultiplexedRyDeferred(rotations[0], maxSwapBits, input, [], added[0], phaseGradient, angleReg));
        if numAdded == 2 {
            let (q0, q1) = (added[0], added[1]);
            let mixing = Mapped(quantize, synthesis.mixingGivens);
            CNOT(q1, q0);
            set signs = ApplyGivensLayersDeferred(mixing[0], [q0], givensInput, phaseGradient, angleReg, signs + signs);
            set signs = XorSigns(signs, ApplyMultiplexedRyDeferred(rotations[1], maxSwapBits, input, [q0], q1, phaseGradient, angleReg));
            // The next CNOT would make the signs depend on q0 while W₁ is controlled by q1.
            ApplySignTable(signs, input + [q0]);
            CNOT(q1, q0);
            let afterMixing = ApplyGivensLayersDeferred(mixing[1], [q1], givensInput, phaseGradient, angleReg, [false, size = 2 * inputDim]);
            let pending = XorSigns(afterMixing, ApplyMultiplexedRyDeferred(rotations[2], maxSwapBits, input, [q1], q0, phaseGradient, angleReg));
            set signs = pending[...inputDim - 1] + pending[...inputDim - 1] + pending[inputDim...] + pending[inputDim...];
        } else {
            set signs = signs + signs;
        }
        let target = input + added;
        set signs = ApplyGivensLayersDeferred(blockGivens, [], Reversed(target), phaseGradient, angleReg, signs);
        ApplySignTable(signs, target);
    }

    /// Applies a sparse isometry U = P_r · B · P_c to the little-endian register `input + added`,
    /// correcting both permutations and the block rotations in one final sign lookup.
    operation ApplyBlockSparseIsometry(
        synthesis : BlockSparseIsometrySynthesis,
        input : Qubit[],
        added : Qubit[],
        phaseGradient : Qubit[],
        angleReg : Qubit[]
    ) : Unit {
        let target = input + added;
        let totalBits = Length(target);
        Fact(
            Length(synthesis.columnPermutation) == 1 <<< totalBits and Length(synthesis.rowPermutation) == 1 <<< totalBits,
            "Sparse isometry permutations need one entry per basis state of the target register."
        );
        let (colPermData, colInvPermData) = PermutationData(synthesis.columnPermutation, totalBits);
        let (rowPermData, rowInvPermData) = PermutationData(synthesis.rowPermutation, totalBits);
        let blockGivens = QuantizeGivensDecomposition(synthesis.blockGivens, 1 <<< (totalBits - 1), Length(phaseGradient), synthesis.maxSwapBits);
        mutable signs = ApplyPermutationDeferred(colPermData, colInvPermData, synthesis.maxSwapBits, target, [false, size = 1 <<< totalBits]);
        // The Givens layers act on the most-significant-first view of the register.
        set signs = ApplyGivensLayersDeferred(blockGivens, [], Reversed(target), phaseGradient, angleReg, signs);
        set signs = ApplyPermutationDeferred(rowPermData, rowInvPermData, synthesis.maxSwapBits, target, signs);
        ApplySignTable(signs, target);
    }

    /// Applies `isometry` to `qs` = `[input | added | phaseGradient]`, whose last
    /// `rotationBitPrecision` qubits hold a prepared phase gradient, with a clean angle register.
    operation ApplyIsometryOnRegister(
        numInputQubits : Int,
        numAddedQubits : Int,
        rotationBitPrecision : Int,
        isometry : (Qubit[], Qubit[], Qubit[], Qubit[]) => Unit,
        qs : Qubit[]
    ) : Unit {
        let numTargetQubits = numInputQubits + numAddedQubits;
        Fact(
            Length(qs) == numTargetQubits + rotationBitPrecision,
            "The register must hold the target qubits followed by the phase gradient."
        );
        use angleReg = Qubit[rotationBitPrecision];
        isometry(qs[...numInputQubits - 1], qs[numInputQubits..numTargetQubits - 1], qs[numTargetQubits...], angleReg);
    }

    /// `ApplyIsometryOnRegister` on the target qubits alone, with its own phase gradient.
    operation ApplyIsometryOnTarget(
        numInputQubits : Int,
        numAddedQubits : Int,
        rotationBitPrecision : Int,
        isometry : (Qubit[], Qubit[], Qubit[], Qubit[]) => Unit,
        target : Qubit[]
    ) : Unit {
        use phaseGradient = Qubit[rotationBitPrecision];
        within {
            PreparePhaseGradientState(phaseGradient);
        } apply {
            ApplyIsometryOnRegister(numInputQubits, numAddedQubits, rotationBitPrecision, isometry, target + phaseGradient);
        }
    }

    /// Returns `ApplyDenseIsometry` on the target `[input | added]`, with its own phase gradient.
    function MakeDenseIsometryOp(synthesis : DenseIsometrySynthesis) : Qubit[] => Unit {
        ApplyIsometryOnTarget(synthesis.numInputQubits, synthesis.numAddedQubits, synthesis.rotationBitPrecision, ApplyDenseIsometry(synthesis, _, _, _, _), _)
    }

    /// Returns `ApplyDenseIsometry` on `[input | added | phaseGradient]`, whose prepared phase
    /// gradient is left in its state.
    function MakeDenseIsometryOpWithPhaseGradient(synthesis : DenseIsometrySynthesis) : Qubit[] => Unit {
        ApplyIsometryOnRegister(synthesis.numInputQubits, synthesis.numAddedQubits, synthesis.rotationBitPrecision, ApplyDenseIsometry(synthesis, _, _, _, _), _)
    }

    /// Circuit entry point for a dense isometry, leaving the output on the allocated target.
    operation MakeDenseIsometryCircuit(synthesis : DenseIsometrySynthesis) : Unit {
        use target = Qubit[synthesis.numInputQubits + synthesis.numAddedQubits];
        MakeDenseIsometryOp(synthesis)(target);
    }

    /// Returns `ApplyBlockSparseIsometry` on the target, with its own phase gradient.
    function MakeBlockSparseIsometryOp(synthesis : BlockSparseIsometrySynthesis) : Qubit[] => Unit {
        ApplyIsometryOnTarget(synthesis.numInputQubits, synthesis.numAddedQubits, synthesis.rotationBitPrecision, ApplyBlockSparseIsometry(synthesis, _, _, _, _), _)
    }

    /// Returns `ApplyBlockSparseIsometry` on `[target | phaseGradient]`, as for dense isometries.
    function MakeBlockSparseIsometryOpWithPhaseGradient(synthesis : BlockSparseIsometrySynthesis) : Qubit[] => Unit {
        ApplyIsometryOnRegister(synthesis.numInputQubits, synthesis.numAddedQubits, synthesis.rotationBitPrecision, ApplyBlockSparseIsometry(synthesis, _, _, _, _), _)
    }

    /// Circuit entry point for a sparse isometry, leaving the output on the allocated target.
    operation MakeBlockSparseIsometryCircuit(synthesis : BlockSparseIsometrySynthesis) : Unit {
        use target = Qubit[synthesis.numInputQubits + synthesis.numAddedQubits];
        MakeBlockSparseIsometryOp(synthesis)(target);
    }
}
