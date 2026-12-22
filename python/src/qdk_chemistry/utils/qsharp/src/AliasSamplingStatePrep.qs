// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Alias sampling state preparation.
/// Reference: Babbush et al. arXiv:1805.03662, Fig. 11.
namespace QDKChemistry.Utils.AliasSampling {

    import Std.Arithmetic.ApplyIfGreaterLE;
    import Std.Arrays.Filtered;
    import Std.Arrays.ForEach;
    import Std.Arrays.MappedOverRange;
    import Std.Arrays.Reversed;
    import Std.Arrays.SequenceI;
    import Std.Arrays.Zipped;
    import Std.Canon.ApplyToEachCA;
    import Std.Convert.IntAsBoolArray;
    import Std.Convert.IntAsDouble;
    import Std.Convert.ResultArrayAsBoolArray;
    import Std.Core.Length;
    import Std.Diagnostics.Fact;
    import Std.Math.AbsD;
    import Std.Math.BitSizeI;
    import Std.Math.Floor;
    import Std.Math.IsInfinite;
    import Std.Math.IsNaN;
    import Std.Math.MinI;
    import Std.Math.Sqrt;
    import Std.Measurement.MResetX;
    import Std.StatePreparation.PreparePureStateD;
    import Std.Arrays.Fold;
    import Std.Arrays.Mapped;
    import Std.Arrays.Sorted;
    import QDKChemistry.Utils.SelectSwap.ComputeOptimalLambda2D;
    import QDKChemistry.Utils.SelectSwapDirty.ComputeOptimalDirtySwapBits2D;
    import QDKChemistry.Utils.SelectSwap.SelectSwap2D;
    import QDKChemistry.Utils.SelectSwap.SelectSwapClean;
    import QDKChemistry.Utils.UnaryIteration.UnaryIterationWithControl;

    /// Parameters for alias sampling state preparation.
    struct AliasSamplingParams {
        /// Sampling weights |c|^2 of the state to prepare, length L.
        coefficients : Double[],
        /// Number of bits μ for keep-coefficient precision.
        bitsPrecision : Int,
        /// Number of qubits for the index register: ⌈log₂ L⌉.
        numIndexQubits : Int,
        /// Total number of qubits to allocate (index + uniform + flag + qromOutput).
        numQubits : Int,
    }

    /// Compute the discretized probability distribution for alias sampling.
    ///
    /// Returns (keepCoefficients, alternateIndices) where:
    ///   keepCoefficients[i] = discretized probability of keeping index i
    ///   alternateIndices[i] = alias index to swap to if comparison fails
    function DiscretizedProbabilityDistribution(
        bitsPrecision : Int,
        coefficients : Double[],
    ) : (Int[], Int[]) {
        let nCoeffs = Length(coefficients);
        let barHeight = 1 <<< bitsPrecision;
        let maxKeep = barHeight - 1;

        // Normalize probabilities
        mutable total = 0.0;
        for i in 0..nCoeffs - 1 {
            set total += AbsD(coefficients[i]);
        }

        Fact(
            not IsNaN(total) and not IsInfinite(total),
            "alias sampling requires coefficients with a finite total"
        );
        Fact(total > 0.0, "alias sampling requires at least one non-zero coefficient");

        // Scale to bar height × nCoeffs by flooring, keeping the fractional
        // remainder per index for largest-remainder (Hamilton) apportionment.
        let targetTotal = barHeight * nCoeffs;
        mutable scaledProbs : Int[] = [];
        mutable scaledTotal = 0;
        mutable remainders : Double[] = [];
        for i in 0..nCoeffs - 1 {
            let exact = AbsD(coefficients[i]) / total * IntAsDouble(targetTotal);
            let base = Floor(exact);
            set scaledProbs += [base];
            set scaledTotal += base;
            // Zero coefficients must never receive weight, so mark them with a
            // sentinel remainder below any real one so they are never chosen.
            set remainders += [AbsD(coefficients[i]) > 0.0 ? exact - IntAsDouble(base) | -1.0];
        }

        // Distribute leftover units to the largest remainders first, ties by ascending index.
        // Flooring keeps the residual non-negative, so bar heights only increase. Sorting once
        // costs O(L log L); rescanning every remainder per leftover unit would be O(L²).
        let residual = MinI(targetTotal - scaledTotal, nCoeffs);
        let finalRemainders = remainders;
        let byRemainder = Sorted(
            (i, j) -> finalRemainders[i] > finalRemainders[j] or (finalRemainders[i] == finalRemainders[j] and i <= j),
            MappedOverRange(i -> i, 0..nCoeffs - 1)
        );
        for k in 0..residual - 1 {
            let bestIdx = byRemainder[k];
            // Sentinel remainders mark zero coefficients, which must never gain weight.
            if finalRemainders[bestIdx] >= 0.0 {
                set scaledProbs w/= bestIdx <- scaledProbs[bestIdx] + 1;
            }
        }

        // Initialize keep and alt arrays
        mutable keepCoeff : Int[] = [];
        mutable altIndex : Int[] = [];
        for i in 0..nCoeffs - 1 {
            set keepCoeff += [maxKeep];
            set altIndex += [i];
        }

        // Partition into small and large
        mutable small : Int[] = [];
        mutable large : Int[] = [];
        for i in 0..nCoeffs - 1 {
            if scaledProbs[i] < barHeight {
                set small += [i];
            } else {
                set large += [i];
            }
        }

        // Walker alias construction
        mutable si = 0;
        mutable li = 0;
        while si < Length(small) and li < Length(large) {
            let s = small[si];
            let l = large[li];
            set keepCoeff w/= s <- scaledProbs[s];
            set altIndex w/= s <- l;
            set scaledProbs w/= l <- scaledProbs[l] - (barHeight - scaledProbs[s]);
            set si += 1;
            if scaledProbs[l] < barHeight {
                set small += [l];
            } else {
                set large += [l];
            }
            set li += 1;
        }

        return (keepCoeff, altIndex);
    }

    /// Build 3D QROM table for conditional alias sampling with sign bits and
    /// optional free-rider data.
    ///
    /// Returns Bool[][][] of shape [nCond][nPaddedIdx][dataBits], suitable for
    /// SelectSwap2D with outerAddress=conditionalRegister, innerAddress=indexRegister.
    ///
    /// Each row encodes: keepCoeff[μ] + altIndex[nIdx] + signOrig[1] + signAlt[1] + freeRider[*].
    ///
    /// Before splitting off any swap bits, the binary lookup addresses a word by
    /// `condition * 2^nIndexBits + index`.
    /// For example, three coefficients use two index bits, so successive conditions start
    /// four words apart. Padding makes that stride explicit and keeps the lookup width
    /// consistent with the SOSSA cost model, even for a single coefficient on one qubit.
    function BuildConditionalAliasTable3D(
        coefficients : Double[][],
        freeRiderData : Bool[][],
        bitsPrecision : Int,
        nIndexBits : Int
    ) : Bool[][][] {
        let nCond = Length(coefficients);
        let nCoeffs = Length(coefficients[0]);
        let nPaddedIdx = 1 <<< nIndexBits;
        let nFreeRiderBits = if Length(freeRiderData) > 0 { Length(freeRiderData[0]) } else { 0 };
        let maxKeep = (1 <<< bitsPrecision) - 1;

        mutable result : Bool[][][] = [];
        for c in 0..nCond - 1 {
            let squaredCoeffs = Mapped(x -> x * x, coefficients[c]);
            let rowTotal = Fold((acc, x) -> acc + x, 0.0, squaredCoeffs);
            let safeCoeffs = if rowTotal > 0.0 {
                squaredCoeffs
            } else {
                MappedOverRange(i -> if i == 0 { 1.0 } else { 0.0 }, 0..nCoeffs - 1)
            };
            let (keepCoeff, altIndex) = DiscretizedProbabilityDistribution(bitsPrecision, safeCoeffs);
            mutable innerData : Bool[][] = [];
            for b in 0..nPaddedIdx - 1 {
                if b < nCoeffs {
                    let signBit = coefficients[c][b] < 0.0;
                    let signAltBit = coefficients[c][altIndex[b]] < 0.0;
                    set innerData += [
                        IntAsBoolArray(keepCoeff[b], bitsPrecision) + IntAsBoolArray(altIndex[b], nIndexBits) + [signBit, signAltBit] + (if nFreeRiderBits > 0 { freeRiderData[c] } else { [] })
                    ];
                } else {
                    // An unused address maps to itself with positive sign. Keep the condition's
                    // free-rider bits intact, but never include this slot in the sampled distribution.
                    set innerData += [
                        IntAsBoolArray(maxKeep, bitsPrecision) + IntAsBoolArray(b, nIndexBits) + [false, false] + (if nFreeRiderBits > 0 { freeRiderData[c] } else { [] })
                    ];
                }
            }
            set result += [innerData];
        }
        return result;
    }

    /// Create an alias sampling state preparation callable.
    function MakeAliasSamplingOp(params : AliasSamplingParams) : Qubit[] => Unit is Adj + Ctl {
        AliasSamplingPrepare(params, _)
    }

    /// Prepare a uniform superposition over |0⟩ .. |nStates - 1⟩ without ancillas.
    ///
    /// `Std.StatePreparation.PrepareUniformSuperposition` allocates an ancilla that is
    /// only guaranteed to return to |0⟩ when the register still holds the exact state it
    /// prepared. PREPARE† in a qubitized walk is applied after SELECT has imprinted a
    /// phase, so that guarantee does not hold and the ancilla is released dirty. This
    /// variant is ancilla-free, so its adjoint is exact for any intervening phase.
    ///
    /// A power-of-two `nStates` keeps the plain Hadamard preparation; other counts use a
    /// multiplexed rotation over the padded index space.
    internal operation PreparePhaseSafeUniformSuperposition(
        nStates : Int,
        register : Qubit[],
    ) : Unit is Adj + Ctl {
        let nQubits = Length(register);
        Fact(nStates > 0, "nStates must be positive.");
        Fact(nStates <= 1 <<< nQubits, "register is too small to hold nStates.");

        if (nStates &&& (nStates - 1)) == 0 {
            ApplyToEachCA(H, register[0..BitSizeI(nStates - 1) - 1]);
        } else {
            let amplitude = 1.0 / Sqrt(IntAsDouble(nStates));
            let coefficients = MappedOverRange(
                idx -> if idx < nStates { amplitude } else { 0.0 },
                0..(1 <<< nQubits) - 1
            );
            PreparePureStateD(coefficients, Reversed(register));
        }
    }

    /// Alias sampling state preparation.
    ///
    /// Prepares: |0⟩ → Σ_ℓ √(p̃_ℓ) |ℓ⟩|garbage_ℓ⟩
    ///
    /// **Warning:** The index register is entangled with the ancilla qubits (garbage).
    /// This operation is only useful as the PREPARE subroutine in a block encoding
    /// (LCU or qubitization), where PREPARE† is applied to uncompute the garbage
    /// and project onto the correct subspace.
    ///
    /// The index register carries amplitude √(|c_ℓ| / Σ_k |c_k|).
    /// Signs are not represented; the accompanying SELECT oracle should carry them.
    ///
    /// Register layout:
    ///   indexRegister[numIndexQubits] — output: sampled index ℓ
    ///   uniformRegister[bitsPrecision] — ancilla for comparison σ
    ///   flagQubit[1] — ancilla for alias resolution
    ///   qromOutput[bitsPrecision + numIndexQubits] — QROM target (keep_ℓ, alt_ℓ)
    operation AliasSamplingPrepare(
        params : AliasSamplingParams,
        qs : Qubit[],
    ) : Unit is Adj + Ctl {
        let nIndexQubits = params.numIndexQubits;
        let mu = params.bitsPrecision;
        let nCoeffs = Length(params.coefficients);

        let indexRegister = qs[0..nIndexQubits - 1];
        let uniformRegister = qs[nIndexQubits..nIndexQubits + mu - 1];
        let flagQubit = qs[nIndexQubits + mu];
        let qromOutput = qs[nIndexQubits + mu + 1..2 * nIndexQubits + 2 * mu];

        let (keepCoeff, altIndex) = DiscretizedProbabilityDistribution(mu, params.coefficients);

        let nPadded = 1 <<< nIndexQubits;
        let maxKeep = (1 <<< mu) - 1;

        // Build QROM data table: (keep_ℓ, alt_ℓ) for each index
        let selectData = MappedOverRange(
            idx -> if idx < nCoeffs {
                IntAsBoolArray(keepCoeff[idx], mu) + IntAsBoolArray(altIndex[idx], nIndexQubits)
            } else {
                IntAsBoolArray(maxKeep, mu) + IntAsBoolArray(idx, nIndexQubits)
            },
            0..nPadded - 1
        );

        // Step 1: Uniform superposition over L terms
        PreparePhaseSafeUniformSuperposition(nCoeffs, indexRegister);

        // Step 2: H⊗μ on comparison register
        ApplyToEachCA(H, uniformRegister);

        // Step 3: QROM load via SELECT-SWAP network; PREPARE† erases it by measurement.
        SelectSwapClean(-1, selectData, indexRegister, qromOutput);

        // Step 4: Compare σ < keep_ℓ → keep, otherwise swap to alt_ℓ.
        let keepLoaded = qromOutput[0..mu - 1];
        let altLoaded = qromOutput[mu..mu + nIndexQubits - 1];
        ApplyIfGreaterLE(X, keepLoaded, uniformRegister, flagQubit);
        X(flagQubit);

        // Step 5: Conditional swap index ↔ alt
        for i in 0..nIndexQubits - 1 {
            Controlled SWAP([flagQubit], (indexRegister[i], altLoaded[i]));
        }
    }

    /// Swap width of the conditional alias lookup, the best within `maxSwapBits` (-1 for any).
    /// A non-zero `availableDirty` prices the borrowed network on a lender of that size.
    /// SOSSA costs its free-rider placement with this too, so the costed width is the built one.
    internal function ConditionalAliasSwapBits(
        numConditions : Int,
        numInnerData : Int,
        numBits : Int,
        maxSwapBits : Int,
        availableDirty : Int,
    ) : Int {
        if availableDirty == 0 {
            ComputeOptimalLambda2D(numConditions, numInnerData, numBits, true, maxSwapBits)
        } else {
            ComputeOptimalDirtySwapBits2D(numConditions, numInnerData, numBits, true, availableDirty, maxSwapBits)
        }
    }

    /// Conditional alias sampling PREPARE (2D) — prepares
    /// |c⟩|0⟩ → |c⟩ Σ_ℓ √(p̃_{c,ℓ}) e^{iπ·sign_{c,ℓ}} |ℓ⟩|garbage⟩.
    ///
    /// Register layout:
    ///   conditionalRegister — outer address (x_o)
    ///   indexRegister — output sampled index (b)
    ///   uniformRegister[μ] — ancilla for comparison
    ///   flagQubit[1] — ancilla for alias resolution
    ///   qromOutput[μ + nIdx + 2] — QROM target (keep, alt, signOrig, signAlt)
    operation ConditionalAliasSamplingPrepare(
        coefficients : Double[][],
        bitsPrecision : Int,
        numSwapBits : Int,
        conditionalRegister : Qubit[],
        indexRegister : Qubit[],
        uniformRegister : Qubit[],
        flagQubit : Qubit,
        qromOutput : Qubit[],
    ) : Unit is Adj {
        ConditionalAliasSamplingPrepareWithFreeRider(
            coefficients,
            [],
            bitsPrecision,
            numSwapBits,
            conditionalRegister,
            indexRegister,
            uniformRegister,
            flagQubit,
            qromOutput,
            [],
            []
        );
    }

    /// Conditional alias sampling state preparation with free-rider data — prepares
    /// |c⟩|0⟩ → |c⟩ Σ_ℓ √(p̃_{c,ℓ}) e^{iπ·sign_{c,ℓ}} |ℓ⟩|garbage⟩ ⊗ |data_c⟩.
    ///
    /// "Free rider" = classical data that depends only on the conditional register
    /// (not on the sampled index), appended to every QROM row for that condition.
    ///
    /// Circuit (arXiv:2502.15882v1, Table A):
    ///   1. PreparePhaseSafeUniformSuperposition on indexRegister
    ///   2. H⊗μ on uniformRegister
    ///   3. SelectSwap2D: (cond, idx) → (keep, alt, signOrig, signAlt, freeRider)
    ///   4. Compare σ ≥ keep → set flag
    ///   5. Conditional swap index ↔ alt
    ///   6. Conditional swap signOrig ↔ signAlt
    ///   7. Z(signOrig) for sign encoding
    /// `numSwapBits` caps the swap width (-1 free, 0 `Select`) during selection; a non-empty `dirty` lends the block.
    operation ConditionalAliasSamplingPrepareWithFreeRider(
        coefficients : Double[][],
        freeRiderData : Bool[][],
        bitsPrecision : Int,
        numSwapBits : Int,
        conditionalRegister : Qubit[],
        indexRegister : Qubit[],
        uniformRegister : Qubit[],
        flagQubit : Qubit,
        qromOutput : Qubit[],
        freeRiderRegister : Qubit[],
        dirty : Qubit[],
    ) : Unit is Adj {
        let nIndexBits = Length(indexRegister);
        let nCoeffs = Length(coefficients[0]);

        // Build 3D table for Select2D: shape [nCond][2^nIdx][dataBits]
        let table3D = BuildConditionalAliasTable3D(
            coefficients,
            freeRiderData,
            bitsPrecision,
            nIndexBits
        );
        PrepareFromAliasTable(
            table3D, nCoeffs, bitsPrecision, numSwapBits, conditionalRegister, indexRegister,
            uniformRegister, flagQubit, qromOutput, freeRiderRegister, dirty
        );
    }

    /// `nCoeffs` counts outcomes, not address slots. Preparing over the padded row length
    /// would assign probability to indices that do not represent coefficients.
    internal operation PrepareFromAliasTable(
        table3D : Bool[][][],
        nCoeffs : Int,
        bitsPrecision : Int,
        numSwapBits : Int,
        conditionalRegister : Qubit[],
        indexRegister : Qubit[],
        uniformRegister : Qubit[],
        flagQubit : Qubit,
        qromOutput : Qubit[],
        freeRiderRegister : Qubit[],
        dirty : Qubit[],
    ) : Unit is Adj {
        let nIndexBits = Length(indexRegister);
        PreparePhaseSafeUniformSuperposition(nCoeffs, indexRegister);
        ApplyToEachCA(H, uniformRegister);

        // 2D QROM load — outer=conditionalRegister, inner=indexRegister.
        let nCond = Length(table3D);
        let nInnerData = Length(table3D[0]);
        let m = Length(qromOutput) + Length(freeRiderRegister);
        // The table is fixed, but the caller supplies the borrowed qubits at execution time.
        let lambda = ConditionalAliasSwapBits(nCond, nInnerData, m, numSwapBits, Length(dirty));
        SelectSwap2D(
            table3D,
            lambda,
            true,
            conditionalRegister,
            indexRegister,
            dirty,
            qromOutput + freeRiderRegister
        );

        let keepCoeffLoaded = qromOutput[0..bitsPrecision - 1];
        let altIndexReg = qromOutput[bitsPrecision..bitsPrecision + nIndexBits - 1];
        let signOrigQubit = qromOutput[bitsPrecision + nIndexBits];
        let signAltQubit = qromOutput[bitsPrecision + nIndexBits + 1];
        ApplyIfGreaterLE(X, keepCoeffLoaded, uniformRegister, flagQubit);
        X(flagQubit);

        for i in 0..nIndexBits - 1 {
            Controlled SWAP([flagQubit], (indexRegister[i], altIndexReg[i]));
        }

        Controlled SWAP([flagQubit], (signOrigQubit, signAltQubit));
        Z(signOrigQubit);
    }

    /// One-hot lookup iterates over the inner indices instead of flattening the conditions.
    /// Trim each row to the reachable words: its length determines both the size of the
    /// uniform superposition and the number of leaves visited during lookup and erasure.
    internal function BuildOneHotAliasTable(
        coefficients : Double[][],
        bitsPrecision : Int,
        nIndexBits : Int,
    ) : Bool[][][] {
        let nCoeffs = Length(coefficients[0]);
        let table = BuildConditionalAliasTable3D(coefficients, [], bitsPrecision, nIndexBits);
        Mapped(row -> row[0..nCoeffs - 1], table)
    }

    /// Conditional alias sampling PREPARE whose lookup reads the condition from a one-hot register.
    ///
    /// Prepares the same state as `ConditionalAliasSamplingPrepareWithFreeRider` without free-rider data,
    /// but `oneHotRegister[c]` (one qubit per condition, exactly one set) replaces the binary condition
    /// register, so the (keep, alt, signOrig, signAlt) word is loaded by `OneHotTableLookup` instead of a
    /// 2D QROAM (arXiv:2611.09822, App. I).
    operation ConditionalAliasSamplingPrepareOneHot(
        coefficients : Double[][],
        bitsPrecision : Int,
        oneHotRegister : Qubit[],
        indexRegister : Qubit[],
        uniformRegister : Qubit[],
        flagQubit : Qubit,
        qromOutput : Qubit[],
    ) : Unit is Adj {
        let table = BuildOneHotAliasTable(coefficients, bitsPrecision, Length(indexRegister));
        PrepareOneHotFromAliasTable(
            table, bitsPrecision, oneHotRegister, indexRegister, uniformRegister, flagQubit, qromOutput
        );
    }

    internal operation PrepareOneHotFromAliasTable(
        table : Bool[][][],
        bitsPrecision : Int,
        oneHotRegister : Qubit[],
        indexRegister : Qubit[],
        uniformRegister : Qubit[],
        flagQubit : Qubit,
        qromOutput : Qubit[],
    ) : Unit is Adj {
        let nIndexBits = Length(indexRegister);
        PreparePhaseSafeUniformSuperposition(Length(table[0]), indexRegister);
        ApplyToEachCA(H, uniformRegister);
        OneHotTableLookup(table, oneHotRegister, indexRegister, qromOutput);

        let keepCoeffLoaded = qromOutput[0..bitsPrecision - 1];
        let altIndexReg = qromOutput[bitsPrecision..bitsPrecision + nIndexBits - 1];
        let signOrigQubit = qromOutput[bitsPrecision + nIndexBits];
        let signAltQubit = qromOutput[bitsPrecision + nIndexBits + 1];
        ApplyIfGreaterLE(X, keepCoeffLoaded, uniformRegister, flagQubit);
        X(flagQubit);

        for i in 0..nIndexBits - 1 {
            Controlled SWAP([flagQubit], (indexRegister[i], altIndexReg[i]));
        }

        Controlled SWAP([flagQubit], (signOrigQubit, signAltQubit));
        Z(signOrigQubit);
    }

    /// XOR `data[c][b]` into `target`, with c one-hot in `oneHotRegister` and b binary in `address`.
    ///
    /// Unary iteration over b exposes one leaf control per b; at that leaf, bit j of the word is the
    /// parity of the one-hot qubits {c : data[c][b][j]}, gathered with CNOTs onto one of them, so it
    /// costs one Toffoli per nonzero (b, j) column and no Toffoli at all for the condition.
    /// The adjoint erases `target` by X-basis measurement and repairs each leaf's phase with Cliffords.
    operation OneHotTableLookup(
        data : Bool[][][],
        oneHotRegister : Qubit[],
        address : Qubit[],
        target : Qubit[],
    ) : Unit is Adj {
        body (...) {
            UnaryIterationWithControl(address, Length(data[0]), (b, ctl) => {
                for j in 0..Length(target) - 1 {
                    let members = Filtered(c -> data[c][b][j], SequenceI(0, Length(data) - 1));
                    if Length(members) > 0 {
                        within {
                            for c in members[1...] {
                                CNOT(oneHotRegister[c], oneHotRegister[members[0]]);
                            }
                        } apply {
                            CCNOT(ctl, oneHotRegister[members[0]], target[j]);
                        }
                    }
                }
            });
        }
        adjoint (...) {
            let measured = ResultArrayAsBoolArray(ForEach(MResetX, target));
            UnaryIterationWithControl(address, Length(data[0]), (b, ctl) => {
                // Phase (-1)^(measured · data[c][b]) on one-hot qubit c; a static loop keeps QIR export adaptive-safe.
                for c in 0..Length(data) - 1 {
                    if Fold((parity, (m, d)) -> parity != (m and d), false, Zipped(measured, data[c][b])) {
                        CZ(ctl, oneHotRegister[c]);
                    }
                }
            });
        }
    }

    /// Circuit entry point for alias sampling.
    operation MakeAliasSamplingCircuit(
        coefficients : Double[],
        bitsPrecision : Int,
        numIndexQubits : Int,
        numQubits : Int,
    ) : Unit {
        let params = new AliasSamplingParams {
            coefficients = coefficients,
            bitsPrecision = bitsPrecision,
            numIndexQubits = numIndexQubits,
            numQubits = numQubits,
        };
        use qs = Qubit[numQubits];
        AliasSamplingPrepare(params, qs);
    }
}
