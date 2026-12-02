// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// QROM-based state preparation.
///
/// Uses SBM (Shende-Bullock-Markov) decomposition: n layers of multiplexed
/// Ry rotations. Each layer's rotation angles are loaded via SelectSwap QROM
/// and applied via phase gradient addition (RyViaPhaseGradient).
///
/// References:
///   - Shende, Bullock, Markov, IEEE TCAD 25(6) 1000 (2006), doi:10.1109/TCAD.2005.855930
namespace QDKChemistry.Utils.QROMStatePrep {

    import Std.Arrays.Chunks;
    import Std.Arrays.Partitioned;
    import Std.Arrays.Reversed;
    import Std.Arrays.Subarray;
    import Std.Canon.ApplyPauliFromBitString;
    import Std.Convert.IntAsBoolArray;
    import Std.Math.ArcCos;
    import Std.Math.ArcTan2;
    import Std.Math.MaxI;
    import Std.Math.MinD;
    import Std.Math.MinI;
    import Std.Math.Sqrt;
    import QDKChemistry.Utils.BinaryEncoding.ApplyExpansion;
    import QDKChemistry.Utils.BinaryEncoding.MatrixCompressionOp;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;
    import QDKChemistry.Utils.PhaseGradient.QuantizeRyAngle;
    import QDKChemistry.Utils.PhaseGradient.RyViaPhaseGradient;
    import QDKChemistry.Utils.SelectSwap.CreatePaddedData;
    import QDKChemistry.Utils.SelectSwap.SelectSwap;
    import QDKChemistry.Utils.SelectSwap.SwapDataOutputs;
    import Std.TableLookup.Select;

    /// Parameters for QROM-based state preparation.
    struct QROMStatePrepParams {
        /// Target amplitudes (real, need not be normalized), length L.
        amplitudes : Double[],
        /// Number of bits for rotation angle precision.
        rotationBitPrecision : Int,
        /// Number of qubits for the state register: ⌈log₂ L⌉.
        numStateQubits : Int,
        /// Bound on qubits beyond the state register, phase gradient included; -1 keeps the unbounded loader.
        maxAncillas : Int,
    }

    /// (Toffolis, ancillas beyond the state register) of one bounded SBM level with 2^n angles, load and erase.
    internal function BoundedLevelCost(n : Int, numSwapBits : Int, bRot : Int, measured : Bool) : (Int, Int) {
        let s = n - numSwapBits;
        let lookup = (1 <<< s) - 2;
        let swaps = 2 * ((1 <<< numSwapBits) - 1) * bRot;
        let unlookup = (1 <<< ((s + 1) / 2)) + (1 <<< (s / 2)) - (s + 2);
        let words = bRot * (1 <<< numSwapBits);
        let toffolis = lookup + swaps + (measured ? unlookup | lookup);
        let ancillas = words + bRot + (measured ? MaxI(s - 1, unlookup) | s - 1);
        (toffolis, MaxI(ancillas, words + 2 * bRot))
    }

    /// Swap width and erasure mode with the fewest Toffolis whose ancillas fit `maxAncillas`, else the leanest.
    internal function BoundedLevelLoader(n : Int, bRot : Int, maxAncillas : Int) : (Int, Bool) {
        mutable best = (0, false);
        mutable bestCost = BoundedLevelCost(n, 0, bRot, false);
        for numSwapBits in 0..n - 1 {
            for measured in [false, true] {
                let (toffolis, ancillas) = BoundedLevelCost(n, numSwapBits, bRot, measured);
                let (bestToffolis, bestAncillas) = bestCost;
                let fits = ancillas <= maxAncillas;
                let bestFits = bestAncillas <= maxAncillas;
                let cheaper = toffolis < bestToffolis or (toffolis == bestToffolis and ancillas < bestAncillas);
                if (fits and (not bestFits or cheaper)) or (not fits and not bestFits and ancillas < bestAncillas) {
                    set best = (numSwapBits, measured);
                    set bestCost = (toffolis, ancillas);
                }
            }
        }
        best
    }

    /// XORs `data[address]` into `target`; its adjoint repeats the lookup instead of erasing by measurement.
    internal operation ReloadedSelect(data : Bool[][], address : Qubit[], target : Qubit[]) : Unit is Adj {
        body (...) {
            Select(data, address, target);
        }
        adjoint self;
    }

    /// Compute the SBM rotation angles as quantized integers in a binary heap.
    ///
    /// Builds a probability tree p_i = Σ_{leaves(i)} |α_j|² and converts
    /// each node to the `QuantizeRyAngle` word of Ry(2θ_i), with θ_i = arccos(√(p_left / p_i)).
    ///
    /// # Output
    /// Int array of length 2^nQubits, indexed as a binary heap (root at index 1).
    internal function ComputeSBMAngles(
        coefficients : Double[],
        nQubits : Int,
        bRot : Int,
    ) : Int[] {
        let nCoeffs = 1 <<< nQubits;

        // Pad coefficients to 2^n.
        mutable coeffs = Repeated(0.0, nCoeffs);
        for i in 0..MinI(Length(coefficients), nCoeffs) - 1 {
            set coeffs w/= i <- coefficients[i];
        }

        // Build probability tree (binary heap, 1-indexed).
        // Leaves at [nCoeffs..2*nCoeffs-1] store |α_j|².
        mutable tree = Repeated(0.0, 2 * nCoeffs);
        for i in 0..nCoeffs - 1 {
            set tree w/= (nCoeffs + i) <- coeffs[i] * coeffs[i];
        }
        // Internal nodes = sum of children.
        for i in (nCoeffs - 1)..-1..1 {
            set tree w/= i <- tree[2 * i] + tree[2 * i + 1];
        }

        // Compute quantized angles.
        mutable angles = Repeated(0, nCoeffs);

        for level in 0..nQubits - 1 {
            let startIdx = 1 <<< level;
            let endIdx = (1 <<< (level + 1)) - 1;
            for node in startIdx..endIdx {
                let pTotal = tree[node];
                let pLeft = tree[2 * node];

                mutable angle = 0.0;
                if level == nQubits - 1 {
                    // Last level: the signed leaves give θ over the full circle, so signs need no fix-up.
                    let leaf = 2 * node - nCoeffs;
                    set angle = ArcTan2(coeffs[leaf + 1], coeffs[leaf]);
                } elif pTotal > 0.0 {
                    let cosVal = MinD(1.0, Sqrt(pLeft / pTotal));
                    set angle = ArcCos(cosVal);
                }

                set angles w/= node <- QuantizeRyAngle(2.0 * angle, bRot);
            }
        }

        return angles;
    }

    /// Converts a slice of the angle tree into QROM-compatible Bool[][] format.
    internal function ComputeQROMData(
        angleTree : Int[],
        startIdx : Int,
        count : Int,
        bRot : Int,
    ) : Bool[][] {
        mutable data : Bool[][] = [];
        for i in 0..count - 1 {
            set data += [IntAsBoolArray(angleTree[startIdx + i], bRot)];
        }
        return data;
    }

    /// QROM state preparation using SBM decomposition.
    ///
    /// Prepares: |0⟩^n → Σ_j c_j |j⟩ using n layers of multiplexed Ry rotations.
    ///
    /// Qubit ordering: `target` is little-endian, matching `Std.TableLookup.Select` and
    /// `ApplyControlledOnInt`, so the register can be handed straight to a SELECT oracle
    /// and coefficient `j` lands on register value `j`. SBM fixes the most significant
    /// bit first, so the layer loop walks `target` in reverse.
    ///
    /// # Input
    /// ## params
    /// State preparation parameters.
    /// ## target
    /// State register (n qubits), initialized to |0...0⟩.
    /// ## phaseGradient
    /// Phase gradient ancilla (bRot qubits), pre-initialized.
    ///
    /// With `maxAncillas >= 0` each level instead swaps the selected word to the front of its own
    /// scratch, rotates from there, and erases it by measurement or by repeating the lookup, choosing
    /// the swap width and erasure with the fewest Toffolis that fit the bound.
    operation QROMStatePrepare(
        params : QROMStatePrepParams,
        target : Qubit[],
        phaseGradient : Qubit[],
    ) : Unit is Adj + Ctl {
        let n = params.numStateQubits;
        let bRot = params.rotationBitPrecision;
        let angleTree = ComputeSBMAngles(params.amplitudes, n, bRot);

        // SBM fixes the most significant bit first, so walk the LE register in reverse.
        let msbFirst = Reversed(target);

        if params.maxAncillas >= 0 {
            for level in 0..n - 1 {
                let (numSwapBits, measured) = BoundedLevelLoader(level, bRot, params.maxAncillas);
                let numSelectBits = level - numSwapBits;
                let data = ComputeQROMData(angleTree, 1 <<< level, 1 <<< level, bRot);
                let table = CreatePaddedData(data, level, bRot, numSelectBits);
                let address = Partitioned([numSelectBits], Reversed(msbFirst[0..level - 1]));
                use scratch = Qubit[bRot * (1 <<< numSwapBits)];
                let words = Chunks(bRot, scratch);
                within {
                    if measured {
                        Select(table, address[0], scratch);
                    } else {
                        ReloadedSelect(table, address[0], scratch);
                    }
                    SwapDataOutputs(address[1], words);
                } apply {
                    RyViaPhaseGradient(msbFirst[level], words[0], phaseGradient);
                }
            }
        } else {
            use angleReg = Qubit[bRot];
            for level in 0..n - 1 {
                let targetQubit = msbFirst[level];

                if level == 0 {
                    // Root level: single unconditional rotation Ry(2θ_root).
                    let angleBits = IntAsBoolArray(angleTree[1], bRot);
                    within {
                        ApplyPauliFromBitString(PauliX, true, angleBits, angleReg);
                    } apply {
                        RyViaPhaseGradient(targetQubit, angleReg, phaseGradient);
                    }
                } else {
                    // Address = the already-fixed high bits, reversed back into LE for Select.
                    let address = Reversed(msbFirst[0..level - 1]);

                    let startIdx = 1 <<< level;
                    let numAngles = 1 <<< level;
                    let data = ComputeQROMData(angleTree, startIdx, numAngles, bRot);
                    within {
                        SelectSwap(-1, data, address, angleReg);
                    } apply {
                        RyViaPhaseGradient(targetQubit, angleReg, phaseGradient);
                    }
                }
            }
        }
    }

    /// Create a self-contained QROM state preparation callable.
    function MakeQROMStatePrepOp(params : QROMStatePrepParams) : Qubit[] => Unit is Adj + Ctl {
        (qs) => {
            use phaseGradient = Qubit[params.rotationBitPrecision];
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                QROMStatePrepare(params, qs, phaseGradient);
            }
        }
    }

    /// Create a QROM state preparation callable using a caller-owned phase gradient register.
    function MakeQROMStatePrepOpWithPhaseGradient(params : QROMStatePrepParams) : Qubit[] => Unit is Adj + Ctl {
        let n = params.numStateQubits;
        let bRot = params.rotationBitPrecision;
        (qs) => QROMStatePrepare(
            params,
            qs[0..n - 1],
            qs[n..n + bRot - 1]
        )
    }

    /// Circuit entry point for QROM state preparation (allocates qubits).
    ///
    /// An exported circuit has no caller to hand it a phase gradient, so it reuses the
    /// self-contained callable rather than repeating its allocate-prepare-uncompute body.
    operation MakeQROMStatePrepCircuit(
        amplitudes : Double[],
        rotationBitPrecision : Int,
        numStateQubits : Int,
        maxAncillas : Int,
    ) : Unit {
        let params = new QROMStatePrepParams {
            amplitudes = amplitudes,
            rotationBitPrecision = rotationBitPrecision,
            numStateQubits = numStateQubits,
            maxAncillas = maxAncillas,
        };
        use state = Qubit[numStateQubits];
        MakeQROMStatePrepOp(params)(state);
    }

    /// Prepares the dense stage on the `embeddingMap` qubits with a self-contained QROM preparation,
    /// then applies the binary-encoding and Gaussian-elimination expansion of sparse isometry.
    operation ComposeBinaryEncodingQROM(
        qromParams : QROMStatePrepParams,
        embeddingMap : Int[],
        binaryEncodingOps : MatrixCompressionOp[],
        gaussianEliminationOps : MatrixCompressionOp[],
        ancillaPool : Int[],
        qs : Qubit[],
    ) : Unit is Adj {
        {
            use phaseGradient = Qubit[qromParams.rotationBitPrecision];
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                QROMStatePrepare(qromParams, Subarray(embeddingMap, qs), phaseGradient);
            }
        }
        ApplyExpansion(binaryEncodingOps, gaussianEliminationOps, qs, ancillaPool);
    }

    /// Returns a callable that applies `ComposeBinaryEncodingQROM`.
    function MakeComposeBinaryEncodingQROMOp(
        qromParams : QROMStatePrepParams,
        embeddingMap : Int[],
        binaryEncodingOps : MatrixCompressionOp[],
        gaussianEliminationOps : MatrixCompressionOp[],
        ancillaPool : Int[],
    ) : Qubit[] => Unit is Adj {
        ComposeBinaryEncodingQROM(qromParams, embeddingMap, binaryEncodingOps, gaussianEliminationOps, ancillaPool, _)
    }

    /// Circuit entry point for `ComposeBinaryEncodingQROM`.
    operation MakeComposeBinaryEncodingQROMCircuit(
        qromParams : QROMStatePrepParams,
        embeddingMap : Int[],
        binaryEncodingOps : MatrixCompressionOp[],
        gaussianEliminationOps : MatrixCompressionOp[],
        numQubits : Int,
        ancillaPool : Int[],
    ) : Unit {
        use qs = Qubit[numQubits];
        ComposeBinaryEncodingQROM(qromParams, embeddingMap, binaryEncodingOps, gaussianEliminationOps, ancillaPool, qs);
    }
}
