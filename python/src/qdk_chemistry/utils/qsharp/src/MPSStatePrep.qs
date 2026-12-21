// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.

/// MPS state preparation one site at a time, with dense site isometries (`MPSSequential`) or
/// block-sparse ones exploiting symmetry (`MPSSparse`)
/// (Berry et al., PRX Quantum 6, 020327; Rupprecht & Wölk, arXiv:2605.28489).
namespace QDKChemistry.Utils.MPSStatePrep {

    import Std.Arithmetic.IncByI;
    import Std.Arrays.All;
    import Std.Arrays.Enumerated;
    import Std.Arrays.Flattened;
    import Std.Arrays.Mapped;
    import Std.Arrays.MappedOverRange;
    import Std.Arrays.Reversed;
    import Std.Arrays.Sorted;
    import Std.Arrays.Subarray;
    import Std.Canon.ApplyToEachA;
    import Std.Convert.IntAsDouble;
    import Std.Diagnostics.Fact;
    import Std.Math.ArcCos;
    import Std.Math.BitSizeI;
    import Std.Math.MinI;
    import Std.Math.Sqrt;
    import QDKChemistry.Utils.IsometrySynthesis.ApplyDenseIsometry;
    import QDKChemistry.Utils.IsometrySynthesis.ApplySparseIsometry;
    import QDKChemistry.Utils.IsometrySynthesis.DenseIsometrySynthesis;
    import QDKChemistry.Utils.IsometrySynthesis.SparseIsometrySynthesis;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;
    import QDKChemistry.Utils.QROMStatePrep.QROMStatePrepParams;
    import QDKChemistry.Utils.QROMStatePrep.QROMStatePrepare;
    import QDKChemistry.Utils.UnitarySynthesis.ApplyControlledMultiplexedRy;
    import QDKChemistry.Utils.UnitarySynthesis.QuantizeTrimmedRyAngles;

    /// Returns the qubit indices of `orbital` in the blocked Jordan-Wigner layout.
    internal function MPSSiteQubitIndices(numQubits : Int, numOrbitals : Int, orbital : Int) : Int[] {
        MappedOverRange(channel -> channel * numOrbitals + orbital, 0..numQubits / numOrbitals - 1)
    }

    /// Returns the qubits of `orbital`; see `MPSSiteQubitIndices`.
    internal function MPSSiteQubits(state : Qubit[], numOrbitals : Int, orbital : Int) : Qubit[] {
        Subarray(MPSSiteQubitIndices(Length(state), numOrbitals, orbital), state)
    }

    /// Converts MPS chain-order fermionic signs to the blocked Jordan-Wigner convention.
    internal operation ApplyMPSFermionicOrderSigns(siteToOrbitalOrder : Int[], state : Qubit[]) : Unit is Adj {
        let numSites = Length(siteToOrbitalOrder);
        let numQubits = Length(state);
        // Element-wise checks, because QIR generation does not support whole-array comparison.
        if numQubits == 2 * numSites and numSites >= 6 and All((index, orbital) -> index == orbital, Enumerated(siteToOrbitalOrder)) {
            within {
                // α_j holds the parity of α_j, ..., α_{N-1}.
                for j in numSites - 1..-1..2 {
                    CNOT(state[j], state[j - 1]);
                }
            } apply {
                for j in 1..numSites - 1 {
                    CZ(state[numSites + j - 1], state[j]);
                }
            }
        } else {
            for first in 0..numSites - 1 {
                let firstModes = MPSSiteQubitIndices(numQubits, numSites, siteToOrbitalOrder[first]);
                for second in first + 1..numSites - 1 {
                    // The modes of an earlier site are created before those of a later site.
                    for firstMode in firstModes {
                        for secondMode in MPSSiteQubitIndices(numQubits, numSites, siteToOrbitalOrder[second]) {
                            if firstMode > secondMode {
                                CZ(state[firstMode], state[secondMode]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Adds k - l for a channel kl (change in 2S) or an occupation kl (change in 2M).
    internal operation AddSpinStep(site : Qubit[], register : Qubit[]) : Unit is Adj {
        Controlled IncByI([site[0]], (1, register));
        Controlled IncByI([site[1]], ((1 <<< Length(register)) - 1, register));
    }

    /// Clebsch-Gordan Ry angles indexed by signed 2M_R (low bits) and 2S_L (high bits).
    internal function ClebschGordanAngles(spinBits : Int) : Double[] {
        let projectionBits = spinBits + 1;
        mutable angles = [];
        for address in 0..(1 <<< (spinBits + projectionBits)) - 1 {
            let s = (address >>> projectionBits) + 1;
            let raw = address &&& ((1 <<< projectionBits) - 1);
            let m = raw >= 1 <<< spinBits ? raw - (1 <<< projectionBits) | raw;
            let valid = m <= s and -m <= s and (s + m) % 2 == 0;
            set angles += [valid ? -2.0 * ArcCos(Sqrt(IntAsDouble(s + m) / IntAsDouble(2 * s))) | 0.0];
        }
        angles
    }

    /// Uncouples the channel string in right-to-left order (Hennefarth et al., arXiv:2611.19728, App. C).
    internal operation UncoupleSpins(
        sites : Qubit[][], spinBits : Int, twoProjection : Int, maxSwapBits : Int,
        phaseGradient : Qubit[], angleReg : Qubit[]
    ) : Unit is Adj {
        use spin = Qubit[spinBits];
        use projection = Qubit[spinBits + 1];
        let modulus = 1 <<< Length(projection);
        let table = QuantizeTrimmedRyAngles(ClebschGordanAngles(spinBits), Length(angleReg));

        // A channel encodes 2(S_R - S_L). Sum the actual channels, not the target spin:
        // the sum must cancel even on an arbitrary input to a prepared-state reflection.
        for site in sites {
            AddSpinStep(site, spin);
        }
        within {
            ApplyXorInPlace((twoProjection + modulus) % modulus, projection);
        } apply {
            for site in sites {
                Adjoint AddSpinStep(site, spin);
                // The unprocessed prefix determines S_L, the processed suffix determines M_R.
                within {
                    CNOT(site[0], site[1]);
                } apply {
                    ApplyControlledMultiplexedRy(table, maxSwapBits, projection + spin, [site[1]], site[0], phaseGradient, angleReg);
                }
                Adjoint AddSpinStep(site, projection);
            }
            // Undo the projection updates from the output occupations, including off-sector inputs.
            for site in sites {
                AddSpinStep(site, projection);
            }
        }
    }

    /// Prepares an MPS one site at a time (Berry et al., PRX Quantum 6, 020327,
    /// https://doi.org/10.1103/PRXQuantum.6.020327).
    internal operation PrepareMPS<'Site>(
        initialStateVec : Double[],
        numSites : Int,
        siteToOrbitalOrder : Int[],
        siteDecompositions : 'Site[],
        applySite : ('Site, Qubit[], Qubit[], Qubit[], Qubit[]) => Unit is Adj,
        state : Qubit[],
        numBondQubits : Int,
        spinBits : Int,
        twoProjection : Int,
        maxSwapBits : Int,
        phaseGradient : Qubit[]
    ) : Unit is Adj {
        Fact(Length(siteDecompositions) == numSites - 1, "MPS preparation needs one decomposition per site after the first.");
        Fact(
            Length(state) == numSites or Length(state) == 2 * numSites,
            "The state register must hold one or two qubits per MPS site."
        );
        Fact(
            Length(siteToOrbitalOrder) == numSites and All((index, orbital) -> index == orbital, Enumerated(Sorted((a, b) -> a <= b, siteToOrbitalOrder))),
            "siteToOrbitalOrder must be a permutation of the MPS sites."
        );
        let qubitsPerSite = Length(state) / numSites;
        let initialBondBits = BitSizeI(Length(initialStateVec) / (1 <<< qubitsPerSite) - 1);
        Fact(
            Length(initialStateVec) == 1 <<< (qubitsPerSite + initialBondBits) and initialBondBits <= numBondQubits and numBondQubits <= Length(state) - qubitsPerSite,
            "The initial state must cover the first site and a power-of-two part of the bond register."
        );
        let rotationBitPrecision = Length(phaseGradient);

        // Keep the bond on the last sites, last site first and alpha before beta within a site.
        // As the bond shrinks its high bits become physical qubits. Nothing is discarded, even
        // when a reflection applies the adjoint to a state other than the one prepared here.
        let order = spinBits > 0 ? Reversed(siteToOrbitalOrder) | siteToOrbitalOrder;
        let sites = Mapped(orbital -> MPSSiteQubits(state, numSites, orbital), order);
        let bond = Flattened(Reversed(sites))[...numBondQubits - 1];
        let initReg = bond[...initialBondBits - 1] + sites[0];
        QROMStatePrepare(
            new QROMStatePrepParams {
                amplitudes = initialStateVec,
                rotationBitPrecision = rotationBitPrecision,
                numStateQubits = Length(initReg),
            },
            initReg,
            phaseGradient
        );

        {
            use angleReg = Qubit[rotationBitPrecision];
            for i in 1..numSites - 1 {
                let rightBits = MinI(numBondQubits, (numSites - i - 1) * qubitsPerSite);
                let target = bond[...rightBits - 1] + sites[i];
                let leftBits = MinI(numBondQubits, Length(target));
                applySite(siteDecompositions[i - 1], target[...leftBits - 1], target[leftBits...], phaseGradient, angleReg);
            }
            if spinBits > 0 {
                UncoupleSpins(sites, spinBits, twoProjection, maxSwapBits, phaseGradient, angleReg);
            }
        }
        ApplyMPSFermionicOrderSigns(siteToOrbitalOrder, state);
    }

    /// Prepares the state prefix, optionally using a caller-prepared trailing phase gradient.
    internal operation PrepareMPSOnRegister(
        numStateQubits : Int,
        twoProjection : Int,
        rotationBitPrecision : Int,
        sharedGradient : Bool,
        prepare : (Qubit[], Qubit[]) => Unit is Adj,
        qs : Qubit[]
    ) : Unit is Adj {
        Fact(
            sharedGradient ? Length(qs) == numStateQubits + rotationBitPrecision | Length(qs) >= numStateQubits,
            "The register must hold the MPS state and any requested shared phase gradient."
        );
        let state = qs[...numStateQubits - 1];
        // At |2M| = number of spatial orbitals, every orbital is singly occupied
        // with the same spin. The site permutation contributes only a global sign.
        if 2 * twoProjection == numStateQubits {
            ApplyToEachA(X, state[...twoProjection - 1]);
        } elif -2 * twoProjection == numStateQubits {
            ApplyToEachA(X, state[-twoProjection...]);
        } elif sharedGradient {
            prepare(state, qs[numStateQubits...]);
        } else {
            use phaseGradient = Qubit[rotationBitPrecision];
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                prepare(state, phaseGradient);
            }
        }
    }

    /// Parameters of a composable MPS sequential state preparation with dense site isometries.
    struct MPSSequentialParams {
        initialStateVec : Double[],
        numSites : Int,
        numQubitsPerSite : Int,
        siteToOrbitalOrder : Int[],
        rotationBitPrecision : Int,
        numBondQubits : Int,
        /// Zero for determinant input, otherwise the width of 2S.
        spinBits : Int,
        twoProjection : Int,
        maxSwapBits : Int,
        siteDecompositions : DenseIsometrySynthesis[],
    }

    /// `PrepareMPS` with the site isometries applied by `ApplyDenseIsometry`.
    operation MPSSequential(params : MPSSequentialParams, state : Qubit[], phaseGradient : Qubit[]) : Unit is Adj {
        PrepareMPS(params.initialStateVec, params.numSites, params.siteToOrbitalOrder, params.siteDecompositions,
            ApplyDenseIsometry, state, params.numBondQubits, params.spinBits, params.twoProjection, params.maxSwapBits, phaseGradient);
    }

    /// Returns `MPSSequential` on the state register, with its own phase gradient.
    function MakeMPSSequentialOp(params : MPSSequentialParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnRegister(params.numQubitsPerSite * params.numSites, params.twoProjection,
            params.rotationBitPrecision, false, MPSSequential(params, _, _), _)
    }

    /// Returns `MPSSequential` on `[state | phaseGradient]`; see `PrepareMPSOnRegister`.
    function MakeMPSSequentialOpWithPhaseGradient(params : MPSSequentialParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnRegister(params.numQubitsPerSite * params.numSites, params.twoProjection,
            params.rotationBitPrecision, true, MPSSequential(params, _, _), _)
    }

    /// Circuit entry point for `MPSSequential`, leaving the state on the allocated qubits.
    operation MakeMPSSequentialCircuit(params : MPSSequentialParams) : Unit {
        use state = Qubit[params.numQubitsPerSite * params.numSites];
        MakeMPSSequentialOp(params)(state);
    }

    /// Parameters of a composable MPS state preparation with block-sparse site isometries.
    struct MPSSparseParams {
        initialStateVec : Double[],
        numSites : Int,
        numQubitsPerSite : Int,
        siteToOrbitalOrder : Int[],
        rotationBitPrecision : Int,
        numBondQubits : Int,
        /// Zero for determinant input, otherwise the width of 2S.
        spinBits : Int,
        twoProjection : Int,
        maxSwapBits : Int,
        siteDecompositions : SparseIsometrySynthesis[],
    }

    /// `PrepareMPS` with the site isometries applied by `ApplySparseIsometry`.
    operation MPSSparse(params : MPSSparseParams, state : Qubit[], phaseGradient : Qubit[]) : Unit is Adj {
        PrepareMPS(params.initialStateVec, params.numSites, params.siteToOrbitalOrder, params.siteDecompositions,
            ApplySparseIsometry, state, params.numBondQubits, params.spinBits, params.twoProjection, params.maxSwapBits, phaseGradient);
    }

    /// Returns `MPSSparse` on the state register, with its own phase gradient.
    function MakeMPSSparseOp(params : MPSSparseParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnRegister(params.numQubitsPerSite * params.numSites, params.twoProjection,
            params.rotationBitPrecision, false, MPSSparse(params, _, _), _)
    }

    /// Returns `MPSSparse` on `[state | phaseGradient]`; see `PrepareMPSOnRegister`.
    function MakeMPSSparseOpWithPhaseGradient(params : MPSSparseParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnRegister(params.numQubitsPerSite * params.numSites, params.twoProjection,
            params.rotationBitPrecision, true, MPSSparse(params, _, _), _)
    }

    /// Circuit entry point for `MPSSparse`, leaving the state on the allocated qubits.
    operation MakeMPSSparseCircuit(params : MPSSparseParams) : Unit {
        use state = Qubit[params.numQubitsPerSite * params.numSites];
        MakeMPSSparseOp(params)(state);
    }

}
