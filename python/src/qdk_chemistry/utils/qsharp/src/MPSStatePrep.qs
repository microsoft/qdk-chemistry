// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.

/// MPS state preparation one site at a time, with dense site isometries (`MPSSequential`) or
/// block-sparse ones exploiting symmetry (`MPSSparse`)
/// (Berry et al., PRX Quantum 6, 020327; Rupprecht & Wölk, arXiv:2605.28489).
namespace QDKChemistry.Utils.MPSStatePrep {

    import Std.Arrays.All;
    import Std.Arrays.Enumerated;
    import Std.Arrays.Flattened;
    import Std.Arrays.Mapped;
    import Std.Arrays.MappedOverRange;
    import Std.Arrays.Reversed;
    import Std.Arrays.Sorted;
    import Std.Arrays.Subarray;
    import Std.Diagnostics.Fact;
    import Std.Math.BitSizeI;
    import Std.Math.MinI;
    import QDKChemistry.Utils.IsometrySynthesis.ApplyDenseIsometry;
    import QDKChemistry.Utils.IsometrySynthesis.ApplySparseIsometry;
    import QDKChemistry.Utils.IsometrySynthesis.DenseIsometrySynthesis;
    import QDKChemistry.Utils.IsometrySynthesis.SparseIsometrySynthesis;
    import QDKChemistry.Utils.PhaseGradient.PreparePhaseGradientState;
    import QDKChemistry.Utils.QROMStatePrep.QROMStatePrepParams;
    import QDKChemistry.Utils.QROMStatePrep.QROMStatePrepare;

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
        let sites = Mapped(orbital -> MPSSiteQubits(state, numSites, orbital), siteToOrbitalOrder);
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
        }
        ApplyMPSFermionicOrderSigns(siteToOrbitalOrder, state);
    }

    /// Prepares the MPS on the first `numStateQubits` qubits, leaving any later ones untouched.
    internal operation PrepareMPSOnState(
        numStateQubits : Int,
        rotationBitPrecision : Int,
        prepare : (Qubit[], Qubit[]) => Unit is Adj,
        state : Qubit[]
    ) : Unit is Adj {
        use phaseGradient = Qubit[rotationBitPrecision];
        within {
            PreparePhaseGradientState(phaseGradient);
        } apply {
            prepare(state[...numStateQubits - 1], phaseGradient);
        }
    }

    /// Applies `prepare` to `[state | phaseGradient]` with a caller-prepared phase gradient.
    internal operation PrepareMPSOnRegister(
        numStateQubits : Int,
        rotationBitPrecision : Int,
        prepare : (Qubit[], Qubit[]) => Unit is Adj,
        qs : Qubit[]
    ) : Unit is Adj {
        Fact(
            Length(qs) == numStateQubits + rotationBitPrecision,
            "The register must hold the MPS state followed by the phase gradient."
        );
        prepare(qs[...numStateQubits - 1], qs[numStateQubits...]);
    }

    /// Parameters of a composable MPS sequential state preparation with dense site isometries.
    struct MPSSequentialParams {
        initialStateVec : Double[],
        numSites : Int,
        numQubitsPerSite : Int,
        siteToOrbitalOrder : Int[],
        rotationBitPrecision : Int,
        numBondQubits : Int,
        siteDecompositions : DenseIsometrySynthesis[],
    }

    /// `PrepareMPS` with the site isometries applied by `ApplyDenseIsometry`.
    operation MPSSequential(params : MPSSequentialParams, state : Qubit[], phaseGradient : Qubit[]) : Unit is Adj {
        PrepareMPS(params.initialStateVec, params.numSites, params.siteToOrbitalOrder, params.siteDecompositions, ApplyDenseIsometry, state, params.numBondQubits, phaseGradient);
    }

    /// Returns `MPSSequential` on the state register, with its own phase gradient; see `PrepareMPSOnState`.
    function MakeMPSSequentialOp(params : MPSSequentialParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnState(params.numQubitsPerSite * params.numSites, params.rotationBitPrecision, MPSSequential(params, _, _), _)
    }

    /// Returns `MPSSequential` on `[state | phaseGradient]`; see `PrepareMPSOnRegister`.
    function MakeMPSSequentialOpWithPhaseGradient(params : MPSSequentialParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnRegister(params.numQubitsPerSite * params.numSites, params.rotationBitPrecision, MPSSequential(params, _, _), _)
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
        siteDecompositions : SparseIsometrySynthesis[],
    }

    /// `PrepareMPS` with the site isometries applied by `ApplySparseIsometry`.
    operation MPSSparse(params : MPSSparseParams, state : Qubit[], phaseGradient : Qubit[]) : Unit is Adj {
        PrepareMPS(params.initialStateVec, params.numSites, params.siteToOrbitalOrder, params.siteDecompositions, ApplySparseIsometry, state, params.numBondQubits, phaseGradient);
    }

    /// Returns `MPSSparse` on the state register, with its own phase gradient; see `PrepareMPSOnState`.
    function MakeMPSSparseOp(params : MPSSparseParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnState(params.numQubitsPerSite * params.numSites, params.rotationBitPrecision, MPSSparse(params, _, _), _)
    }

    /// Returns `MPSSparse` on `[state | phaseGradient]`; see `PrepareMPSOnRegister`.
    function MakeMPSSparseOpWithPhaseGradient(params : MPSSparseParams) : Qubit[] => Unit is Adj {
        PrepareMPSOnRegister(params.numQubitsPerSite * params.numSites, params.rotationBitPrecision, MPSSparse(params, _, _), _)
    }

    /// Circuit entry point for `MPSSparse`, leaving the state on the allocated qubits.
    operation MakeMPSSparseCircuit(params : MPSSparseParams) : Unit {
        use state = Qubit[params.numQubitsPerSite * params.numSites];
        MakeMPSSparseOp(params)(state);
    }

}
