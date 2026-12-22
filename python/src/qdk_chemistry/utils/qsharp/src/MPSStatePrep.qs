// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.

/// MPS state preparation with dense or block-sparse site operations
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
    internal operation ApplyMPSFermionicOrderSigns(siteToOrbitalOrder : Int[], state : Qubit[]) : Unit {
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

    struct MPSParams {
        initialStateVec : Double[],
        numSites : Int,
        numQubitsPerSite : Int,
        siteToOrbitalOrder : Int[],
        rotationBitPrecision : Int,
        numBondQubits : Int,
    }

    // Keep the operations separate from the classical struct: an empty callable array in
    // MPSParams prevents QIR specialization of the first site's QROM on a one-site chain.
    internal operation PrepareMPS(
        params : MPSParams,
        siteOps : (Qubit[] => Unit)[],
        state : Qubit[],
        phaseGradient : Qubit[]
    ) : Unit {
        let numSites = params.numSites;
        let siteToOrbitalOrder = params.siteToOrbitalOrder;
        let numBondQubits = params.numBondQubits;
        let initialStateVec = params.initialStateVec;
        Fact(Length(siteOps) == numSites - 1, "MPS preparation needs one operation per site after the first.");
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
        // As the bond shrinks its high bits become physical qubits.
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

        for i in 1..numSites - 1 {
            let rightBits = MinI(numBondQubits, (numSites - i - 1) * qubitsPerSite);
            siteOps[i - 1](bond[...rightBits - 1] + sites[i] + phaseGradient);
        }
        ApplyMPSFermionicOrderSigns(siteToOrbitalOrder, state);
    }

    /// Prepares the MPS on the first `numStateQubits` qubits, leaving any later ones untouched.
    function MakeMPSOp(params : MPSParams, siteOps : (Qubit[] => Unit)[]) : Qubit[] => Unit {
        let numStateQubits = params.numSites * params.numQubitsPerSite;
        qs => {
            use phaseGradient = Qubit[params.rotationBitPrecision];
            within {
                PreparePhaseGradientState(phaseGradient);
            } apply {
                PrepareMPS(params, siteOps, qs[...numStateQubits - 1], phaseGradient);
            }
        }
    }

    /// Prepares the MPS on `[state | phaseGradient]` with a caller-prepared phase gradient.
    function MakeMPSOpWithPhaseGradient(params : MPSParams, siteOps : (Qubit[] => Unit)[]) : Qubit[] => Unit {
        let numStateQubits = params.numSites * params.numQubitsPerSite;
        qs => {
            Fact(
                Length(qs) == numStateQubits + params.rotationBitPrecision,
                "The register must hold the MPS state followed by the phase gradient."
            );
            PrepareMPS(params, siteOps, qs[...numStateQubits - 1], qs[numStateQubits...]);
        }
    }

    /// Circuit entry point, leaving the state on the allocated qubits.
    operation MakeMPSCircuit(params : MPSParams, siteOps : (Qubit[] => Unit)[]) : Unit {
        use state = Qubit[params.numQubitsPerSite * params.numSites];
        MakeMPSOp(params, siteOps)(state);
    }

}
