// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

/// Fermionic Givens rotation kernels.

namespace QDKChemistry.Utils.SOSSAWalk {

    import Std.Convert.IntAsDouble;
    import Std.Core.Length;
    import Std.Diagnostics.Fact;
    import Std.Intrinsic.AND;
    import Std.Math.AbsD;
    import Std.Math.PI;
    import Std.Math.Round;

    /// Encode Ry(2θ) as a full-angle word x = 2^b·θ/(2π) for the phase-gradient adder.
    internal function QuantizeGivensAngle(angle : Double, bRot : Int) : Int {
        Fact(AbsD(angle) <= 4.0 * PI(), "QuantizeGivensAngle: angle must be finite and within [-4π, 4π]");
        let scale = IntAsDouble(2 <<< bRot);
        let raw = Round(scale * angle / (4.0 * PI()));
        ((raw % (1 <<< bRot)) + (1 <<< bRot)) % (1 <<< bRot)
    }

    /// Applies the nearest-neighbour Givens rotations for angles `first..last`, reading the
    /// `wordBits`-bit angle words out of `rotTarget` (which holds exactly that window, low index
    /// first); each controlled adder uses fresh clean ancillas, as resident words cannot be erased early.
    internal operation ApplyGivensRotationWords(
        rotTarget : Qubit[],
        first : Int,
        last : Int,
        wordBits : Int,
        sysRegDown : Qubit[],
        phaseGradientReg : Qubit[],
    ) : Unit is Adj {
        for j in last..-1..first {
            let word = rotTarget[(j - first) * wordBits..(j - first + 1) * wordBits - 1];
            let (p, c) = (j, j + 1);
            use clean = Qubit[Length(phaseGradientReg) - 1];
            ApplyControlledAdderGivensStep(p, c, sysRegDown, word, phaseGradientReg, clean);
        }
    }

    /// One fermionic Givens step on modes (p, c): Ry(4π·x/2^b) on p controlled on c, made from a single
    /// adder of `word` into the phase gradient controlled on c (:cite:`Low2026` FIG. 39, Lemma 6), costing
    /// 2b - 2 Toffolis with b - 1 `clean` ancillas (Gidney) or 3b - 3 without (Muñoz-Coreas-Thapliyal), one below
    /// Lemma 7 because the gradient's |−⟩ top qubit makes its controlled flip a CZ.
    internal operation ApplyControlledAdderGivensStep(
        p : Int,
        c : Int,
        sysRegDown : Qubit[],
        word : Qubit[],
        phaseGradientReg : Qubit[],
        clean : Qubit[],
    ) : Unit is Adj {
        let n = Length(phaseGradientReg);
        Fact(Length(word) <= n, "ApplyControlledAdderGivensStep: the word must not be wider than the phase gradient");
        // A compressed word is zero-extended at its top to the gradient's width.
        use pad = Qubit[n - Length(word)];
        let ctrl = sysRegDown[c];
        let a = word + pad;
        let g = phaseGradientReg;
        within {
            GivensPhaseGradientFrame(p, c, sysRegDown, g);
        } apply {
            if Length(clean) >= n - 1 {
                // Carries c_{i+1} = maj(a_i, g_i, c_i) are ANDed into `clean`, then g_i ^= ctrl·(a_i ⊕ c_i) unwinds them.
                for i in 0..n - 2 {
                    if i > 0 {
                        CNOT(clean[i - 1], a[i]);
                        CNOT(clean[i - 1], g[i]);
                    }
                    AND(a[i], g[i], clean[i]);
                    if i > 0 {
                        CNOT(clean[i - 1], clean[i]);
                    }
                }
                // The gradient's top qubit is |−⟩, so flipping it on ctrl·(a ⊕ c) is the phase CZ(ctrl, a ⊕ c).
                CZ(ctrl, a[n - 1]);
                if n > 1 {
                    CZ(ctrl, clean[n - 2]);
                }
                for i in n - 2..-1..0 {
                    if i > 0 {
                        CNOT(clean[i - 1], clean[i]);
                    }
                    Adjoint AND(a[i], g[i], clean[i]);
                    CCNOT(ctrl, a[i], g[i]);
                    if i > 0 {
                        CNOT(clean[i - 1], a[i]);
                        CNOT(clean[i - 1], g[i]);
                    }
                }
            } else {
                for i in 1..n - 1 {
                    CNOT(a[i], g[i]);
                }
                for i in n - 2..-1..1 {
                    CNOT(a[i], a[i + 1]);
                }
                for i in 0..n - 2 {
                    CCNOT(g[i], a[i], a[i + 1]);
                }
                for i in n - 1..-1..1 {
                    if i == n - 1 {
                        CZ(ctrl, a[i]);
                    } else {
                        CCNOT(ctrl, a[i], g[i]);
                    }
                    CCNOT(g[i - 1], a[i - 1], a[i]);
                }
                for i in 1..n - 2 {
                    CNOT(a[i], a[i + 1]);
                }
                for i in 1..n - 1 {
                    CNOT(a[i], g[i]);
                }
                if n == 1 {
                    CZ(ctrl, a[0]);
                } else {
                    CCNOT(ctrl, a[0], g[0]);
                }
            }
        }
    }

    /// Basis change around a phase-gradient Givens step on modes (p, c), after which adding x into the
    /// gradient while c is set applies Ry(4π·x/2^b) on p (the RyViaPhaseGradient frame with a CZ string).
    internal operation GivensPhaseGradientFrame(p : Int, c : Int, sysRegDown : Qubit[], phaseGradientReg : Qubit[]) : Unit is Adj {
        for s in p + 1..c - 1 {
            CZ(sysRegDown[s], sysRegDown[c]);
        }
        CNOT(sysRegDown[p], sysRegDown[c]);
        Adjoint S(sysRegDown[p]);
        H(sysRegDown[p]);
        X(sysRegDown[p]);
        for g in phaseGradientReg {
            CNOT(sysRegDown[p], g);
        }
    }
}
