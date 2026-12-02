// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for
// license information.

namespace QDKChemistry.Utils.StatePreparation {

    import Std.Arrays.Any;
    import Std.Arrays.MappedOverRange;
    import Std.Arrays.Padded;
    import Std.Arrays.Rest;
    import Std.Arrays.Subarray;
    import Std.Math.ArcTan2;
    import Std.Math.Sqrt;
    import QDKChemistry.Utils.BinaryEncoding.MatrixCompressionOp;
    import QDKChemistry.Utils.BinaryEncoding.ApplyAdjointableCompressionOp;


    /// A struct to hold parameters for state preparation.
    /// - `rowMap`: An array of integers representing the mapping of qubits to rows in the state vector.
    /// - `stateVector`: An array of doubles representing the amplitudes of the quantum state.
    /// - `expansionOps`: An array of MatrixCompressionOp representing the operations to expand the state preparation (e.g., CX, X gates).
    /// - `numQubits`: The number of qubits to allocate for the state preparation.
    struct StatePreparationParams {
        rowMap : Int[],
        stateVector : Double[],
        expansionOps : MatrixCompressionOp[],
        numQubits : Int,
    }


    /// Prepares a quantum state based on the provided parameters.
    /// # Parameters
    /// - `params`: A `StatePreparationParams` struct containing the parameters for state preparation.
    /// - `qs`: An array of qubits on which to prepare the state.
    /// # Returns
    /// - `Unit`: The operation prepares the quantum state on the allocated qubits.
    operation StatePreparation(
        params : StatePreparationParams,
        qs : Qubit[],
    ) : Unit is Adj + Ctl {
        ApplyDensePreparation(params.rowMap, params.stateVector, qs);
        ApplyExpansion(params.expansionOps, qs);
    }

    /// A helper function to create a callable for state preparation.
    /// # Parameters
    /// - `params`: A `StatePreparationParams` struct containing the parameters for state preparation.
    /// # Returns
    /// - `Qubit[] => Unit is Adj + Ctl`: A callable that takes an array of qubits and prepares the quantum state on those qubits.
    function MakeStatePreparationOp(params : StatePreparationParams) : Qubit[] => Unit is Adj + Ctl {
        StatePreparation(params, _)
    }


    /// A helper operation to create a circuit for state preparation.
    /// # Parameters
    /// - `rowMap`: An array of integers representing the mapping of qubits to rows in the state vector.
    /// - `stateVector`: An array of doubles representing the amplitudes of the quantum state.
    /// - `expansionOps`: An array of MatrixCompressionOp representing the operations to expand the state preparation.
    /// - `numQubits`: The number of qubits to allocate for the state preparation.
    /// # Returns
    /// - `Unit`: The operation prepares the quantum state on the allocated qubits.
    operation MakeStatePreparationCircuit(
        rowMap : Int[],
        stateVector : Double[],
        expansionOps : MatrixCompressionOp[],
        numQubits : Int,
    ) : Unit {
        use qs = Qubit[numQubits];
        StatePreparation(new StatePreparationParams {
            rowMap = rowMap,
            stateVector = stateVector,
            expansionOps = expansionOps,
            numQubits = numQubits
        }, qs);
    }

    /// Prepares a single reference quantum state |ψ⟩ corresponding to a given bitstring.
    /// # Parameters
    /// - `bitStrings`: An array of integers (0s and 1s) representing the desired quantum state.
    /// - `numQubits`: The number of qubits to allocate for the state preparation.
    ///   For example, [0, 1, 0, 1].
    struct SingleReferenceParams {
        bitStrings : Int[],
        numQubits : Int,
    }


    /// Prepares a single reference quantum state |ψ⟩ corresponding to a given bitstring.
    /// # Parameters
    /// - `params`: A `SingleReferenceParams` struct containing the parameters for state preparation.
    /// - `qs`: An array of qubits on which to prepare the state.
    /// # Returns
    /// - `Unit`: The operation prepares the quantum state on the allocated qubits.
    operation PrepareSingleReferenceState(
        params : SingleReferenceParams,
        qs : Qubit[],
    ) : Unit is Adj + Ctl {
        let bitLen = Length(params.bitStrings);
        if bitLen != Length(qs) {
            fail "Length of bitStrings must match the number of qubits.";
        }
        for i in 0..bitLen - 1 {
            if params.bitStrings[i] == 1 {
                X(qs[i]);
            }
        }
    }

    /// A helper operation to create a circuit for preparing a single reference quantum state.
    /// # Parameters
    /// - `bitStrings`: An array of integers (0s and 1s) representing the desired quantum state.
    /// - `numQubits`: The number of qubits to allocate for the state preparation.
    /// # Returns
    /// - `Unit`: The operation prepares the quantum state on the allocated qubits.
    operation MakeSingleReferenceStateCircuit(
        bitStrings : Int[],
        numQubits : Int
    ) : Unit {
        use qs = Qubit[numQubits];
        PrepareSingleReferenceState(new SingleReferenceParams {
            bitStrings = bitStrings,
            numQubits = numQubits
        }, qs);
    }

    /// A helper function to create a callable for preparing a single reference quantum state.
    /// # Parameters
    /// - `params`: A `SingleReferenceParams` struct containing the parameters for state preparation.
    /// # Returns
    /// - `Qubit[] => Unit is Adj + Ctl`: A callable that takes an array of qubits and prepares the single reference quantum state on those qubits.
    function MakePrepareSingleReferenceStateOp(params : SingleReferenceParams) : Qubit[] => Unit is Adj + Ctl {
        PrepareSingleReferenceState(params, _)
    }

    /// Applies Hadamard to each qubit in the array.
    operation PrepareHadamardAll(qubits : Qubit[]) : Unit is Adj + Ctl {
        for q in qubits {
            H(q);
        }
    }

    /// Returns a callable that applies Hadamard to each qubit in the array.
    /// # Returns
    /// - `Qubit[] => Unit is Adj + Ctl`: A callable that prepares the uniform superposition on the given qubits.
    function MakePrepareHadamardAllOp() : Qubit[] => Unit is Adj + Ctl {
        PrepareHadamardAll(_)
    }

    /// Prepares the dense statevector on the qubit subset given by rowMap.
    operation ApplyDensePreparation(
        rowMap : Int[],
        stateVector : Double[],
        qs : Qubit[],
    ) : Unit is Adj + Ctl {
        PrepareRealPureState(stateVector, Subarray(rowMap, qs));
    }

    /// Prepares the same state as `PreparePureStateD` (big-endian) using only a tree of multiplexed Ry rotations.
    ///
    /// Real amplitudes need no phase layers: the last level's angles span the full circle and carry the signs.
    /// This takes at most 2^n - 1 rotations, about half of `PreparePureStateD` on signed vectors.
    operation PrepareRealPureState(coefficients : Double[], qs : Qubit[]) : Unit is Adj + Ctl {
        let n = Length(qs);
        if Length(coefficients) > 2^n {
            fail "PrepareRealPureState: more coefficients than basis states.";
        }
        let angles = RealStateTreeAngles(Padded(-2^n, 0.0, coefficients));
        for level in 0..n - 1 {
            ApplyMultiplexedRy(angles[level], qs[...level - 1], qs[level]);
        }
    }

    /// Ry angles of each tree level, root first; the last level is signed, the others are in [0, π].
    function RealStateTreeAngles(amplitudes : Double[]) : Double[][] {
        mutable nodes = amplitudes;
        mutable levels = [];
        while Length(nodes) > 1 {
            let current = nodes;
            let half = Length(current) / 2;
            levels = [MappedOverRange(j -> 2.0 * ArcTan2(current[2 * j + 1], current[2 * j]), 0..half - 1)] + levels;
            nodes = MappedOverRange(j -> Sqrt(current[2 * j]^2.0 + current[2 * j + 1]^2.0), 0..half - 1);
        }
        levels
    }

    /// Applies Ry(angles[j]) to `target` when the big-endian `controls` hold j, skipping zero angles.
    operation ApplyMultiplexedRy(angles : Double[], controls : Qubit[], target : Qubit) : Unit is Adj + Ctl {
        if Length(controls) == 0 {
            if angles[0] != 0.0 {
                Ry(angles[0], target);
            }
        } elif Any(a -> a != 0.0, angles) {
            let half = Length(angles) / 2;
            ApplyMultiplexedRy(MappedOverRange(j -> 0.5 * (angles[j] + angles[j + half]), 0..half - 1), Rest(controls), target);
            let diffs = MappedOverRange(j -> 0.5 * (angles[j] - angles[j + half]), 0..half - 1);
            if Any(a -> a != 0.0, diffs) {
                within {
                    CNOT(controls[0], target);
                } apply {
                    ApplyMultiplexedRy(diffs, Rest(controls), target);
                }
            }
        }
    }

    /// Applies the GF2+X expansion operations (CX / X gates) to the full register.
    operation ApplyExpansion(
        expansionOps : MatrixCompressionOp[],
        qs : Qubit[],
    ) : Unit is Adj + Ctl {
        for gate in expansionOps {
            ApplyAdjointableCompressionOp(gate, qs);
        }
    }

    /// Composes the dense preparation with expansion operations.
    /// The dense preparation is applied to the subregister specified by embeddingMap,
    /// then expansion operations are applied to the full register.
    ///
    /// The dense preparation is taken as *parameters* rather than as a callable: a callable
    /// that captures another callable cannot be resolved statically by the adaptive-profile
    /// code generator, which makes the composition unusable as a QPE `statePrep` argument.
    operation ComposeSparseIsometry(
        denseParams : StatePreparationParams,
        embeddingMap : Int[],
        expansionOps : MatrixCompressionOp[],
        qs : Qubit[],
    ) : Unit is Adj + Ctl {
        StatePreparation(denseParams, Subarray(embeddingMap, qs));
        ApplyExpansion(expansionOps, qs);
    }

    /// Returns a callable that applies sparse isometry composition.
    function MakeComposeSparseIsometryOp(
        denseParams : StatePreparationParams,
        embeddingMap : Int[],
        expansionOps : MatrixCompressionOp[],
    ) : Qubit[] => Unit is Adj + Ctl {
        ComposeSparseIsometry(denseParams, embeddingMap, expansionOps, _)
    }

    /// Circuit entry point for sparse isometry composition.
    operation MakeComposeSparseIsometryCircuit(
        denseParams : StatePreparationParams,
        embeddingMap : Int[],
        expansionOps : MatrixCompressionOp[],
        numQubits : Int,
    ) : Unit {
        use qs = Qubit[numQubits];
        ComposeSparseIsometry(denseParams, embeddingMap, expansionOps, qs);
    }
}
