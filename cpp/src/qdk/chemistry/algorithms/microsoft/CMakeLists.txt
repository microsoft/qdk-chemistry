
target_sources(chemistry PRIVATE
    active_space/autocas_active_space.cpp
    active_space/entropy_active_space.cpp
    active_space/occupation_active_space.cpp
    active_space/valence_active_space.cpp
    effective_hamiltonian/dsrg_pt2.cpp
    effective_hamiltonian/dsrg_pt2_kernel.cpp
    effective_hamiltonian/ducc.cpp
    localization/iterative_localizer_base.cpp
    localization/gauge_fixing.cpp
    localization/mp2_natural_orbitals.cpp
    localization/natural_orbitals.cpp
    localization/pipek_mezey.cpp
    localization/active_space_qio.cpp
    localization/vvhv.cpp
    hamiltonian.cpp
    cholesky_hamiltonian.cpp
    macis_asci.cpp
    macis_base.cpp
    macis_cas.cpp
    macis_pmc.cpp
    mp2.cpp
    reference_rdms.cpp
    scf.cpp
    sequant_evaluation.cpp
    stabilized_scf.cpp
    stability.cpp
    utils.cpp
)

add_subdirectory(scf)
