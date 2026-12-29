target_sources(chemistry PRIVATE
    basis_archive.cpp
    cube_generator.cpp
    hash_context.cpp
    valence_space.cpp
    orbital_rotation.cpp
    golden_section.cpp
    logger.cpp
    mo_transforms.cpp
    rdm_utils.cpp
)

if(WIN32)
    target_link_libraries(chemistry PRIVATE advapi32)
endif()
