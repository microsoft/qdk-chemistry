# Enable testing with CTest
include(CTest)

# Try to find Google Test, if not found, fetch it
find_package(GTest QUIET)

if(NOT GTest_FOUND)
    message(STATUS "Google Test not found locally, fetching from GitHub...")
    include(FetchContent)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.14.0
    )

    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    FetchContent_MakeAvailable(googletest)

    message(STATUS "Google Test fetched successfully")
else()
    message(STATUS "Using system Google Test")
endif()

include(GoogleTest)

set(QDK_SCF_TEST_DIR ${PROJECT_SOURCE_DIR}/src/qdk/chemistry/algorithms/microsoft/scf/tests)

# Create custom main for in-source resource discovery
add_library(test_main qdk_test_main.cpp)
target_link_libraries(test_main PUBLIC GTest::gtest GTest::gmock chemistry)
target_compile_definitions(test_main PUBLIC TEST_RESOURCES_DIR="${PROJECT_SOURCE_DIR}/src/qdk/chemistry/algorithms/microsoft/scf/resources")
target_include_directories(test_main PUBLIC
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/tests>
  $<BUILD_INTERFACE:${QDK_SCF_TEST_DIR}>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>
)

# Manage reference data for SCF tests
# SCF Specific test logic
option(QDK_RUN_LONG_TESTS "Enable running of long tests" OFF)
set(TEST_DATA_DIR ${QDK_SCF_TEST_DIR}/data)
set(TEST_XYZ_DIR ${QDK_SCF_TEST_DIR}/sample)
configure_file(${QDK_SCF_TEST_DIR}/test_config.h.in ${PROJECT_BINARY_DIR}/tests/test_config.h)


# Collect all test source files
file(GLOB_RECURSE TEST_SOURCES "test_*.cpp")

# The test add-on's test needs the add-on built into the library
list(REMOVE_ITEM TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/addon/test_plugins.cpp)
get_property(_qdk_plugins GLOBAL PROPERTY QDK_PLUGINS)
if("qdk_test_addon::register_plugin" IN_LIST _qdk_plugins)
    list(APPEND TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/addon/test_plugins.cpp)
endif()

list(APPEND TEST_SOURCES
    ${QDK_SCF_TEST_DIR}/int1e_test.cpp
    ${QDK_SCF_TEST_DIR}/basis_test.cpp
    ${QDK_SCF_TEST_DIR}/scf_test.cpp
    ${QDK_SCF_TEST_DIR}/util_tests.cpp
)

# Function to create test target from source file
function(add_gtest_executable test_source)
    # Get the filename without extension for the target name
    get_filename_component(test_name ${test_source} NAME_WE)

    # Create the executable
    add_executable(${test_name} ${test_source})

    # Link libraries
    target_link_libraries(${test_name} PRIVATE test_main)

    if(QDK_CHEMISTRY_ENABLE_COVERAGE)
        # Handle coverage of inline functions
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang" AND NOT MSVC)
            target_compile_options(${test_name} PRIVATE --coverage -fprofile-arcs -ftest-coverage)
            target_link_libraries(${test_name} PRIVATE --coverage)
        endif()
    endif()

    # Discover tests automatically. Build-time discovery is fragile on CI when
    # many freshly linked coverage-instrumented test executables discover in
    # parallel. Defer discovery to CTest while preserving parameterized tests.
    gtest_discover_tests(${test_name}
        DISCOVERY_MODE PRE_TEST
        DISCOVERY_TIMEOUT 60
        PROPERTIES ENVIRONMENT "QDK_CTEST_SANDBOX=1"
    )

    # Set properties for better organization
    set_target_properties(${test_name} PROPERTIES
        FOLDER "Tests"
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )
endfunction()

# Create test executables for all test source files
foreach(test_source ${TEST_SOURCES})
    add_gtest_executable(${test_source})
endforeach()

# chemistry links SeQuant privately, so tests that build SeQuant expressions
# link it directly.
target_link_libraries(test_sequant PRIVATE SeQuant::SeQuant)
target_link_libraries(test_sequant_evaluation PRIVATE SeQuant::SeQuant)
target_link_libraries(test_dsrg_pt2_kernel PRIVATE SeQuant::SeQuant)

# Print information about discovered tests for debugging
message(STATUS "Found ${CMAKE_CURRENT_LIST_LENGTH} test files:")
foreach(test_source ${TEST_SOURCES})
    get_filename_component(test_name ${test_source} NAME)
    message(STATUS "  - ${test_name}")
endforeach()

# Add a custom target to run all tests with verbose output
add_custom_target(run_tests_verbose
    COMMAND ${CMAKE_CTEST_COMMAND} --verbose --output-on-failure
    DEPENDS ${TEST_SOURCES} ${SCF_TEST_SOURCES}
    COMMENT "Running all tests with verbose output"
    VERBATIM
)

# Output test results to the console
set(CMAKE_CTEST_ARGUMENTS "--output-on-failure")
