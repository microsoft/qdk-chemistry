# libint2-msvc-sse-macros.cmake
# MSVC x64 supports SSE2 but doesn't define __SSE__/__SSE2__, so libint2's
# vector_x86.h skips the SSE2 section that defines VectorSSEDouble. Patch
# vector_x86.h to define these macros. Applied via PATCH_COMMAND in FetchContent.
# Usage: cmake -P libint2-msvc-sse-macros.cmake
# Callers disagree on the working directory: FetchContent's PATCH_COMMAND runs in
# the libint2 source root, install-cpp-deps-windows.ps1 in the parent of the
# extracted libint-* directory.

set(_base ".")
if(NOT EXISTS "${_base}/include/libint2/util/vector_x86.h")
    file(GLOB _candidates LIST_DIRECTORIES true "libint-*")
    foreach(_candidate IN LISTS _candidates)
        if(EXISTS "${_candidate}/include/libint2/util/vector_x86.h")
            set(_base "${_candidate}")
            break()
        endif()
    endforeach()
endif()

set(_file "${_base}/include/libint2/util/vector_x86.h")
if(NOT EXISTS "${_file}")
    message(WARNING "libint2-msvc-sse-macros: ${_file} not found, skipping patch")
    return()
endif()

file(READ "${_file}" _content)
set(_original "${_content}")

# Insert MSVC SSE/SSE2 macro definitions after the #include <intrin.h> block.
# MSVC x64 always has SSE2 but doesn't define these macros.
string(REPLACE
    "#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__SSE2__) || defined(__SSE__) || defined(__AVX__)
#include <x86intrin.h>
#endif"
    "#if defined(_MSC_VER)
#include <intrin.h>
// MSVC x64 always supports SSE/SSE2 but does not define these macros.
// Define them so that the SSE/SSE2 code sections are compiled.
#if defined(_M_X64) || defined(_M_AMD64)
#  if !defined(__SSE__)
#    define __SSE__ 1
#  endif
#  if !defined(__SSE2__)
#    define __SSE2__ 1
#  endif
#endif
#elif defined(__SSE2__) || defined(__SSE__) || defined(__AVX__)
#include <x86intrin.h>
#endif"
    _content "${_content}")

if(NOT "${_content}" STREQUAL "${_original}")
    file(WRITE "${_file}" "${_content}")
    message(STATUS "  Patched: ${_file} (added MSVC SSE/SSE2 macro definitions)")
else()
    message(STATUS "  Already patched or pattern not found: ${_file}")
endif()

message(STATUS "libint2 MSVC SSE macro patching complete.")

# Patch array_adaptor.h: ext_stack_allocator is missing the template rebind
# constructor required by MSVC Debug CRT (_ITERATOR_DEBUG_LEVEL=2).
# The vector destructor rebinds allocator<T,N> to allocator<_ContainerProxy,N>,
# which requires a converting constructor that the class lacks (C2440 error).
# The constructed allocator has no stack storage; libint2's allocate() and
# deallocate() then use the heap.
set(_alloc_file "${_base}/include/libint2/util/array_adaptor.h")
if(NOT EXISTS "${_alloc_file}")
    message(WARNING "libint2-msvc-sse-macros: ${_alloc_file} not found, skipping")
    return()
endif()

file(READ "${_alloc_file}" _alloc_content)
set(_alloc_original "${_alloc_content}")

# Insert the constructor only once: the replacement keeps the text it replaces,
# so a second run on the same sources would add it again.
string(FIND "${_alloc_content}"
    "ext_stack_allocator(const ext_stack_allocator<U, N>&)" _rebind_ctor_pos)
if(_rebind_ctor_pos EQUAL -1)
    string(REPLACE
        "  template <class _Up>
  struct rebind {"
        "  // MSVC Debug CRT rebinds allocator<T> to allocator<_ContainerProxy> for iterator tracking.
  template <typename U>
  ext_stack_allocator(const ext_stack_allocator<U, N>&) noexcept
      : stack_(nullptr), free_(nullptr) {}

  template <class _Up>
  struct rebind {"
        _alloc_content "${_alloc_content}")
endif()

if(NOT "${_alloc_content}" STREQUAL "${_alloc_original}")
    file(WRITE "${_alloc_file}" "${_alloc_content}")
    message(STATUS "  Patched: ${_alloc_file} (added MSVC rebind constructor to ext_stack_allocator)")
else()
    message(STATUS "  Already patched or pattern not found: ${_alloc_file}")
endif()

message(STATUS "libint2 MSVC allocator patching complete.")

# Patch CMakeLists.txt: libint2's library compiles part of its C++ API
# (src/truncated_coulomb.cc includes boys.h), whose headers stop with an #error
# unless __cplusplus reports C++11 or later. MSVC reports 199711L unless
# /Zc:__cplusplus is set, as cpp/CMakeLists.txt does for the chemistry target.
set(_cmake_file "${_base}/CMakeLists.txt")
if(NOT EXISTS "${_cmake_file}")
    message(WARNING "libint2-msvc-sse-macros: ${_cmake_file} not found, skipping")
    return()
endif()

file(READ "${_cmake_file}" _cmake_content)
set(_cmake_original "${_cmake_content}")

string(REPLACE
    "if (MSVC)
    set_target_properties(
      int-obj"
    "if (MSVC)
    target_compile_options(int-obj PRIVATE /Zc:__cplusplus)
    set_target_properties(
      int-obj"
    _cmake_content "${_cmake_content}")

if(NOT "${_cmake_content}" STREQUAL "${_cmake_original}")
    file(WRITE "${_cmake_file}" "${_cmake_content}")
    message(STATUS "  Patched: ${_cmake_file} (added /Zc:__cplusplus to int-obj)")
else()
    message(STATUS "  Already patched or pattern not found: ${_cmake_file}")
endif()

message(STATUS "libint2 MSVC __cplusplus patching complete.")
