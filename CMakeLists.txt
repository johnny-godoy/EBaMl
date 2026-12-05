cmake_minimum_required(VERSION 3.26)
# The C shim and the cffi module are C. The Lean runtime is C++.
project(ebaml_kernels LANGUAGES C CXX)

# The Python extension `ebaml.core._kernels` runs the kernels of `proofs/kernels` (`.claude/rules/proofs.md`).
# It links four parts: the C that Lake writes for the kernels, `libInit.a` of the Lean toolchain, the Lean runtime and
# the libuv of the toolchain. The official `libleanrt.a` uses local-exec thread-local storage, which no shared object
# may contain, so this file compiles the runtime sources of the pinned Lean tag again, with the flags of Lean's own
# target `leanrt_initial-exec`.

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.SABIModule)

# Lean toolchain: the version of `proofs/lean-toolchain`, installed by elan.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/proofs/lean-toolchain" LEAN_TOOLCHAIN LIMIT_COUNT 1)
string(REGEX REPLACE "^.*:" "" LEAN_TAG "${LEAN_TOOLCHAIN}")
find_program(LEAN_EXECUTABLE lean HINTS "$ENV{HOME}/.elan/bin" "$ENV{USERPROFILE}/.elan/bin" REQUIRED)
find_program(LAKE_EXECUTABLE lake HINTS "$ENV{HOME}/.elan/bin" "$ENV{USERPROFILE}/.elan/bin" REQUIRED)
set(KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/proofs/kernels")
execute_process(
  COMMAND "${LEAN_EXECUTABLE}" --print-prefix
  WORKING_DIRECTORY "${KERNELS_DIR}"
  OUTPUT_VARIABLE LEAN_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)
execute_process(
  COMMAND "${LEAN_EXECUTABLE}" --githash
  WORKING_DIRECTORY "${KERNELS_DIR}"
  OUTPUT_VARIABLE LEAN_GITHASH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)
execute_process(
  COMMAND "${LEAN_EXECUTABLE}" --version
  WORKING_DIRECTORY "${KERNELS_DIR}"
  OUTPUT_VARIABLE LEAN_VERSION_TEXT
  COMMAND_ERROR_IS_FATAL ANY
)
string(REGEX REPLACE "^v" "" LEAN_TAG_NUMBER "${LEAN_TAG}")
if(NOT LEAN_VERSION_TEXT MATCHES "version ${LEAN_TAG_NUMBER}[,)]")
  message(FATAL_ERROR "proofs/lean-toolchain pins ${LEAN_TAG}, but elan runs: ${LEAN_VERSION_TEXT}")
endif()

# The sources of the runtime. Each one is pinned by its commit, and the commit is checked after the download.
set(LEAN_COMMIT eb6cafb7290e8bd5f2937522d8d804f58f02bafc)
set(MIMALLOC_TAG v3.4.5)
set(MIMALLOC_COMMIT acf2fdd329f9dc2a7ffe3f12a133fe7175e39378)
set(LIBUV_TAG v1.48.0)
set(LIBUV_COMMIT e9f29cb984231524e3931aa0ae2c5dae1a32884e)
if(NOT LEAN_GITHASH STREQUAL LEAN_COMMIT)
  message(FATAL_ERROR "The Lean toolchain is commit ${LEAN_GITHASH}, but this file pins ${LEAN_COMMIT}.")
endif()
find_package(Git REQUIRED)
# Clone one tag of a repository, or use the directory in EBAML_<NAME>_SOURCE_DIR for a build with no network. Check
# that the tag is the pinned commit. `paths` limits the checkout to those directories (a sparse checkout).
function(fetch_pinned name repository tag commit)
  string(TOUPPER "${name}" upper_name)
  set(override "$ENV{EBAML_${upper_name}_SOURCE_DIR}")
  if(override)
    set(source_dir "${override}")
  else()
    set(source_dir "${CMAKE_BINARY_DIR}/_sources/${name}")
    if(NOT EXISTS "${source_dir}/.git")
      set(sparse_options "")
      if(ARGN)
        set(sparse_options --filter=blob:none --sparse)
      endif()
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -c advice.detachedHead=false clone --quiet --depth 1 --single-branch --branch
          "${tag}" ${sparse_options} "${repository}" "${source_dir}"
        COMMAND_ERROR_IS_FATAL ANY
      )
      if(ARGN)
        execute_process(
          COMMAND "${GIT_EXECUTABLE}" sparse-checkout set ${ARGN}
          WORKING_DIRECTORY "${source_dir}"
          COMMAND_ERROR_IS_FATAL ANY
        )
      endif()
    endif()
  endif()
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
    WORKING_DIRECTORY "${source_dir}"
    OUTPUT_VARIABLE fetched_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE git_status
  )
  if(git_status EQUAL 0 AND NOT fetched_commit STREQUAL commit)
    message(FATAL_ERROR "${name} is commit ${fetched_commit}, but CMakeLists.txt pins ${commit}.")
  endif()
  set(${name}_SOURCE_DIR "${source_dir}" PARENT_SCOPE)
endfunction()
fetch_pinned(lean4 https://github.com/leanprover/lean4 ${LEAN_TAG} ${LEAN_COMMIT} src/runtime src/include src/util)
fetch_pinned(mimalloc https://github.com/microsoft/mimalloc ${MIMALLOC_TAG} ${MIMALLOC_COMMIT})
fetch_pinned(libuv https://github.com/libuv/libuv ${LIBUV_TAG} ${LIBUV_COMMIT})

# The Lean runtime, with position-independent code and initial-exec thread-local storage. The list of sources is
# `RUNTIME_OBJS` of the runtime's own CMake file, so it follows the pinned tag.
set(LEAN_SOURCE "${lean4_SOURCE_DIR}/src")
file(READ "${LEAN_SOURCE}/runtime/CMakeLists.txt" RUNTIME_CMAKE)
string(REGEX MATCH "set\\([ \t\r\n]*RUNTIME_OBJS([^)]*)\\)" _ "${RUNTIME_CMAKE}")
string(REGEX REPLACE "[ \t\r\n]+" ";" RUNTIME_FILES "${CMAKE_MATCH_1}")
list(FILTER RUNTIME_FILES EXCLUDE REGEX "^$")
list(LENGTH RUNTIME_FILES RUNTIME_FILE_COUNT)
if(RUNTIME_FILE_COUNT LESS 10)
  message(FATAL_ERROR "Found only ${RUNTIME_FILE_COUNT} runtime sources in ${LEAN_SOURCE}/runtime/CMakeLists.txt.")
endif()
list(TRANSFORM RUNTIME_FILES PREPEND "${LEAN_SOURCE}/runtime/")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/githash.h" "#define LEAN_GITHASH \"${LEAN_GITHASH}\"\n")

add_library(leanrt_pic STATIC ${RUNTIME_FILES} "${LEAN_SOURCE}/runtime/mimalloc.cpp")
set_target_properties(leanrt_pic PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20 CXX_VISIBILITY_PRESET hidden)
target_include_directories(
  leanrt_pic
  PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${LEAN_SOURCE}"
    "${LEAN_PREFIX}/include"
    "${libuv_SOURCE_DIR}/include"
)
target_compile_definitions(leanrt_pic PRIVATE LEAN_MULTI_THREAD LEAN_MMAP LEAN_EXPORTING NDEBUG LEAN_BUILD_TYPE="Release")
target_compile_options(leanrt_pic PRIVATE -O3 -ffp-contract=off -ftls-model=initial-exec -w)
set_source_files_properties(
  "${LEAN_SOURCE}/runtime/mimalloc.cpp"
  PROPERTIES
    COMPILE_DEFINITIONS "MI_SHARED_LIB;MI_SHARED_LIB_EXPORT;MI_WIN_NOREDIRECT;MI_MAX_ALIGN_SIZE=8;MI_SECURE=0"
    INCLUDE_DIRECTORIES "${mimalloc_SOURCE_DIR}/include;${mimalloc_SOURCE_DIR}/src"
)
# openssl.cpp only reports the version of OpenSSL, and no kernel asks for it. Its branch for a build with no OpenSSL
# (LEAN_EMSCRIPTEN) needs no OpenSSL headers, which the manylinux images, macOS and Windows do not have.
set_property(SOURCE "${LEAN_SOURCE}/runtime/openssl.cpp" APPEND PROPERTY COMPILE_DEFINITIONS LEAN_EMSCRIPTEN)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_property(SOURCE "${LEAN_SOURCE}/runtime/mimalloc.cpp" APPEND PROPERTY COMPILE_OPTIONS -fno-semantic-interposition)
endif()

# The kernel library. Lake writes the C of each kernel module (facet `c`), and this build compiles it with the same
# compiler as the runtime. The clang of the Lean toolchain needs glibc 2.29, which the manylinux_2_28 image lacks.
file(GLOB_RECURSE KERNEL_LEAN_FILES CONFIGURE_DEPENDS "${KERNELS_DIR}/*.lean")
list(FILTER KERNEL_LEAN_FILES EXCLUDE REGEX "/\\.lake/")
set(KERNEL_C_TARGETS "")
set(KERNEL_C_FILES "")
foreach(lean_file IN LISTS KERNEL_LEAN_FILES)
  file(RELATIVE_PATH module_path "${KERNELS_DIR}" "${lean_file}")
  string(REGEX REPLACE "\\.lean$" "" module_path "${module_path}")
  string(REPLACE "/" "." module_name "${module_path}")
  list(APPEND KERNEL_C_TARGETS "+${module_name}:c")
  list(APPEND KERNEL_C_FILES "${KERNELS_DIR}/.lake/build/ir/${module_path}.c")
endforeach()
add_custom_command(
  OUTPUT ${KERNEL_C_FILES}
  COMMAND "${LAKE_EXECUTABLE}" build ${KERNEL_C_TARGETS}
  WORKING_DIRECTORY "${KERNELS_DIR}"
  DEPENDS ${KERNEL_LEAN_FILES} "${KERNELS_DIR}/lakefile.toml" "${KERNELS_DIR}/lean-toolchain"
  COMMENT "Writing the C of the Lean kernels"
  VERBATIM
)
add_library(lean_kernels STATIC ${KERNEL_C_FILES})
set_target_properties(lean_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_include_directories(lean_kernels PRIVATE "${LEAN_PREFIX}/include")
target_compile_definitions(lean_kernels PRIVATE LEAN_EXPORTING NDEBUG)
# The C of Lean leaves some variables unused, so the warnings of this target are off.
target_compile_options(lean_kernels PRIVATE -O3 -ffp-contract=off -w)

# The cffi module: the C source that cffi writes from the cdef in native/ebaml_kernels.h.
set(CFFI_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/generated/_kernels.c")
add_custom_command(
  OUTPUT "${CFFI_SOURCE}"
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build/cffi_module.py" "${CFFI_SOURCE}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build/cffi_module.py" "${CMAKE_CURRENT_SOURCE_DIR}/native/ebaml_kernels.h"
  COMMENT "Writing the cffi module"
  VERBATIM
)

Python_add_library(_kernels MODULE USE_SABI 3.12 "${CFFI_SOURCE}" native/ebaml_kernels.c)
# The wheel has the tag cp312-abi3 (wheel.py-api), so the module has the suffix that CPython 3.12 loads. FindPython
# of Python 3.15 can name the module .abi3t, which CPython 3.12 to 3.14 do not load. Windows loads a plain .pyd.
if(NOT WIN32)
  set_target_properties(_kernels PROPERTIES SUFFIX ".abi3.so")
endif()
target_include_directories(_kernels PRIVATE native "${LEAN_PREFIX}/include")
# GCC 14 and later reject a call to an undeclared function. The flag makes every compiler reject it, so a local
# build fails where CI fails.
target_compile_options(_kernels PRIVATE -ffp-contract=off -Werror=implicit-function-declaration)
# The C++ runtime makes the linker a C++ linker, so that it links the C++ standard library.
set_target_properties(_kernels PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(
  _kernels
  PRIVATE lean_kernels "${LEAN_PREFIX}/lib/lean/libInit.a" leanrt_pic "${LEAN_PREFIX}/lib/libuv.a"
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # A static C++ library keeps the wheel free of a libstdc++ of the build machine. --exclude-libs hides the symbols of
  # the static libraries, so that two extensions with a Lean runtime do not share one by accident.
  target_link_options(
    _kernels
    PRIVATE -static-libstdc++ -static-libgcc "LINKER:--exclude-libs,ALL" "LINKER:--gc-sections"
  )
  target_link_libraries(_kernels PRIVATE pthread dl m rt)
elseif(APPLE)
  target_link_options(_kernels PRIVATE "LINKER:-dead_strip")
endif()

install(TARGETS _kernels LIBRARY DESTINATION ebaml/core)
