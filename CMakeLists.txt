cmake_minimum_required(VERSION 3.22)

# Default GPU architecture: sm_80 (NVIDIA A100). Override with
# -DCMAKE_CUDA_ARCHITECTURES=<list>; the value native (CMake 3.24 or later)
# selects the architecture of the build machine. The default has to be set
# before project(), which otherwise initializes the variable to the compiler's
# default, and only when no value was given on the command line.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

project(mixed_precision_casgd LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(MPI REQUIRED CXX)

# Some MPI installations pass find_package but leave MPI_CXX_LIBRARIES empty,
# in which case MPI::MPI_CXX carries no link library. Locate libmpi relative
# to the compiler wrapper (or MPI_HOME) and add it to the imported target.
if(TARGET MPI::MPI_CXX AND NOT MPI_CXX_LIBRARIES)
  get_filename_component(_mpi_bindir "${MPI_CXX_COMPILER}" DIRECTORY)
  find_library(MPI_FALLBACK_LIBRARY NAMES mpi
    HINTS "${_mpi_bindir}/../lib" "${_mpi_bindir}/../lib64" ENV MPI_HOME
    REQUIRED)
  set_property(TARGET MPI::MPI_CXX APPEND PROPERTY
    INTERFACE_LINK_LIBRARIES "${MPI_FALLBACK_LIBRARY}")
  message(STATUS "MPI fallback library:  ${MPI_FALLBACK_LIBRARY}")
endif()

# NCCL. Set the environment variable NCCL_HOME if the library is not on the
# default search path.
find_path(NCCL_INCLUDE_DIR nccl.h
  HINTS $ENV{NCCL_HOME}/include
  REQUIRED)
find_library(NCCL_LIBRARY nccl
  HINTS $ENV{NCCL_HOME}/lib
  REQUIRED)

message(STATUS "CUDA version:        ${CUDAToolkit_VERSION}")
message(STATUS "NCCL include:        ${NCCL_INCLUDE_DIR}")
message(STATUS "NCCL library:        ${NCCL_LIBRARY}")
message(STATUS "MPI include:         ${MPI_CXX_INCLUDE_DIRS}")

# NVTX range markers for profilers. When the option is off, NVTX_PUSH and
# NVTX_POP expand to no-ops (src/utils/nvtx.hpp).
option(NVTX_ENABLED "Enable NVTX range markers" OFF)

# Adds an executable with the include paths and libraries common to all
# targets. Sources include headers relative to src/ and to the repository root.
function(casgd_add_executable name source)
  add_executable(${name} ${source})
  target_include_directories(${name} PRIVATE
    ${NCCL_INCLUDE_DIR}
    ${MPI_CXX_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(${name} PRIVATE
    CUDA::cudart
    CUDA::cublas
    ${NCCL_LIBRARY}
    MPI::MPI_CXX)
endfunction()

# Solvers: the mini-batch SGD baselines, CA-SGD Recipes A-I (Table 5 of the
# paper) and Recipe J (appendix).
set(CASGD_SOLVERS
  sgd          # FP32 SGD
  sgd_bf16     # BF16-storage SGD
  sgd_fp16     # FP16-storage SGD
  ca_sgd       # Recipe A
  ca_sgd_b     # Recipe B
  ca_sgd_bf16  # Recipe C
  ca_sgd_d     # Recipe D
  ca_sgd_fp16  # Recipe E
  ca_sgd_f     # Recipe F
  ca_sgd_g     # Recipe G
  ca_sgd_h     # Recipe H
  ca_sgd_i     # Recipe I
  ca_sgd_j)    # Recipe J

foreach(_solver IN LISTS CASGD_SOLVERS)
  casgd_add_executable(${_solver} src/ca_sgd/${_solver}.cu)
  if(NVTX_ENABLED)
    target_compile_definitions(${_solver} PRIVATE NVTX_ENABLED)
  endif()
endforeach()

# Tests. Each needs one GPU and runs on one MPI rank.
enable_testing()

casgd_add_executable(test_precision_configs tests/test_precision_configs.cu)
casgd_add_executable(test_correctness_glm tests/test_correctness_glm.cu)

# Run through the MPI launcher when FindMPI located one, directly otherwise.
foreach(_test test_precision_configs test_correctness_glm)
  if(MPIEXEC_EXECUTABLE)
    add_test(NAME ${_test}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
              ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${_test}> ${MPIEXEC_POSTFLAGS})
  else()
    add_test(NAME ${_test} COMMAND ${_test})
  endif()
endforeach()
