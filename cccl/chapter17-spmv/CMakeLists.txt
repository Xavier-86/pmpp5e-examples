# SPDX-FileCopyrightText: Copyright (c) 2026
#                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
# SPDX-License-Identifier: MIT

set(PROGRAM spmv)

########################################################################################################################

set(NVBENCH_PROGRAM ${PROGRAM}-nvbench)

add_executable(${NVBENCH_PROGRAM})

target_sources(${NVBENCH_PROGRAM}
    PRIVATE src/benchmark.cu
)

target_include_directories(${NVBENCH_PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
)

target_link_libraries(${NVBENCH_PROGRAM}
    PRIVATE CCCL::CCCL
    PRIVATE nvbench::main
)

########################################################################################################################

add_executable(${PROGRAM})

target_sources(${PROGRAM}
    PRIVATE src/spmv_coo.cu
    PRIVATE src/spmv_csr.cu
    PRIVATE src/spmv_ell.cu
    PRIVATE src/spmv_jds.cu
)

target_include_directories(${PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
)

target_link_libraries(${PROGRAM}
    PRIVATE CCCL::CCCL
    PRIVATE Catch2::Catch2WithMain
)

########################################################################################################################

add_test(NAME              ${PROGRAM}-memcheck
         COMMAND           compute-sanitizer --leak-check=full --error-exitcode -1 ./bin/${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

add_test(NAME              ${PROGRAM}-initcheck
         COMMAND           compute-sanitizer --tool initcheck --error-exitcode -1 ./bin/${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
