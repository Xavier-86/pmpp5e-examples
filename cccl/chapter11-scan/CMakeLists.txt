# SPDX-FileCopyrightText: Copyright (c) 2026
#                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
# SPDX-License-Identifier: MIT

set(PROGRAM scan)

########################################################################################################################

set(NVBENCH_PROGRAM ${PROGRAM}-nvbench)

add_executable(${NVBENCH_PROGRAM})

target_sources(${NVBENCH_PROGRAM}
    PRIVATE src/kogge-stone/scan_scan_accumulate_benchmark.cu
    PRIVATE src/kogge-stone/reduce_scan_scan_benchmark.cu
    PRIVATE src/brent-kung/scan_scan_accumulate_benchmark.cu
)

target_include_directories(${NVBENCH_PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
    PRIVATE src/
)

target_link_libraries(${NVBENCH_PROGRAM}
    PRIVATE CCCL::CCCL
    PRIVATE nvbench::main
)

########################################################################################################################

add_executable(${PROGRAM})

target_sources(${PROGRAM}
    PRIVATE src/kogge-stone/scan_scan_accumulate.cu
    PRIVATE src/kogge-stone/reduce_scan_scan.cu
    PRIVATE src/brent-kung/scan_scan_accumulate.cu
    PRIVATE src/brent-kung/reduce_scan_scan.cu
    PRIVATE src/exclusive_sum/kogge-stone_scan_scan_accumulate.cu
)

target_include_directories(${PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
    PRIVATE src/
)

target_link_libraries(${PROGRAM}
    PRIVATE CCCL::CCCL
    PRIVATE Catch2::Catch2WithMain
)

########################################################################################################################

add_test(NAME              ${PROGRAM}-memcheck
         COMMAND           compute-sanitizer --leak-check=full --error-exitcode -1 ./${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_test(NAME              ${PROGRAM}-initcheck
         COMMAND           compute-sanitizer --tool initcheck --error-exitcode -1 ./${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_test(NAME              ${PROGRAM}-racecheck
         COMMAND           compute-sanitizer --tool racecheck --error-exitcode -1 ./${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_test(NAME              ${PROGRAM}-synccheck
         COMMAND           compute-sanitizer --tool synccheck --error-exitcode -1 ./${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
