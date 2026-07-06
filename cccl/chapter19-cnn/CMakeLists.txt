# SPDX-FileCopyrightText: Copyright (c) 2026
#                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
# SPDX-License-Identifier: MIT

set(PROGRAM cnn)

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

target_compile_options(${NVBENCH_PROGRAM}
    PRIVATE --extended-lambda
)

########################################################################################################################

add_executable(${PROGRAM})

target_sources(${PROGRAM}
    PRIVATE src/main.cu
)

target_include_directories(${PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
)

target_link_libraries(${PROGRAM}
    PRIVATE CCCL::CCCL
    PRIVATE Catch2::Catch2WithMain
)

target_compile_options(${PROGRAM}
    PRIVATE --extended-lambda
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
