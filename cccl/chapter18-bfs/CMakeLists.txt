# SPDX-FileCopyrightText: Copyright (c) 2026
#                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
# SPDX-License-Identifier: MIT

set(PROGRAM bfs)

########################################################################################################################

set(NVBENCH_PROGRAM ${PROGRAM}-nvbench)

add_executable(${NVBENCH_PROGRAM})

target_sources(${NVBENCH_PROGRAM}
    PRIVATE direct_traversal/benchmark.cu
    PRIVATE frontier/benchmark.cu
)

target_include_directories(${NVBENCH_PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
    PRIVATE graph_common/
)

target_link_libraries(${NVBENCH_PROGRAM}
    PRIVATE CCCL::CCCL
    PRIVATE nvbench::main
)

########################################################################################################################

add_executable(${PROGRAM})

target_sources(${PROGRAM}
    PRIVATE direct_traversal/bfs_push.cu
    PRIVATE direct_traversal/bfs_pull.cu
    PRIVATE direct_traversal/bfs_direction_optimizing.cu
    PRIVATE direct_traversal/bfs_edge_centric.cu
    PRIVATE frontier/bfs_frontier.cu
)

target_include_directories(${PROGRAM}
    PRIVATE ${PROJECT_SOURCE_DIR}/cccl_common/
    PRIVATE graph_common/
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

add_test(NAME              ${PROGRAM}-racecheck
         COMMAND           compute-sanitizer --tool racecheck --error-exitcode -1 ./bin/${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

add_test(NAME              ${PROGRAM}-synccheck
         COMMAND           compute-sanitizer --tool synccheck --error-exitcode -1 ./bin/${PROGRAM} [correctness]
         WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
