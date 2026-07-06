# SPDX-FileCopyrightText: Copyright (c) 2026
#                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.18)

if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # "native" is supported starting in CMake 3.24.
    if (CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
endif()

project(PPMP-5ed-CCCL CXX CUDA)

include(cmake/config.cmake)
enable_testing()

add_subdirectory(chapter02-cuda-intro)
add_subdirectory(chapter03-multidimensional)
add_subdirectory(chapter05-matrix-multiplication-tiling)
add_subdirectory(chapter06-performance)
add_subdirectory(chapter07-convolution)
add_subdirectory(chapter08-stencil)
add_subdirectory(chapter09-histogram)
add_subdirectory(chapter10-reduction)
add_subdirectory(chapter11-scan)
add_subdirectory(chapter12-filter)
add_subdirectory(chapter13-merge)
add_subdirectory(chapter14-sorting)
add_subdirectory(chapter15-advanced-matrix-mul)
add_subdirectory(chapter16-wavefront)
add_subdirectory(chapter17-spmv)
add_subdirectory(chapter18-bfs)
add_subdirectory(chapter19-cnn)
add_subdirectory(chapter20-llm)
add_subdirectory(chapter21-potential)
