// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <catch2/catch_test_macros.hpp>                      // REQUIRE_THAT
#include <catch2/matchers/catch_matchers_floating_point.hpp> // WithinRel
#include <thrust/device_vector.h>                            // thrust::device_vector
#include <thrust/host_vector.h>                              // thrust::host_vector

#define REQUIRE_CUBLAS(func) REQUIRE((func) == CUBLAS_STATUS_SUCCESS)

template <typename T>
void check_results(const thrust::host_vector<T>& result,
                   const thrust::host_vector<T>& expected,
                   float                         eps = 0.001) {
    for (int i = 0; i < result.size(); ++i) {
        INFO("result[" << i << "] = " << result[i] << ", expected[" << i << "] = " << expected[i]);
        REQUIRE_THAT(result[i], Catch::Matchers::WithinRel(expected[i], eps));
    }
}

template <typename T>
void check_results(const thrust::device_vector<T>& result,
                   const thrust::host_vector<T>&   expected,
                   float                           eps = 0.001) {
    thrust::host_vector<T> device_result = result;
    check_results(device_result, expected, eps);
}
