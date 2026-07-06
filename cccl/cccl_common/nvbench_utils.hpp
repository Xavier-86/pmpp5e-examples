// SPDX-FileCopyrightText: Copyright (c) 2026
//                         Wen-mei Hwu, David Kirk, Izzat El Hajj, Juan Gómez-Luna, Federico Busato
// SPDX-License-Identifier: MIT

#pragma once

#include <nvbench/nvbench.cuh> // nvbench

class fixed_criterion final : public nvbench::stopping_criterion_base {
    nvbench::int64_t num_samples{};

public:
    fixed_criterion()
        : nvbench::stopping_criterion_base{"fixed", {{"max-samples", nvbench::int64_t{10}}}} {}

protected:
    virtual void do_initialize() override { num_samples = 0; }

    virtual void do_add_measurement(nvbench::float64_t /* measurement */) override {
        num_samples++;
    }

    virtual bool do_is_finished() override {
        return num_samples >= m_params.get_int64("max-samples");
    }
};
NVBENCH_REGISTER_CRITERION(fixed_criterion);
