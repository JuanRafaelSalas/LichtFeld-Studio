// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "serv_types.h"
#include "core/distortion_model.hpp"
#include <cuda_runtime.h>
#include <cstddef>

namespace lfs::training::serv {
    // One view's evidence: raw per-splat loss gradients from FastGS's deferred
    // backward and the projection they were computed with.
    struct View {
        const unsigned* work;
        const float4* w2c;
        const float3* camera;
        const float *mean_grad, *scale_grad, *rotation_grad, *opacity_grad, *dc_grad;
        int n, visible;
        bool sh1;
        const float* auxiliary;
        lfs::core::NativeLens lens;
        float fx, fy;
    };
    void observe(Step step, View view, cudaStream_t stream);
    struct Count { int live, births; };
    size_t workspace(int n);
    Count select(Plan p, Step step, void* temp, const bool* remove, cudaStream_t stream);
    void commit(Plan p, Step step, void* temp, Model out, State* state, cudaStream_t stream,
                float* angular_q_out = nullptr);
} // namespace lfs::training::serv
