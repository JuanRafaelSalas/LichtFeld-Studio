// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cuda_runtime.h>

namespace lfs::training::serv {
    struct Step;
    struct State;
    struct Model;
    void propose(Model dest, State* state, int start, int count, const float4* trials,
                 int available, cudaStream_t stream);
    inline constexpr int clearance_side = 128;
    inline constexpr int cam_grid_side = 32;
    void diffuse_ridges(Step step, int n, const float4* lines, int count,
                        float gain, float reserve, cudaStream_t stream);
    void apply_clearance(Step step, int n, const float2* distances, float4 grid,
                         float weight, float angle, cudaStream_t stream,
                         const int* cam_offsets = nullptr, const float4* cam_pos = nullptr,
                         float4 cam_grid = {});
    inline constexpr int sheet_side = 64;
    struct SheetStats {
        int active;
        int eligible;
        int bypass_rows;
        float sum_shift, max_shift, sum_rel;
        float sum_w_old, sum_w_new;
    };
    size_t sheet_workspace(int n);
    void apply_sheet(Step step, int n, const float4* plane, const float4* meta, float4 grid,
                     float gain, float bend, float h_nb, float r_med,
                     const float2* clearances, float4 clear_grid,
                     void* scratch, SheetStats* stats, cudaStream_t stream,
                     bool gap_only = false);
    void bound_width(Step step, int n, float3 origin, float fraction, cudaStream_t stream,
                     const unsigned char* support, float4 lattice, float local);
    struct Tracks {
        const float *observations, *w2c, *depth, *alpha;
        float *gd, *ga, *loss;
        int n, width, height;
        float sx, sy, weight, sigma;
        bool radial;
        float* range_target = nullptr;
    };
    struct EdgeDepth {
        const float *depth, *alpha;
        const void* photo;  // training photo, uint8 or float, CHW or HWC
        bool bytes, hwc;
        float *gd, *ga, *loss;
        int width, height;
        float weight, sigma, alpha_scale = 1.f;
        int stride = 1; // pixel spacing of the second difference; the photo must be flat along the whole span
        bool dense = false; // opt-in: test photo flatness at every pixel of the span, not every stride/4
    };
    void edge_depth_gradient(EdgeDepth v, cudaStream_t stream);
    void chart_gradient(const float* image, const void* gt, bool bytes, float* grad, float* loss,
                        int width, int height, float gain, cudaStream_t stream);
    void track_gradient(Tracks t, cudaStream_t stream);
    void pack_photo(const void* photo, bool bytes, float* map, int n, cudaStream_t stream);
    void regularize_photo(Step s, int n, float gain, float mist, cudaStream_t stream);
}
