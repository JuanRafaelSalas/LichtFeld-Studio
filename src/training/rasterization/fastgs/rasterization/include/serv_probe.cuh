/* SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// Serv evidence pass. A second, read-only walk over the tile lists that the blend
// backward just used: for every splat it sums the compositing weight and the image
// gradient it took part in, and first moments of the pixel offset from its centre.
// Include after kernels_backward.cuh.

#include "serv_types.h"

namespace fast_lfs::rasterization::kernels::backward {

    __device__ __forceinline__ float serv_warp_sum(float v) {
        for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_xor_sync(0xffffffffu, v, offset);
        return v;
    }

    // One thread per pixel of a 16x16 tile; all lanes of a warp walk the same splat.
    __global__ void __launch_bounds__(256) serv_probe_cu(
        const uint2* __restrict__ tile_instance_ranges,
        const uint* __restrict__ tile_order,
        const uint* __restrict__ instance_primitive_indices,
        const unsigned char* __restrict__ contributor_masks,
        const uint* __restrict__ contributor_positions,
        const uint* __restrict__ primitive_work_indices,
        const PackedMeanBBox* __restrict__ projected_geometry,
        const ProjectedAttrs* __restrict__ projected_attrs,
        const float3* __restrict__ primitive_depth_planes,
        const float* __restrict__ grad_image,
        const uint* __restrict__ tile_n_contributions,
        const float* __restrict__ tile_final_transmittance,
        const float* __restrict__ depth_map,
        const float* __restrict__ auxiliary,
        ::lfs::training::serv::Probe* __restrict__ probe,
        FastGSForwardStatus* __restrict__ status,
        const uint n_instances,
        const uint n_primitives,
        const uint n_visible,
        const uint width,
        const uint height,
        const uint grid_width) {
        const uint tile_idx = tile_order != nullptr ? tile_order[blockIdx.x] : blockIdx.x;
        const uint2 range = tile_instance_ranges[tile_idx];
        if (range.x >= range.y || range.y > n_instances)
            return;
        const int count = static_cast<int>(range.y - range.x);
        const uint lane = threadIdx.x & 31u;
        const uint tile_x = threadIdx.x & 15u;
        const uint tile_y = threadIdx.x >> 4;
        const uint px = (tile_idx % grid_width) * 16u + tile_x;
        const uint py = (tile_idx / grid_width) * 16u + tile_y;
        const uint n_pixels = width * height;
        const bool inside = px < width && py < height;
        const uint pixel = inside ? py * width + px : 0u;
        const float center_x = __uint2float_rn(px) + 0.5f;
        const float center_y = __uint2float_rn(py) + 0.5f;

        uint last = inside ? tile_n_contributions[pixel] : 0u;
        float T = inside ? tile_final_transmittance[tile_idx * config::block_size_blend + threadIdx.x] : 1.0f;
        float3 g = make_float3(0.0f);
        if (last > 0u)
            g = make_float3(grad_image[pixel], grad_image[n_pixels + pixel], grad_image[2u * n_pixels + pixel]);
        // Pixels without a photometric gradient give no evidence.
        if (g.x == 0.0f && g.y == 0.0f && g.z == 0.0f)
            last = 0u;
        const float g_sum = g.x + g.y + g.z;
        const float g_abs = fabsf(g.x) + fabsf(g.y) + fabsf(g.z);
        // Reference range for the spill term: the composited depth of an almost opaque pixel.
        const float reference = (last > 0u && depth_map != nullptr && T < 0.25f) ? depth_map[pixel] / (1.0f - T) : 0.0f;
        // A negative auxiliary sample carries the late photo observation, packed as RGB8.
        const float aux = (last > 0u && auxiliary != nullptr) ? fminf(0.0f, auxiliary[pixel]) : 0.0f;
        float3 photo = make_float3(0.0f);
        if (aux < 0.0f) {
            const uint packed = __float2uint_rn(-aux) - 1u;
            photo = make_float3(float(packed & 255u), float((packed >> 8u) & 255u), float(packed >> 16u)) * (1.0f / 255.0f);
        }

        uint warp_last = last;
        for (int offset = 16; offset > 0; offset /= 2)
            warp_last = ::max(warp_last, __shfl_xor_sync(0xffffffffu, warp_last, offset));
        const int traversal = contributor_traversal_count(contributor_positions, range.x, count, warp_last);
        const unsigned warp = threadIdx.x >> 5;
        const unsigned row = warp * 2u;

        for (int entry = traversal - 1; entry >= 0; --entry) {
            const uint instance = range.x + static_cast<uint>(entry);
            if (contributor_masks != nullptr) {
                // Bits address the eight 8x4 regions of the tile; this warp covers two rows of 16.
                const unsigned region = 2u * (row / 4u);
                if ((contributor_masks[instance] & (3u << region)) == 0u)
                    continue;
            }
            uint work;
            if (!resolve_contributor(instance_primitive_indices, primitive_work_indices, n_primitives, n_visible,
                                     n_instances, range, tile_idx, entry, status, work))
                continue;
            const uint position = contributor_positions != nullptr ? contributor_positions[instance] : static_cast<uint>(entry);
            const PackedMeanBBox geom = projected_geometry[work];
            const ProjectedAttrs attrs = projected_attrs[work];
            const float3 conic = base2_conic(make_float3(attrs.conic_opacity));
            const float dx = geom.mean2d.x - center_x;
            const float dy = geom.mean2d.y - center_y;
            const bool eligible = position < last;
            const float unclamped = eligible ? AlphaColumn::at(conic, attrs.conic_opacity.w, dx).alpha(conic.z, dy) : 0.0f;
            const bool accepted = eligible && alpha_accepted(unclamped);
            const float alpha = accepted ? clamped_alpha(unclamped) : 0.0f;
            const float T_before = accepted ? T * rcp_approx(1.0f - alpha) : T;
            const float w = alpha * T_before;
            T = T_before;
            if (!__any_sync(0xffffffffu, accepted))
                continue;

            float spill = 0.0f;
            if (accepted && reference > 0.0f) {
                float depth = attrs.color_depth.w;
                if (primitive_depth_planes != nullptr) {
                    const float3 plane = primitive_depth_planes[work];
                    depth = 1.0f / fmaxf(plane.x + plane.y * (-dx) + plane.z * (-dy), 0.25f * plane.x);
                }
                const float gap = reference - depth;
                const float band = 0.025f * (reference + depth);
                const float tail = fmaxf(0.0f, T_before - alpha * T_before);
                const float risk = gap * gap / (gap * gap + band * band + 1.e-20f);
                spill = w * risk * (gap > 0.0f ? tail : 0.25f * (1.0f - T_before));
            }
            const float e = w * g_sum;
            // Without a photo the moments are of the pixel offset d from the projected centre, stored as Q d
            // (Q = inverse screen covariance) so they stay bounded for splats smaller than a pixel.
            const float4 Q = attrs.conic_opacity;
            const float3 z = aux < 0.0f ? photo : make_float3(-(Q.x * dx + Q.y * dy), -(Q.y * dx + Q.z * dy), 0.0f);
            const float3 second = aux < 0.0f ? photo * photo : z;
            const float second_weight = aux < 0.0f ? w : e;

            const float mass = serv_warp_sum(w);
            const float error = serv_warp_sum(e);
            const float energy = serv_warp_sum(w * g_abs);
            const float spill_sum = serv_warp_sum(spill);
            const float cx = serv_warp_sum(w * z.x), cy = serv_warp_sum(w * z.y), cz = serv_warp_sum(w * z.z);
            const float mx = serv_warp_sum(second_weight * second.x), my = serv_warp_sum(second_weight * second.y),
                        mz = serv_warp_sum(second_weight * second.z);
            float peak = w;
            for (int offset = 16; offset > 0; offset /= 2)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset));
            if (lane == 0u && mass > 0.0f) {
                auto& p = probe[work];
                atomicAdd(&p.mass, mass);
                atomicAdd(&p.error, error);
                atomicAdd(&p.energy, energy);
                if (spill_sum > 0.0f)
                    atomicAdd(&p.spill, spill_sum);
                atomicAdd(&p.center[0], cx);
                atomicAdd(&p.center[1], cy);
                atomicAdd(&p.center[2], cz);
                atomicAdd(&p.moment[0], mx);
                atomicAdd(&p.moment[1], my);
                atomicAdd(&p.moment[2], mz);
                atomicMax(reinterpret_cast<unsigned*>(&p.peak), __float_as_uint(peak));
            }
        }
    }

} // namespace fast_lfs::rasterization::kernels::backward
