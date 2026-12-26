// SPDX-License-Identifier: GPL-3.0-or-later
#include "serv_api.h"
#include "helper_math.h"
#include "native_projection.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <stdexcept>

namespace lfs::training::serv {
    namespace {
        constexpr int block = 128;

        void check(cudaError_t result) {
            if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
        }

        __device__ float3 read3(const float* a) { return make_float3(a[0], a[1], a[2]); }
        __device__ void write3(float* dst, float3 v) { dst[0]=v.x; dst[1]=v.y; dst[2]=v.z; }

        __device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
            unsigned int* uaddr = reinterpret_cast<unsigned int*>(addr);
            unsigned int old = *uaddr, assumed;
            while (__uint_as_float(old) < val) {
                assumed = old;
                old = atomicCAS(uaddr, assumed, __float_as_uint(val));
                if (old == assumed) break;
            }
        }

        // Bounded spectral filter P = (25/16) X (X + I/4)^(-2) for neutral SH1 increments.
        // Uses 3x3 Cholesky on A = X + I/4 (kappa <= 13, exact min pivot >= 0.25) solved twice.
        __device__ __forceinline__ bool apply_angular_filter(
            const float* s6, float W, float3 b, float3& db, int& reason,
            float& f_out, float& tr_out, float& rel_delta_out, float& gain_out) {
            if (!isfinite(W) || !(W > 1.e-20f)) { reason = 1; return false; }
            const float s00 = s6[0], s01 = s6[1], s02 = s6[2];
            const float s11 = s6[3], s12 = s6[4], s22 = s6[5];
            if (!isfinite(s00) || !isfinite(s01) || !isfinite(s02) ||
                !isfinite(s11) || !isfinite(s12) || !isfinite(s22) ||
                !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z)) {
                reason = 4; return false;
            }
            const float inv_w = 1.f / W;
            const float c00 = s00 * inv_w, c01 = s01 * inv_w, c02 = s02 * inv_w;
            const float c11 = s11 * inv_w, c12 = s12 * inv_w, c22 = s22 * inv_w;
            const float tr = c00 + c11 + c22;
            const float m = tr * (1.f / 3.f);
            if (!isfinite(m) || !(m > 1.e-8f)) { reason = 2; return false; }
            const float inv_m = 1.f / m;
            const float x00 = c00 * inv_m, x01 = c01 * inv_m, x02 = c02 * inv_m;
            const float x11 = c11 * inv_m, x12 = c12 * inv_m, x22 = c22 * inv_m;
            const float a00 = x00 + 0.25f, a11 = x11 + 0.25f, a22 = x22 + 0.25f;
            if (!isfinite(a00) || !(a00 > 0.20f)) { reason = 3; return false; }
            const float l00 = sqrtf(a00);
            const float inv00 = 1.f / l00;
            const float l10 = x01 * inv00;
            const float l20 = x02 * inv00;
            const float p1 = a11 - l10 * l10;
            if (!isfinite(p1) || !(p1 > 0.20f)) { reason = 3; return false; }
            const float l11 = sqrtf(p1);
            const float inv11 = 1.f / l11;
            const float l21 = (x12 - l20 * l10) * inv11;
            const float p2 = a22 - l20 * l20 - l21 * l21;
            if (!isfinite(p2) || !(p2 > 0.20f)) { reason = 3; return false; }
            const float l22 = sqrtf(p2);
            const float inv22 = 1.f / l22;

            // Solve A z = b, then A y = z (so y = (X + I/4)^(-2) b).
            float t0 = b.x * inv00;
            float t1 = (b.y - l10 * t0) * inv11;
            float t2 = (b.z - l20 * t0 - l21 * t1) * inv22;
            const float z2 = t2 * inv22;
            const float z1 = (t1 - l21 * z2) * inv11;
            const float z0 = (t0 - l10 * z1 - l20 * z2) * inv00;

            t0 = z0 * inv00;
            t1 = (z1 - l10 * t0) * inv11;
            t2 = (z2 - l20 * t0 - l21 * t1) * inv22;
            const float y2 = t2 * inv22;
            const float y1 = (t1 - l21 * y2) * inv11;
            const float y0 = (t0 - l10 * y1 - l20 * y2) * inv00;

            constexpr float kScale = 25.f / 16.f;
            const float3 pb = make_float3(
                kScale * (x00 * y0 + x01 * y1 + x02 * y2),
                kScale * (x01 * y0 + x11 * y1 + x12 * y2),
                kScale * (x02 * y0 + x12 * y1 + x22 * y2));
            if (!isfinite(pb.x) || !isfinite(pb.y) || !isfinite(pb.z)) { reason = 4; return false; }

            const float b2 = dot(b, b);
            const float pb2 = dot(pb, pb);
            constexpr float kMaxGainSq = (25.f / 16.f + 1.e-3f) * (25.f / 16.f + 1.e-3f);
            if (!(pb2 <= kMaxGainSq * b2 + 1.e-18f)) { reason = 4; return false; }

            const float f = tr / (tr + 0.01f);
            db = f * (pb - b);
            if (!isfinite(db.x) || !isfinite(db.y) || !isfinite(db.z)) { reason = 4; return false; }

            f_out = f;
            tr_out = tr;
            rel_delta_out = (b2 > 1.e-24f) ? sqrtf(dot(db, db) / b2) : 0.f;
            gain_out = (b2 > 1.e-24f) ? sqrtf(pb2 / b2) : 0.f;
            reason = 0;
            return true;
        }

        __device__ __forceinline__ void jacobi_rot(
            float& app, float& aqq, float& apq, float& arp, float& arq,
            float& v0p, float& v1p, float& v2p,
            float& v0q, float& v1q, float& v2q) {
            if (fabsf(apq) <= 1.e-7f) return;
            const float tau = (aqq - app) / (2.f * apq);
            float t;
            if (fabsf(tau) > 1.e7f) {
                t = 0.5f / tau;
            } else {
                const float root = sqrtf(1.f + tau * tau);
                t = (tau >= 0.f) ? (1.f / (tau + root)) : (-1.f / (-tau + root));
            }
            const float c = rsqrtf(1.f + t * t);
            const float s = t * c;
            app -= t * apq;
            aqq += t * apq;
            apq = 0.f;
            const float nrp = c * arp - s * arq;
            const float nrq = s * arp + c * arq;
            arp = nrp;
            arq = nrq;
            const float u0p = c * v0p - s * v0q, u0q = s * v0p + c * v0q;
            const float u1p = c * v1p - s * v1q, u1q = s * v1p + c * v1q;
            const float u2p = c * v2p - s * v2q, u2q = s * v2p + c * v2q;
            v0p = u0p; v0q = u0q;
            v1p = u1p; v1q = u1q;
            v2p = u2p; v2q = u2q;
        }

        // Mode 2 (03B): preserve strong directions (x >= 1 -> h(x) = 1) while keeping
        // Stage 03's weak-axis response phi(x) = (25/16) x / (x + 1/4)^2 for 0 <= x < 1.
        // Uses bounded 6-sweep cyclic 3x3 symmetric Jacobi (no gap division, repeated-root safe).
        __device__ __forceinline__ bool apply_angular_filter_strong(
            const float* s6, float W, float3 b, float3& db, int& reason,
            float& f_out, float& tr_out, float& rel_delta_out, float& gain_out,
            bool& has_b_out, float& e_strong_out, float& e_boost_out, float& e_suppress_out) {
            has_b_out = false;
            e_strong_out = e_boost_out = e_suppress_out = 0.f;
            if (!isfinite(W) || !(W > 1.e-20f)) { reason = 1; return false; }
            const float s00 = s6[0], s01 = s6[1], s02 = s6[2];
            const float s11 = s6[3], s12 = s6[4], s22 = s6[5];
            if (!isfinite(s00) || !isfinite(s01) || !isfinite(s02) ||
                !isfinite(s11) || !isfinite(s12) || !isfinite(s22) ||
                !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z)) {
                reason = 4; return false;
            }
            const float inv_w = 1.f / W;
            const float c00 = s00 * inv_w, c01 = s01 * inv_w, c02 = s02 * inv_w;
            const float c11 = s11 * inv_w, c12 = s12 * inv_w, c22 = s22 * inv_w;
            const float tr = c00 + c11 + c22;
            const float m = tr * (1.f / 3.f);
            if (!isfinite(m) || !(m > 1.e-8f)) { reason = 2; return false; }
            const float inv_m = 1.f / m;
            float a00 = c00 * inv_m, a01 = c01 * inv_m, a02 = c02 * inv_m;
            float a11 = c11 * inv_m, a12 = c12 * inv_m, a22 = c22 * inv_m;
            float v00 = 1.f, v01 = 0.f, v02 = 0.f;
            float v10 = 0.f, v11 = 1.f, v12 = 0.f;
            float v20 = 0.f, v21 = 0.f, v22 = 1.f;

            #pragma unroll
            for (int sweep = 0; sweep < 6; ++sweep) {
                if (fmaxf(fabsf(a01), fmaxf(fabsf(a02), fabsf(a12))) <= 1.e-6f) break;
                jacobi_rot(a00, a11, a01, a02, a12, v00, v10, v20, v01, v11, v21);
                jacobi_rot(a00, a22, a02, a01, a12, v00, v10, v20, v02, v12, v22);
                jacobi_rot(a11, a22, a12, a01, a02, v01, v11, v21, v02, v12, v22);
            }
            const float off_res = fmaxf(fabsf(a01), fmaxf(fabsf(a02), fabsf(a12)));
            if (!isfinite(off_res) || off_res > 1.e-4f ||
                !isfinite(a00) || !isfinite(a11) || !isfinite(a22) ||
                a00 < -1.e-4f || a11 < -1.e-4f || a22 < -1.e-4f) {
                reason = 3; return false;
            }
            const float xs[3] = {fmaxf(0.f, a00), fmaxf(0.f, a11), fmaxf(0.f, a22)};
            const float us[3] = {
                v00 * b.x + v10 * b.y + v20 * b.z,
                v01 * b.x + v11 * b.y + v21 * b.z,
                v02 * b.x + v12 * b.y + v22 * b.z
            };
            float dv[3];
            float es = 0.f, eb = 0.f, ep = 0.f;
            constexpr float kScale = 25.f / 16.f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float xk = xs[k];
                const float uk2 = us[k] * us[k];
                if (xk >= 1.f) {
                    dv[k] = 0.f;
                    es += uk2;
                } else {
                    const float d = xk + 0.25f;
                    const float hk = (kScale * xk) / (d * d);
                    dv[k] = (hk - 1.f) * us[k];
                    if (xk >= 0.0625f) eb += uk2;
                    else ep += uk2;
                }
            }
            const float3 w = make_float3(
                v00 * dv[0] + v01 * dv[1] + v02 * dv[2],
                v10 * dv[0] + v11 * dv[1] + v12 * dv[2],
                v20 * dv[0] + v21 * dv[1] + v22 * dv[2]);
            const float3 hb = b + w;
            if (!isfinite(hb.x) || !isfinite(hb.y) || !isfinite(hb.z)) { reason = 4; return false; }

            const float b2 = dot(b, b);
            const float hb2 = dot(hb, hb);
            constexpr float kMaxGainSq = (25.f / 16.f + 1.e-3f) * (25.f / 16.f + 1.e-3f);
            if (!(hb2 <= kMaxGainSq * b2 + 1.e-18f)) { reason = 4; return false; }

            const float f = tr / (tr + 0.01f);
            db = f * w;
            if (!isfinite(db.x) || !isfinite(db.y) || !isfinite(db.z)) { reason = 4; return false; }

            f_out = f;
            tr_out = tr;
            if (b2 > 1.e-24f) {
                const float inv_b2 = 1.f / b2;
                has_b_out = true;
                rel_delta_out = sqrtf(dot(db, db) * inv_b2);
                gain_out = sqrtf(hb2 * inv_b2);
                const float etot = es + eb + ep;
                if (etot > 1.e-24f) {
                    const float inv_et = 1.f / etot;
                    e_strong_out = es * inv_et;
                    e_boost_out = eb * inv_et;
                    e_suppress_out = ep * inv_et;
                }
            } else {
                rel_delta_out = 0.f;
                gain_out = 0.f;
            }
            reason = 0;
            return true;
        }

        // FP32 SH1. Three swizzled float4 slots per row, last three lanes padded.
        __device__ int slot(int i, int k) {
            return ((i / 32 * 3 + k / 4) * 32 + i % 32) * 4 + k % 4;
        }
        __device__ void frame(float4 q, float3* a) {
            const float w=q.x, x=q.y, y=q.z, z=q.w;
            a[0] = make_float3(1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y));
            a[1] = make_float3(2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x));
            a[2] = make_float3(2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y));
        }
        __device__ float vote(float* x, float g, float rho, float rho2, float eps) {
            x[0] = rho*x[0]+g;
            if (rho2 > rho) {
                const float ag = fabsf(g);
                const float inv = 1.f / fmaxf(1.f - rho, 1.e-6f);
                const float c = (1.f - rho2) * inv;
                x[1] = (x[1] == 0.f) ? (ag * inv) : (rho2 * x[1] + c * ag);
                return x[0] / (fmaxf(x[1], fabsf(x[0])) + eps);
            }
            x[1] = rho*x[1]+fabsf(g);
            return x[0]/(x[1]+eps);
        }
        __device__ float3 vote3(float* x, float3 g, float rho, float rho2, float eps) {
            const float3 b = rho*read3(x)+g;
            write3(x,b);
            if (rho2 > rho) {
                const float ag = length(g);
                const float inv = 1.f / fmaxf(1.f - rho, 1.e-6f);
                const float c = (1.f - rho2) * inv;
                x[3] = (x[3] == 0.f) ? (ag * inv) : (rho2 * x[3] + c * ag);
                return b / (fmaxf(x[3], length(b)) + eps);
            }
            x[3] = rho*x[3]+length(g);
            return b/(x[3]+eps);
        }

        // Orthogonal projection cannot exceed the area of the two largest
        // principal axes. Compare its equal-area disc to the angular scale.
        __device__ float diffuse_weight(float3 widths, float distance, float filament) {
            const float a = fmaxf(widths.x, widths.y);
            const float b = fmaxf(fminf(widths.x, widths.y), widths.z);
            const float rel = sqrtf(a*b)/fmaxf(filament*distance, 1.e-20f);
            const float t = __saturatef(rel - 1.f);
            return t*t*(3.f - 2.f*t);
        }

        // True 2D breadth of a splat using the second-largest axis s_mid.
        // Elongated 1D filaments (glass rim, wires, grout, grass blades) stay 0 even when long,
        // while broad 2D/3D cloud puffs (both s_max and s_mid wide) ramp smoothly to 1.
        __device__ float cloud_breadth_weight(float3 widths, float distance, float thresh) {
            const float s_lo = fminf(widths.x, fminf(widths.y, widths.z));
            const float s_hi = fmaxf(widths.x, fmaxf(widths.y, widths.z));
            const float s_mid = widths.x + widths.y + widths.z - s_lo - s_hi;
            const float rel = s_mid / fmaxf(thresh * distance, 1.e-20f);
            const float t = __saturatef(rel - 1.f);
            return t * t * (3.f - 2.f * t);
        }

        // Keep the observed angular intercept while bounding extrapolation.
        __device__ void bound_color(Model m, int i, float3 center, float margin) {
            constexpr float dc_scale=.282094792f, slope_scale=.488602512f;
            const float lo=-margin, hi=1.f+margin;
            #pragma unroll
            for (int k=0;k<3;++k) {
                float& dc=m.dc[3*i+k];
                float& x=m.sh[slot(i,k)];
                float& y=m.sh[slot(i,3+k)];
                float& z=m.sh[slot(i,6+k)];
                const float3 slope=slope_scale*make_float3(x,y,z);
                const float h=length(slope), b=dot(center,slope);
                const float mu=.5f+dc_scale*dc;
                if (mu-h>=lo && mu+h<=hi) continue;
                const float c=clamp(mu+b,lo,hi);
                float factor=1.f;
                if (h+b>0.f) factor=fminf(factor,(c-lo)/(h+b));
                if (h-b>0.f) factor=fminf(factor,(hi-c)/(h-b));
                x*=factor; y*=factor; z*=factor;
                dc=clamp((c-.5f-factor*b)/dc_scale,-1.79f,2.4f);
            }
        }

        template <int ANGULAR_MODE>
        __global__ void observe_kernel(Step s, View v) {
            const int i = blockIdx.x*blockDim.x + threadIdx.x;
            if (i >= v.n) return;
            const unsigned j = v.work[i];
            if (j >= unsigned(v.visible)) return;
            Probe obs = s.probe[j];
            if (!(obs.mass > 0.f)) return;
            s.probe[j] = {};
            State& h = s.state[i];
            const Model m = s.model;
            const float rho = s.rho;
            // Compare a centered odd perturbation across observations.
            const float avg = obs.error / obs.mass;
            float spill = s.spill * (obs.spill / obs.mass);
            float* const l = m.width + 3*i;
            float* const xyz = m.mean + 3*i;
            float4& rot = reinterpret_cast<float4*>(m.rotation)[i];
            const float4 q = normalize(rot);
            float3 a[3];
            frame(q,a);
            const float3 mean = read3(xyz);
            const float3 delta = mean - v.camera[0];
            const float dist = fmaxf(length(delta), s.scene*1.e-7f);
            const float3 dir = delta / dist;
            const float4 u=v.w2c[0], y=v.w2c[1], z=v.w2c[2];
            const float3 row0=make_float3(u), row1=make_float3(y), row2=make_float3(z);
            const float3 mc = make_float3(dot(row0,mean)+u.w,dot(row1,mean)+y.w,dot(row2,mean)+z.w);
            float scale[3], grad[3], ray[3];
            float norm = 0.f;
            #pragma unroll
            for (int k=0;k<3;++k) {
                scale[k] = expf(l[k]);
                ray[k] = dot(a[k], dir)/scale[k];
                norm += ray[k]*ray[k];
                grad[k] = v.scale_grad[3*i+k];
            }
            if (!(v.auxiliary && v.auxiliary[0] < 0.f)) {
                // The probe holds moments of Q d, the pixel offset in inverse-covariance
                // coordinates. Map them to the splat's material frame with A^T, A = J R diag(s).
                namespace native = fast_lfs::rasterization::native;
                float j0[3] = {0.f,0.f,0.f}, j1[3] = {0.f,0.f,0.f};
                if (v.lens.kind == lfs::core::ProjectionKind::Pinhole) {
                    const float iz = 1.f/fmaxf(mc.z, 1.e-6f);
                    j0[0] = v.fx*iz; j0[2] = -v.fx*mc.x*iz*iz;
                    j1[1] = v.fy*iz; j1[2] = -v.fy*mc.y*iz*iz;
                } else {
                    const auto p = native::project<float>(v.lens, v.fx, v.fy, 0.f, 0.f, mc.x, mc.y, mc.z);
                    if (p.valid) {
                        for (int k=0;k<3;++k) { j0[k] = p.j[k]; j1[k] = p.j[3+k]; }
                    }
                }
                const float3 wx = j0[0]*row0 + j0[1]*row1 + j0[2]*row2;
                const float3 wy = j1[0]*row0 + j1[1]*row1 + j1[2]*row2;
                const float2 sum_c = make_float2(obs.center[0], obs.center[1]);
                const float2 sum_m = make_float2(obs.moment[0], obs.moment[1]);
                #pragma unroll
                for (int k=0;k<3;++k) {
                    const float ax = scale[k]*dot(a[k],wx), ay = scale[k]*dot(a[k],wy);
                    obs.center[k] = ax*sum_c.x + ay*sum_c.y;
                    obs.moment[k] = ax*sum_m.x + ay*sum_m.y;
                }
            }
            if (v.auxiliary && v.auxiliary[0] < 0.f) {
                // Freeze rebuild clears the split moments. Reuse them for
                // color moments, angular support and depth dispersion.
                const float inv = 1.f/(1.f+obs.mass);
                const float vote = obs.mass*inv;
                write3(h.sum, read3(h.sum)+inv*read3(obs.center));
                write3(h.squares, read3(h.squares)+inv*read3(obs.moment));
                write3(h.absolute, read3(h.absolute)+vote*make_float3(-dir.y,dir.z,-dir.x));
                h.peak = (h.views > 0.f ? h.peak : 0.f)+inv*obs.spill;
                h.mass += vote;
            } else {
                #pragma unroll
                for (int k=0;k<3;++k) {
                    const float r = obs.center[k]*avg - obs.moment[k];
                    h.sum[k] += r;
                    h.absolute[k] += fabsf(r);
                    h.squares[k] += r*r;
                }
                h.peak = fmaxf(h.peak, obs.peak);
                h.mass += obs.mass;
                h.energy += obs.energy;
            }
            h.views += 1.f;
            // World-space rotation gradient from the raw quaternion gradient (w,x,y,z).
            const float4 gq = reinterpret_cast<const float4*>(v.rotation_grad)[i];
            const float3 qv = make_float3(q.y,q.z,q.w), gv = make_float3(gq.y,gq.z,gq.w);
            float3 torque = (.5f*length(rot)) * (q.x*gv - gq.x*qv + cross(qv,gv));
            if (s.filament > 0.f)
                spill *= (s.cloud_push > 0.f || s.cloud_spill > 0.f)
                    ? cloud_breadth_weight(read3(scale), dist, 0.5f * s.filament)
                    : diffuse_weight(read3(scale), dist, s.filament);
            const float3 color = (1.f/.282094792f) * read3(v.dc_grad + 3*i);
            // Depth, normal and view-direction terms are already part of the raw mean gradient.
            const float3 extra = read3(v.mean_grad + 3*i);
            const float eps = s.floor*1.e-6f*obs.mass + 1.e-18f;
            const float3 color_vote = vote3(h.color,color,rho,s.rho2,eps);
            float3 delta_dc = -s.color*color_vote;
            if (v.sh1) {
                // The three directional basis vectors share one work denominator.
                const float d[3] = {-dir.y,dir.z,-dir.x};
                const float g_norm = length(color);
                const float w_prev = h.sh[9];
                const float3 d_prev = read3(h.direction);
                h.sh[9] = rho*w_prev+g_norm;
                const float3 ray_basis = read3(d);
                const float3 D = rho*d_prev + g_norm*ray_basis;
                write3(h.direction,D);
                if constexpr (ANGULAR_MODE > 0) {
                    if (s.angular_q) {
                        // Exact Chan/Welford centered scatter S = Q - W mu mu^T (PSD in FP32, no cancellation).
                        float* const sq = s.angular_q + 6*i;
                        const float3 mu_prev = (w_prev > 1.e-20f) ? (d_prev / w_prev) : ray_basis;
                        const float frac = (h.sh[9] > 1.e-20f) ? (rho * w_prev) / h.sh[9] : 0.f;
                        const float coef = frac * g_norm;
                        const float3 dd = ray_basis - mu_prev;
                        const float s00 = rho*sq[0] + coef*dd.x*dd.x;
                        const float s01 = rho*sq[1] + coef*dd.x*dd.y;
                        const float s02 = rho*sq[2] + coef*dd.x*dd.z;
                        const float s11 = rho*sq[3] + coef*dd.y*dd.y;
                        const float s12 = rho*sq[4] + coef*dd.y*dd.z;
                        const float s22 = rho*sq[5] + coef*dd.z*dd.z;
                        if (isfinite(s00) && isfinite(s01) && isfinite(s02) &&
                            isfinite(s11) && isfinite(s12) && isfinite(s22)) {
                            sq[0]=s00; sq[1]=s01; sq[2]=s02;
                            sq[3]=s11; sq[4]=s12; sq[5]=s22;
                        } else {
                            #pragma unroll
                            for (int qk=0; qk<6; ++qk) sq[qk] = 0.f;
                        }
                    }
                }
                const float3 center = D/fmaxf(h.sh[9],1.e-20f);
                const float spread = sqrtf(fmaxf(0.f,1.f-dot(center,center))+.01f);
                const float rate = s.sh/((h.sh[9]+eps)*(1.f+s.centered*(spread-1.f)));
                const float bar[3] = {center.x,center.y,center.z};
                float boost = 1.f;
                if (s.gleam > 0.f && h.sh[9] > 1.e-20f) {
                    // Use the existing work votes as a joint directional moment.
                    // Compute the centered brightness covariance before mutation.
                    const float inv = 1.f/h.sh[9];
                    const float3 b = inv*read3(h.color);
                    float energy = 0.f;
                    #pragma unroll
                    for (int k=0;k<3;++k) {
                        const float3 joint = rho*read3(h.sh+3*k) + d[k]*color;
                        const float3 cross_cov = inv*joint - bar[k]*b;
                        const float j = cross_cov.x + cross_cov.y + cross_cov.z;
                        energy += j*j;
                    }
                    const float variance = fmaxf(0.f, 1.f-dot(b,b));
                    const float explained = __saturatef(energy/(3.f*spread*spread*(variance+.05f)));
                    boost += s.gleam*explained;
                }
                float3 steps[3];
                #pragma unroll
                for (int k=0;k<3;++k) {
                    float* const b = h.sh+3*k;
                    const float3 work = rho*read3(b) + d[k]*color;
                    write3(b,work);
                    // Schur complement of the constant field. Conditional slopes
                    // pay no work for an intercept, even with an off-center camera set.
                    const float3 slope = work-(s.centered*bar[k])*read3(h.color);
                    float3 step = -rate*slope;
                    if (s.gleam > 0.f)
                        step += make_float3((boost-1.f)*(step.x+step.y+step.z)/3.f);
                    steps[k] = step;
                }
                if constexpr (ANGULAR_MODE > 0) {
                    if (s.angular_q && s.centered > 0.f) {
                        const float3 b_vec = make_float3(
                            (steps[0].x+steps[0].y+steps[0].z)*(1.f/3.f),
                            (steps[1].x+steps[1].y+steps[1].z)*(1.f/3.f),
                            (steps[2].x+steps[2].y+steps[2].z)*(1.f/3.f));
                        float3 db = make_float3(0.f);
                        int reason = 0;
                        float f_val = 0.f, tr_val = 0.f, rel_d = 0.f, gain_val = 0.f;
                        bool has_b = false;
                        float e_str = 0.f, e_boo = 0.f, e_sup = 0.f;
                        bool ok = false;
                        if constexpr (ANGULAR_MODE == 1) {
                            ok = apply_angular_filter(s.angular_q + 6*i, h.sh[9], b_vec, db, reason,
                                                      f_val, tr_val, rel_d, gain_val);
                        } else {
                            ok = apply_angular_filter_strong(s.angular_q + 6*i, h.sh[9], b_vec, db, reason,
                                                             f_val, tr_val, rel_d, gain_val,
                                                             has_b, e_str, e_boo, e_sup);
                        }
                        if (ok) {
                            steps[0] += make_float3(db.x);
                            steps[1] += make_float3(db.y);
                            steps[2] += make_float3(db.z);
                        }
                        if (s.angular_stats) {
                            const unsigned mask = __activemask();
                            const int leader = __ffs(mask) - 1;
                            const int lane = threadIdx.x & 31;
                            const unsigned obs_c = __popc(mask);
                            const unsigned act_c = __popc(__ballot_sync(mask, reason == 0));
                            const unsigned sw_c = __popc(__ballot_sync(mask, reason == 1));
                            const unsigned sm_c = __popc(__ballot_sync(mask, reason == 2));
                            const unsigned pv_c = __popc(__ballot_sync(mask, reason == 3));
                            const unsigned nf_c = __popc(__ballot_sync(mask, reason == 4));
                            if (lane == leader) {
                                atomicAdd(&s.angular_stats->observed, static_cast<unsigned long long>(obs_c));
                                if (act_c) atomicAdd(&s.angular_stats->active, static_cast<unsigned long long>(act_c));
                                if (sw_c) atomicAdd(&s.angular_stats->fb_small_w, static_cast<unsigned long long>(sw_c));
                                if (sm_c) atomicAdd(&s.angular_stats->fb_small_m, static_cast<unsigned long long>(sm_c));
                                if (pv_c) atomicAdd(&s.angular_stats->fb_pivot, static_cast<unsigned long long>(pv_c));
                                if (nf_c) atomicAdd(&s.angular_stats->fb_nonfinite, static_cast<unsigned long long>(nf_c));
                            }
                            if (s.angular_sample && reason == 0) {
                                atomicAdd(&s.angular_stats->sample_active, 1u);
                                atomicAdd(&s.angular_stats->sum_f, f_val);
                                atomicAdd(&s.angular_stats->sum_tr, tr_val);
                                atomicAdd(&s.angular_stats->sum_rel_delta, rel_d);
                                atomicMaxFloat(&s.angular_stats->max_gain, gain_val);
                                if (rel_d > 0.05f) atomicAdd(&s.angular_stats->sample_gt05, 1u);
                                if (rel_d > 0.10f) atomicAdd(&s.angular_stats->sample_gt10, 1u);
                                if constexpr (ANGULAR_MODE == 2) {
                                    if (has_b) {
                                        atomicAdd(&s.angular_stats->sample_nonzero_b, 1u);
                                        atomicAdd(&s.angular_stats->sum_e_strong, e_str);
                                        atomicAdd(&s.angular_stats->sum_e_boost, e_boo);
                                        atomicAdd(&s.angular_stats->sum_e_suppress, e_sup);
                                    }
                                }
                            }
                        }
                    }
                }
                const float price=s.spectrum*s.sh*(1.f+spill);
                #pragma unroll
                for (int k=0;k<3;++k) {
                    float increment[3];
                    write3(increment,steps[k]);
                    float old[3];
                    float prior[3];
                    #pragma unroll
                    for (int c=0;c<3;++c)
                        prior[c]=m.sh[slot(i,3*k+c)]+increment[c];
                    const float grey=(prior[0]+prior[1]+prior[2])/3.f;
                    #pragma unroll
                    for (int c=0;c<3;++c) {
                        float& x = m.sh[slot(i,3*k+c)];
                        old[c] = x;
                        // Quadratic proximal map in the neutral and opponent
                        // subspaces. The DC correction below retains the pivot.
                        const float next=price>0.f ? grey/(1.f+price/boost) +
                            (prior[c]-grey)/(1.f+6.f*price) : prior[c];
                        x = clamp(next,-1.f,1.f);
                        increment[c] = x-old[c];
                    }
                    delta_dc -= (1.732050808f*s.centered*bar[k])*read3(increment);
                }
            }
            float* const dc = m.dc + 3*i;
            write3(dc,clamp(read3(dc)+delta_dc,-1.79f,2.4f));

            if (v.sh1 && s.margin>0.f)
                bound_color(m,i,read3(h.direction)/fmaxf(h.sh[9],1.e-20f),s.margin);

            // Position trust region in material coordinates, bounded in world space.
            const float3 gm = make_float3(scale[0]*dot(a[0],extra),
                                          scale[1]*dot(a[1],extra),
                                          scale[2]*dot(a[2],extra));
            const float3 move = vote3(h.mean,gm,rho,s.rho2,eps);
            const float3 dx = move.x*scale[0]*a[0] + move.y*scale[1]*a[1] + move.z*scale[2]*a[2];
            float3 pos_next = mean - (s.motion*fminf(1.f, .02f*dist/fmaxf(1.e-18f,length(dx))))*dx;
            if (s.cloud_push > 0.f && obs.push > 0.f) {
                // Epipolar-invariant world-space ray slide: pushes broad front monochromatic clouds
                // backward along +dir onto the back surface, independent of minor-axis thickness s_min,
                // while leaving fine sub-degree detail (<0.01*dist) untouched.
                const float g_broad = cloud_breadth_weight(read3(scale), dist, fmaxf(0.010f, 0.5f * s.filament));
                if (g_broad > 0.f) {
                    const float push_dist = obs.push / obs.mass;
                    const float slide = fminf(s.cloud_push * g_broad * push_dist, 0.02f * dist);
                    if (isfinite(slide) && slide > 0.f) pos_next += slide * dir;
                }
            }
            write3(xyz, pos_next);

            const float3 omega = (-.5f*s.spin)*vote3(h.spin,torque,rho,s.rho2,eps);
            const float3 imag = make_float3(q.y,q.z,q.w);
            const float3 next = imag + q.x*omega + cross(omega,imag);
            rot = normalize(make_float4(q.x-dot(omega,imag),next.x,next.y,next.z));
            float flat_rate = 0.f;
            if (s.flat > 0.f) {
                const float s_lo = fminf(scale[0], fminf(scale[1], scale[2]));
                const float s_hi = fmaxf(scale[0], fmaxf(scale[1], scale[2]));
                const float s_mid = scale[0] + scale[1] + scale[2] - s_lo - s_hi;
                const float rel_sz = s_hi / fmaxf(0.015f * dist, 1.e-10f);
                const float g_sz = (rel_sz > 1.f) ? ((rel_sz - 1.f) / rel_sz) : 0.f;
                const float ratio = s_lo / fmaxf(s_mid, 1.e-10f);
                const float g_fat = fmaxf(0.f, ratio - 0.08f) / (ratio + 0.08f);
                flat_rate = s.flat * g_sz * g_fat;
            }
            #pragma unroll
            for (int k=0;k<3;++k) {
                const float u = vote(h.width+2*k,grad[k],rho,s.rho2,.1f*eps);
                const float hidden = ray[k]*ray[k]/fmaxf(norm,1.e-20f);
                const float d0=.025f*dist;
                const float area=scale[k]*scale[k];
                const float tax=spill*(area/(area+d0*d0));
                l[k] = clamp(l[k]-s.stretch*(u+tax)-(s.contraction+flat_rate)*hidden-s.shrink,logf(s.scene*1.e-7f),logf(s.scene));
            }
            // Euclidean projection of the three log widths onto the bounded
            // range cone. The sum is unchanged, hence so is det(covariance).
            const float L = s.log_aspect;
            const float lo = fminf(l[0],fminf(l[1],l[2]));
            const float hi = fmaxf(l[0],fmaxf(l[1],l[2]));
            if (L>0.f && hi-lo>L) {
                const float sum = l[0]+l[1]+l[2];
                const float mid = sum-lo-hi;
                float low = .5f*(lo+hi-L);
                if (mid<low) low=(sum-L)/3.f;
                else if (mid>low+L) low=(sum-2.f*L)/3.f;
                for (int k=0;k<3;++k) l[k]=clamp(l[k],low,low+L);
            }
            const float alpha = 1.f/(1.f+expf(-m.opacity[i]));
            const float da = v.opacity_grad[i];
            const float a_exc = fmaxf(0.f, alpha - s.opacity_tax_floor);
            m.opacity[i] = clamp(m.opacity[i]-s.alpha*(vote(h.opacity,da,rho,s.rho2,.1f*eps)+.5f*spill+s.opacity_tax*a_exc*a_exc),-7.f,8.f);
            if (s.max_screen_share > 0.f && s.max_screen_share < 1.f && s.screen_share_penalty > 0.f) {
                const float max_l = fmaxf(l[0], fmaxf(l[1], l[2]));
                const float op_now = 1.f / (1.f + expf(-m.opacity[i]));
                const float extend = sqrtf(2.f * logf(fmaxf(255.f * op_now, 1.f)));
                const float r_eff = expf(max_l) * extend;
                const float denom = fmaxf(dist, r_eff) + sqrtf(fmaxf(dist * dist - r_eff * r_eff, 0.f));
                const float share = (denom > 0.f && r_eff > 0.f) ? fminf(fmaxf(r_eff / denom, 0.f), 1.f) : 0.f;
                if (share > s.max_screen_share) {
                    const float excess = log2f(share / s.max_screen_share);
                    const float r_limit = (2.f * s.max_screen_share / (1.f + s.max_screen_share * s.max_screen_share)) * dist;
                    const float l_limit = logf(fmaxf(r_limit / fmaxf(extend, 1.f), s.scene * 1.e-7f));
                    const float shrink_step = s.stretch * s.screen_share_penalty * excess;
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        if (l[k] > l_limit) {
                            l[k] = fmaxf(l_limit, l[k] - shrink_step);
                            float* vote_w = h.width + 2 * k;
                            if (vote_w[0] < 0.f) vote_w[0] = vote_w[1] = 0.f;
                        }
                    }
                    m.opacity[i] = fmaxf(-7.f, m.opacity[i] - s.alpha * 0.5f * s.screen_share_penalty * excess);
                }
            }
        }
        // Workspace consists of two buffers each for keys and indices, followed
        // by the row multiplicities, stable offsets, counters and CUB scratch.
        struct Storage {
            float *keys, *sorted;
            int *ids, *order, *copies, *offsets;
            Count* count;
            void* scratch;
            static size_t prefix(int n) { return (6ull*n*sizeof(int)+sizeof(Count)+255) & ~size_t(255); }
            Storage(void* p,int n) {
                keys = static_cast<float*>(p);
                sorted = keys+n;
                ids = reinterpret_cast<int*>(sorted+n);
                order = ids+n;
                copies = order+n;
                offsets = copies+n;
                count = reinterpret_cast<Count*>(offsets+n);
                scratch = static_cast<char*>(p)+prefix(n);
            }
        };

        __device__ float value(const State& h, int k, Plan p) {
            const float a = h.absolute[k];
            if (p.unsigned_work) return a;
            const float b = h.sum[k];
            const float v = fmaxf(0.f,b*b-h.squares[k])/(a+1.e-20f) + (p.exploration + p.rare_explore*fmaxf(0.f,1.f-.125f*h.views))*a;
            return p.view_mean > 0.f ? v*powf(fmaxf(1.f,.125f*h.views),-p.view_mean) : v;
        }
        __device__ int axis(const State& h, Plan p, const float* l, float& best) {
            int chosen=0;
            best=0.f;
            const float longest = fmaxf(l[0],fmaxf(l[1],l[2]));
            #pragma unroll
            for (int k=0;k<3;++k) {
                // Penalize splits with little physical separation.
                const float s = (value(h,k,p) + p.texture_split * h.energy) * expf(.5f*(l[k]-longest));
                if (s>best) { best=s; chosen=k; }
            }
            return chosen;
        }
        __global__ void score_kernel(Plan p, Step step, Storage w, const bool* remove) {
            const int i = blockIdx.x*blockDim.x+threadIdx.x;
            if (i>=p.n) return;
            const State& h = step.state[i];
            const float* l = step.model.width+3*i;
            const float opacity = step.model.opacity[i];
            const float max_scale = fmaxf(l[0],fmaxf(l[1],l[2]));
            // A trial starts with negative peak. Its first contributing
            // training photo replaces that sentinel with observed evidence.
            bool dead = h.peak < 0.f || opacity < -5.53f || (h.views>=4.f && h.peak<p.min_peak && opacity<-2.f)
                        || max_scale > logf(step.scene*p.extent);
            if (remove) dead = remove[i];
            float score=0.f;
            axis(h,p,l,score);
            if (remove || h.mass<=0.f) score = 0.f;
            if (!dead) {
                atomicAdd(&w.count->live,1);
                if (score>0.f) atomicAdd(&w.count->births,1);
            }
            w.keys[i] = dead ? -1.f : score;
            w.ids[i] = i;
            w.copies[i] = dead ? 0 : 1;
        }
        __global__ void duplicate_kernel(Storage w, int births) {
            const int j = blockIdx.x*blockDim.x+threadIdx.x;
            if (j<births) w.copies[w.order[j]]=2;
        }
        __device__ unsigned mix32(unsigned x) {
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
        }
        __device__ float uniform01(unsigned& state) {
            state = mix32(state + 0x9e3779b9u);
            return (float(state >> 8) + .5f) * (1.f / 16777216.f);
        }
        __device__ float normal01(unsigned& state) {
            const float u = uniform01(state), v = uniform01(state);
            return sqrtf(-2.f * logf(u)) * cospif(2.f * v);
        }
        __device__ float eye_distance(const Plan& p, float3 mu) {
            constexpr int n = 128; // serv::clearance_side (serv_tracks.h)
            const float4 g = make_float4(p.grid[0],p.grid[1],p.grid[2],p.grid[3]);
            const float3 q = (mu - make_float3(g))/g.w;
            const int x = __float2int_rd(q.x), y = __float2int_rd(q.y), z = __float2int_rd(q.z);
            if (unsigned(x) >= n-1 || unsigned(y) >= n-1 || unsigned(z) >= n-1) return 0.f;
            const float3 t = q - make_float3(float(x), float(y), float(z));
            float cam = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
                cam += (a ? t.x : 1.f-t.x)*(b ? t.y : 1.f-t.y)*(c ? t.z : 1.f-t.z)*p.field[2*(((x+a)*n + y+b)*n + z+c)];
            }
            return cam;
        }

        __global__ void emit_kernel(Plan p, Step s, Storage w, Model out, State* state, float* angular_q_out) {
            const int i = blockIdx.x*blockDim.x+threadIdx.x;
            if (i>=p.n || w.copies[i]==0) return;
            const int dest=w.offsets[i];
            const Model m=s.model;
            const State& h=s.state[i];
            const float4 q = reinterpret_cast<float4*>(m.rotation)[i];
            float3 delta=make_float3(0.f);
            float tint=0.f, logit=m.opacity[i];
            int k=0;
            const bool split=w.copies[i]==2;
            constexpr float a=.797884561f;
            constexpr float b=.602810275f;
            if (split) {
                float best;
                k=axis(h,p,m.width+3*i,best);
                float3 axes[3];
                frame(q,axes);
                delta=(a*expf(m.width[3*i+k]))*axes[k];
                tint=(p.tint/.282094792f)*h.sum[k]/(1.e-20f+h.absolute[k]);
                const float alpha=1.f/(1.f+expf(-logit));
                const float overlap=.5f*b*expf(-a*a/(b*b));
                const float cp=fminf(.999f,alpha/(b+sqrtf(b*b-overlap*alpha)));
                logit=logf(cp/(1.f-cp));
            }
            unsigned rng = mix32(unsigned(i) * 0x9e3779b1u ^ mix32(p.seed));
            const bool sampled = split && p.sample_split > 0.f && uniform01(rng) < p.sample_split;
            float3 axes_s[3];
            if (sampled) frame(q,axes_s);
            for (int c=0;c<w.copies[i];++c) {
                const int j=dest+c;
                const float sign=c ? 1.f : -1.f;
                if (sampled) {
                    float3 off=make_float3(0.f);
                    #pragma unroll
                    for (int x=0;x<3;++x) off += (normal01(rng)*expf(m.width[3*i+x]))*axes_s[x];
                    if (c==1 && p.depth_split>0.f && p.field && h.sh[9]>1.e-20f) {
                        // h.direction holds the SH1 basis (-y, z, -x) of the eye-to-splat ray.
                        const float3 D=read3(h.direction)/h.sh[9];
                        const float3 ray=make_float3(-D.z,-D.x,D.y);
                        const float len=length(ray);
                        const float eye=eye_distance(p,read3(m.mean+3*i));
                        if (len>.5f && eye>0.f) off += (fabsf(normal01(rng))*p.depth_split*eye/len)*ray;
                    }
                    write3(out.mean+3*j,read3(m.mean+3*i)+off);
                    write3(out.width+3*j,read3(m.width+3*i)-make_float3(logf(1.6f)));
                } else {
                    write3(out.mean+3*j,read3(m.mean+3*i)+sign*delta);
                    write3(out.width+3*j,read3(m.width+3*i));
                    if (split) out.width[3*j+k]+=logf(b);
                }
                write3(out.dc+3*j,read3(m.dc+3*i)+make_float3(sign*tint));
                reinterpret_cast<float4*>(out.rotation)[j]=q;
                out.opacity[j]=logit;
                #pragma unroll
                for (int x=0;x<9;++x) out.sh[slot(j,x)]=m.sh[slot(i,x)];
                State next{};
                if (!split) {
                    next=h;
                    const float c=p.carry;
                    #pragma unroll
                    for (int x=0;x<3;++x) { next.sum[x]*=c; next.squares[x]*=c*c; next.absolute[x]*=c; }
                    next.peak*=.75f;
                    next.views*=c; next.mass*=c;
                    next.energy*=c;
                }
                state[j]=next;
                if (angular_q_out && s.angular_q) {
                    float* const dst_q = angular_q_out + 6*j;
                    if (!split) {
                        const float* const src_q = s.angular_q + 6*i;
                        #pragma unroll
                        for (int x=0;x<6;++x) dst_q[x]=src_q[x];
                    } else {
                        #pragma unroll
                        for (int x=0;x<6;++x) dst_q[x]=0.f;
                    }
                }
            }
        }

        size_t temp_size(int n) {
            size_t sort=0,scan=0;
            float *a=nullptr,*b=nullptr;
            int *c=nullptr,*d=nullptr;
            check(cub::DeviceRadixSort::SortPairsDescending(nullptr,sort,a,b,c,d,n));
            check(cub::DeviceScan::ExclusiveSum(nullptr,scan,c,d,n));
            return std::max(sort,scan);
        }
    } // namespace

    void observe(Step s, View v, cudaStream_t stream) {
        const int grid = (v.n+block-1)/block;
        if (s.angular_q && s.angular_mode == 1)
            observe_kernel<1><<<grid,block,0,stream>>>(s,v);
        else if (s.angular_q && s.angular_mode == 2)
            observe_kernel<2><<<grid,block,0,stream>>>(s,v);
        else
            observe_kernel<0><<<grid,block,0,stream>>>(s,v);
    }
    size_t workspace(int n) { return Storage::prefix(n)+temp_size(n); }
    Count select(Plan p, Step s, void* temp, const bool* remove, cudaStream_t stream) {
        Storage w(temp,p.n);
        check(cudaMemsetAsync(w.count,0,sizeof(Count),stream));
        score_kernel<<<(p.n+block-1)/block,block,0,stream>>>(p,s,w,remove);
        check(cudaGetLastError());
        Count host{};
        check(cudaMemcpyAsync(&host,w.count,sizeof(Count),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        host.births=std::min(host.births,std::max(0,p.budget-host.live));
        size_t bytes=temp_size(p.n);
        if (host.births) {
            size_t sort=bytes;
            check(cub::DeviceRadixSort::SortPairsDescending(w.scratch,sort,w.keys,w.sorted,w.ids,w.order,
                                                           p.n,0,32,stream));
            duplicate_kernel<<<(host.births+block-1)/block,block,0,stream>>>(w,host.births);
            check(cudaGetLastError());
        }
        check(cub::DeviceScan::ExclusiveSum(w.scratch,bytes,w.copies,w.offsets,p.n,stream));
        return host;
    }
    // Transport the centers independently of fitted footprint growth.
    namespace {
    __device__ float trace3(const float* w) { return expf(2.f * w[0]) + expf(2.f * w[1]) + expf(2.f * w[2]); }

    __global__ void init_transport21_kernel(const float* width, float* budget, int first, int count) {
        const int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= count) return;
        const int i = first + k;
        budget[i] = trace3(width + 3 * i);
    }

    __global__ void apply_transport21_kernel(Model src, Model dst, const float* before, float* after, int n, Storage s) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const int c = s.copies[i];
        if (c <= 0) return;
        const int j = s.offsets[i];
        const float B = before[i];
        if (c == 1) { after[j] = B; return; }
        const float3 v = .5f * (read3(dst.mean + 3 * (j + 1)) - read3(dst.mean + 3 * j));
        const float t = trace3(src.width + 3 * i);
        const float r = B >= t ? 1.f : (t > 0.f ? sqrtf(fmaxf(B, 0.f) / t) : 0.f);
        const float3 d = r * v, m = read3(src.mean + 3 * i);
        write3(dst.mean + 3 * j, m - d);
        write3(dst.mean + 3 * (j + 1), m + d);
        after[j] = after[j + 1] = fmaxf(0.f, B - dot(d, d));
    }
    } // namespace

    void init_transport21(Model m, float* budget, int first, int count, cudaStream_t stream) {
        if (count <= 0) return;
        init_transport21_kernel<<<(count + block - 1) / block, block, 0, stream>>>(m.width, budget, first, count);
        check(cudaGetLastError());
    }

    void apply_transport21(Model src, Model dst, const float* before, float* after, int n, void* temp, cudaStream_t stream) {
        if (n <= 0) return;
        apply_transport21_kernel<<<(n + block - 1) / block, block, 0, stream>>>(src, dst, before, after, n, Storage(temp, n));
        check(cudaGetLastError());
    }

    void commit(Plan p, Step s, void* temp, Model out, State* state, cudaStream_t stream,
                float* angular_q_out) {
        emit_kernel<<<(p.n+block-1)/block,block,0,stream>>>(p,s,Storage(temp,p.n),out,state,angular_q_out);
        check(cudaGetLastError());
    }
} // namespace lfs::training::serv

#include "serv_tracks.h"
namespace lfs::training::serv {
    namespace {
        __global__ void propose_kernel(Model dest, State* state, int start, int count,
                                       const float4* sites, int available) {
            const int i = blockIdx.x*blockDim.x + threadIdx.x;
            if (i >= count) return;
            const int row = start + i;
            // Uniform subsampling if the current budget cannot fit all trials.
            const float4 seed = sites[(static_cast<long long>(i)*available)/count];
            write3(dest.mean + 3*row, make_float3(seed));
            write3(dest.width + 3*row, make_float3(seed.w));
            reinterpret_cast<float4*>(dest.rotation)[row] = make_float4(1.f,0.f,0.f,0.f);
            dest.opacity[row] = -3.f;
            write3(dest.dc + 3*row, make_float3(0.f));
            // The entire destination SH allocation is zero-filled before commit.
            State trial{};
            trial.peak = -1.f;
            state[row] = trial;
        }

        __device__ void limit_axis(Step s, int i, int k, float limit) {
            float& x = s.model.width[3*i + k];
            if (x > limit) {
                x = limit;
                if (s.state) {
                    float* vote = s.state[i].width + 2*k;
                    if (vote[0] < 0.f) vote[0] = vote[1] = 0.f;
                }
            }
        }

        __global__ void ridge_kernel(Step s, int n, const float4* lines, int count, float gain, float reserve) {
            const int i = blockIdx.x*blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float3 mu = read3(s.model.mean + 3*i);
            float* const l = s.model.width + 3*i;
            const float lo = fminf(l[0], fminf(l[1], l[2]));
            const float hi = fmaxf(l[0], fmaxf(l[1], l[2]));
            const float mid = expf(l[0]+l[1]+l[2]-lo-hi);
            const float longest = expf(hi);
            float best = 1.f, target = 0.f;
            float3 tangent = make_float3(0.f);
            for (int j=0; j<count; ++j) {
                const float4 p = lines[2*j], d = lines[2*j+1];
                if (mid >= 1.5f*p.w || longest >= 8.f*p.w) continue;
                const float3 v = mu-make_float3(p);
                const float3 u = make_float3(d);
                const float3 residual = v - clamp(dot(v,u), 0.f, d.w)*u;
                const float dist = dot(residual,residual)/(9.f*p.w*p.w);
                if (dist < best) {
                    best = dist;
                    tangent = u;
                    target = fminf(3.f*p.w, .125f*d.w);
                }
            }
            if (best >= 1.f) return;
            const float rate = gain*(1.f-best);
            float4& rot = reinterpret_cast<float4*>(s.model.rotation)[i];
            const float4 q = normalize(rot);
            float3 axes[3];
            frame(q, axes);
            int k = 0;
            for (int j=1; j<3; ++j)
                if (fabsf(dot(tangent,axes[j])) > fabsf(dot(tangent,axes[k]))) k=j;
            const float3 a = axes[k];
            const float3 b = normalize((1.f-rate)*a + copysignf(rate,dot(tangent,a))*tangent);
            // Minimal world-space rotation from a to b, applied on the left.
            const float3 v = cross(a,b), imag = make_float3(q.y,q.z,q.w);
            const float w = 1.f+dot(a,b);
            const float3 next = w*imag + q.x*v + cross(v,imag);
            rot = normalize(make_float4(w*q.x-dot(v,imag), next.x, next.y, next.z));

            float change = clamp(rate*(logf(fminf(target,s.scene))-l[k]),0.f,.35f);
            if (change <= 0.f) return;
            l[k] += change;
            if (s.log_aspect > 0.f) {
                const float floor = l[k]-s.log_aspect;
                for (int j=0; j<3; ++j) {
                    change += fmaxf(0.f, floor-l[j]);
                    l[j] = fmaxf(l[j], floor);
                }
            }
            // Keep the integral of the opacity above the reserve. Never
            // raise a weak splat or cap how far a photo can reduce it.
            float& logit = s.model.opacity[i];
            if (reserve == 0.f) {
                logit = fmaxf(-7.f, logit-log1pf(expm1f(change)*(1.f+expf(logit))));
            } else {
                const float alpha = 1.f/(1.f+expf(-logit));
                if (alpha > reserve) {
                    const float adjusted = reserve+(alpha-reserve)*expf(-change);
                    logit = clamp(logf(adjusted/(1.f-adjusted)), -7.f, logit);
                }
            }
        }

        __global__ void clearance_kernel(Step s, int count, const float2* field,
                                         float4 grid, float weight, float angle,
                                         const int* cam_offsets, const float4* cam_pos, float4 cam_grid) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count) return;
            // Opt-in: fog is translucent; an opaque thin edge (glass rim) near the cameras is kept.
            if (s.clear_max_alpha < 1.f && 1.f/(1.f+expf(-s.model.opacity[i])) > s.clear_max_alpha) return;
            constexpr int n = clearance_side;
            float* position = s.model.mean + 3*i;
            const float3 mu = read3(position);
            const float3 q = (mu - make_float3(grid))/grid.w;
            const int x = __float2int_rd(q.x), y = __float2int_rd(q.y), z = __float2int_rd(q.z);
            if (unsigned(x) >= n-1 || unsigned(y) >= n-1 || unsigned(z) >= n-1) return;

            // Interpolate the distances and differentiate the same interpolant.
            const float3 t = q - make_float3(float(x), float(y), float(z));
            float camera = 0.f, margin = 0.f;
            float3 slope = make_float3(0.f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
                const float2 d = field[((x+a)*n + y+b)*n + z+c];
                const float u = a ? t.x : 1.f-t.x;
                const float v = b ? t.y : 1.f-t.y;
                const float w = c ? t.z : 1.f-t.z;
                const float f = (d.x - weight*d.y)/(1.f + weight);
                camera += u*v*w*d.x;
                margin += u*v*w*f;
                slope += f*make_float3((2*a-1)*v*w, (2*b-1)*u*w, (2*c-1)*u*v);
            }
            float d_ang = fmaxf(camera, grid.w);
            float3 exact_dir = make_float3(0.f);
            float exact_d = camera;
            float exact_safe = 0.f;
            bool has_exact = false;
            if (cam_offsets && cam_pos && camera < 2.f * grid.w) {
                const float inv_c = 1.f / cam_grid.w;
                const int cx = __float2int_rd((mu.x - cam_grid.x) * inv_c);
                const int cy = __float2int_rd((mu.y - cam_grid.y) * inv_c);
                const int cz = __float2int_rd((mu.z - cam_grid.z) * inv_c);
                constexpr int cs = cam_grid_side;
                if (cx >= -1 && cx <= cs && cy >= -1 && cy <= cs && cz >= -1 && cz <= cs) {
                    float best_sq = 1.e30f;
                    float3 best_delta = make_float3(0.f);
                    float best_safe = 0.f;
                    const int x0 = max(0, cx - 1), x1 = min(cs - 1, cx + 1);
                    const int y0 = max(0, cy - 1), y1 = min(cs - 1, cy + 1);
                    const int z0 = max(0, cz - 1), z1 = min(cs - 1, cz + 1);
                    for (int gx = x0; gx <= x1; ++gx) {
                        for (int gy = y0; gy <= y1; ++gy) {
                            const int cell_base = (gx * cs + gy) * cs;
                            const int start = cam_offsets[cell_base + z0];
                            const int end = cam_offsets[cell_base + z1 + 1];
                            for (int m = start; m < end; ++m) {
                                const float4 cp = cam_pos[m];
                                const float3 d = make_float3(mu.x - cp.x, mu.y - cp.y, mu.z - cp.z);
                                const float d2 = dot(d, d);
                                if (d2 < best_sq) { best_sq = d2; best_delta = d; best_safe = cp.w; }
                            }
                        }
                    }
                    if (best_sq < 1.e29f) {
                        exact_d = sqrtf(best_sq);
                        exact_safe = best_safe;
                        d_ang = fmaxf(exact_d, 0.04f * grid.w);
                        if (exact_d > 1.e-6f) exact_dir = best_delta / exact_d;
                        has_exact = true;
                    }
                }
            }
            if (angle > 0.f) {
                const float limit = logf(angle * d_ang);
                for (int k = 0; k < 3; ++k) limit_axis(s, i, k, limit);
            }
            if (has_exact && weight > 0.f && exact_d < exact_safe) {
                const float3 l_n = read3(s.model.width + 3 * i);
                const float radius_n = expf(fmaxf(l_n.x, fmaxf(l_n.y, l_n.z)));
                const float3 sc_n = make_float3(expf(l_n.x), expf(l_n.y), expf(l_n.z));
                const float gate_n = s.filament > 0.f
                    ? cloud_breadth_weight(sc_n, d_ang, 0.5f * s.filament)
                    : 1.f;
                const float pen_n = exact_safe - exact_d;
                const float step_n = fminf(0.25f * fmaxf(radius_n, 0.04f * grid.w), pen_n);
                if (dot(exact_dir, exact_dir) > 0.5f)
                    write3(position, mu + step_n * exact_dir);
                if (gate_n > 0.f) {
                    float& logit_n = s.model.opacity[i];
                    logit_n = fmaxf(-7.f, logit_n - 0.35f * gate_n * __saturatef(pen_n / fmaxf(exact_safe, 1.e-5f)));
                }
                return;
            }
            if (margin >= 0.f) return;
            const float3 l = read3(s.model.width + 3*i);
            const float radius = expf(fmaxf(l.x, fmaxf(l.y, l.z)));
            const float3 sc_c = make_float3(expf(l.x), expf(l.y), expf(l.z));
            const float gate = s.filament > 0.f ? (
                (s.cloud_push > 0.f || s.cloud_spill > 0.f)
                    ? cloud_breadth_weight(sc_c, d_ang, 0.5f * s.filament)
                    : diffuse_weight(sc_c, d_ang, s.filament)
            ) : 1.f;
            if (gate == 0.f) return;
            const float penetration = -margin / fmaxf(radius, grid.w);
            const float step = gate*fminf(.25f*radius, -margin);
            write3(position, mu + step*slope/fmaxf(length(slope), .1f*grid.w));
            float& logit = s.model.opacity[i];
            logit = fmaxf(-7.f, logit - s.clear_fade*gate*__saturatef(penetration));
        }

        // Closest feasible log widths at fixed mean. A direction with negative
        // stored loss gradient would immediately push a clipped axis outward.
        __global__ void envelope_kernel(Step s, int n, float3 center, float fraction,
                                        const unsigned char* support, float4 lattice, float local) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float3 mu = read3(s.model.mean + 3*i);
            const float3 d = mu - center;
            if (support) {
                const float3 p = (mu-make_float3(lattice))/lattice.w;
                const int x = __float2int_rn(p.x), y = __float2int_rn(p.y), z = __float2int_rn(p.z);
                if (unsigned(x|y|z) < 128u) {
                    const float strength = support[(x*128+y)*128+z]*(1.f/255.f);
                    fraction += (local-fraction)*strength;
                }
            }
            const float limit = logf(fraction * sqrtf(s.scene*s.scene + dot(d, d)));
            for (int k = 0; k < 3; ++k) limit_axis(s, i, k, limit);
        }
        __global__ void pack_photo_kernel(const void* target, bool bytes, float* map, int n) {
            const int i=blockIdx.x*blockDim.x+threadIdx.x;
            if (i>=n) return;
            unsigned rgb=0;
            #pragma unroll
            for (int k=0;k<3;++k) {
                const int j=i+k*n;
                const unsigned c=bytes ? static_cast<const unsigned char*>(target)[j] :
                    __float2uint_rn(255.f*__saturatef(static_cast<const float*>(target)[j]));
                rgb |= c<<(8*k);
            }
            // All 2^24 codes are exact and strictly negative including black.
            map[i]=-float(rgb+1u);
        }

        __device__ float luma(float3 x) { return (x.x+x.y+x.z)*(1.f/3.f); }
        __device__ float3 chroma(float3 x) { return x-make_float3(luma(x)); }
        __device__ float3 excess(float3 x, float limit) {
            return x*fmaxf(0.f,1.f-limit/fmaxf(length(x),1.e-8f));
        }
        __global__ void photo_kernel(Step s, int n, float gain, float mist) {
            const int i=blockIdx.x*blockDim.x+threadIdx.x;
            if (i>=n) return;
            const State& h=s.state[i];
            const Model m=s.model;
            const float inv=1.f/fmaxf(1.e-8f,h.mass);
            const float3 mean=inv*read3(h.sum);
            const float3 pivot=inv*read3(h.absolute);
            const float sigma=sqrtf(fmaxf(0.f,luma(inv*read3(h.squares)-mean*mean)));
            const float spread=fmaxf(0.f,1.f-dot(pivot,pivot));
            const float weak=.02f/(.02f+spread);
            const float risk=__saturatef(inv*h.peak);
            const float confidence=h.mass/(h.mass+3.f);
            const float3 scale=make_float3(expf(m.width[3*i]),expf(m.width[3*i+1]),expf(m.width[3*i+2]));
            const float extent=length(scale);
            const float broad=extent/(extent+.025f*s.scene);
            if (mist>0.f && h.mass>0.f) {
                // A small log-odds price for ambiguous layers. Retain the
                // opacity of isolated surfaces when there is no depth tail.
                const float tax=mist*confidence*risk*broad*(.25f+.75f*weak);
                m.opacity[i]=fmaxf(-7.f,m.opacity[i]-tax);
                float* l=m.width+3*i;
                write3(l,read3(l)-(.12f*tax)*scale/fmaxf(extent,1.e-10f));
            }
            if (gain<=0.f) return;
            constexpr float dc0=.282094792f, c1=.488602512f;
            float* base=m.dc+3*i;
            float3 color=make_float3(.5f)+dc0*read3(base);
            float3 offset=make_float3(0.f);
            const float axis[3]={pivot.x,pivot.y,pivot.z};
            const float rate=fminf(.35f,gain*(.25f+.75f*weak));
            #pragma unroll
            for (int k=0;k<3;++k) {
                const int ix=slot(i,3*k),iy=slot(i,3*k+1),iz=slot(i,3*k+2);
                const float3 a=make_float3(m.sh[ix],m.sh[iy],m.sh[iz]);
                color+=c1*axis[k]*a;
                const float3 next=a-rate*weak*(.06f*chroma(a)+.014f*a);
                m.sh[ix]=next.x; m.sh[iy]=next.y; m.sh[iz]=next.z;
                offset+=c1*axis[k]*next;
            }
            const float3 diff=color-mean;
            const float bright=luma(diff);
            const float grey=copysignf(fmaxf(0.f,fabsf(bright)-.18f-sigma),bright);
            const float3 shift=excess(chroma(diff),.036f+.5f*sigma)+make_float3(.3f*grey);
            // In the absence of observations only weakly penalize extreme
            // chroma of large unsupported rows. Never add a luminance target.
            color-=rate*(confidence*shift+(1.f-confidence)*broad*excess(chroma(color),.09f));
            write3(base,clamp((color-offset-make_float3(.5f))/dc0,-1.79f,2.4f));
            if (s.margin>0.f) bound_color(m,i,pivot,s.margin);
        }
        __global__ void track_kernel(Tracks v) {
            const int i = blockIdx.x*blockDim.x + threadIdx.x;
            if (i>=v.n) return;
            const float* ob = v.observations+5*i;
            const float3 world = read3(ob+2);
            const float* m = v.w2c;
            const float3 q = make_float3(dot(read3(m),world)+m[3], dot(read3(m+4),world)+m[7],
                                         dot(read3(m+8),world)+m[11]);
            const float z = v.radial ? length(q) : q.z;
            if (!(z>1.e-5f)) return;
            const float x = ob[0]*v.sx-.5f, y = ob[1]*v.sy-.5f;
            const int ix = __float2int_rn(x), iy = __float2int_rn(y);
            const float inv = .5f / (v.sigma*v.sigma);
            const int r = min(8,__float2int_ru(2.f*v.sigma));
            float wx=0.f,wy=0.f;
            for (int k=-r;k<=r;++k) {
                const float dx = ix+k-x, dy = iy+k-y;
                if (unsigned(ix+k)<unsigned(v.width)) wx+=expf(-inv*dx*dx);
                if (unsigned(iy+k)<unsigned(v.height)) wy+=expf(-inv*dy*dy);
            }
            if (!(wx*wy>1.e-6f)) return;
            const float gain=v.weight/(wx*wy*v.n);
            float cost=0.f;
            for (int a=max(0,iy-r);a<=min(iy+r,v.height-1);++a) {
                for (int b=max(0,ix-r);b<=min(ix+r,v.width-1);++b) {
                    const int k=a*v.width+b;
                    const float w=gain*expf(-inv*((a-y)*(a-y)+(b-x)*(b-x)));
                    // Positive finite ranges. The farthest proposal at a
                    // shared sample gives the strictest free-space estimate.
                    if (v.range_target && (a-y)*(a-y)+(b-x)*(b-x) <= 9.f && isfinite(z))
                        atomicMax(reinterpret_cast<unsigned*>(v.range_target+k), __float_as_uint(z));
                    const float d=v.depth[k]/z+.01f, alpha=v.alpha[k]+.01f;
                    const float rec=1.f/(d+alpha);
                    const float e=2.f*(d-alpha)*rec;
                    const float length=sqrtf(e*e+.01f*.01f);
                    const float t=4.f*w*e*rec*rec/length;
                    atomicAdd(v.gd+k,t*alpha/z);
                    atomicAdd(v.ga+k,-t*d-.04f*w);
                    cost+=w*(length-.01f+.04f*(1.f-v.alpha[k]));
                }
            }
            atomicAdd(v.loss,cost);
        }
    }
    void propose(Model dest, State* state, int start, int count, const float4* sites,
                 int available, cudaStream_t stream) {
        propose_kernel<<<(count+block-1)/block,block,0,stream>>>(dest,state,start,count,sites,available);
        check(cudaGetLastError());
    }
    void diffuse_ridges(Step s, int n, const float4* lines, int count,
                        float gain, float reserve, cudaStream_t stream) {
        if (n <= 0 || count <= 0) return;
        ridge_kernel<<<(n+block-1)/block,block,0,stream>>>(s,n,lines,count,gain,reserve);
        check(cudaGetLastError());
    }
    void apply_clearance(Step s, int n, const float2* distances, float4 grid,
                         float weight, float angle, cudaStream_t stream,
                         const int* cam_offsets, const float4* cam_pos, float4 cam_grid) {
        clearance_kernel<<<(n+block-1)/block,block,0,stream>>>(
            s, n, distances, grid, weight, angle, cam_offsets, cam_pos, cam_grid);
        check(cudaGetLastError());
    }

    namespace {
        inline int sheet_hash_size(int n) {
            int h = 1024;
            while (h < n && h < (1 << 23)) h <<= 1;
            return h;
        }
        inline int sheet_hash_bits(int h) {
            int bits = 0;
            while ((1 << bits) < h) ++bits;
            return bits;
        }
        struct SheetStorage {
            uint32_t *keys_in, *keys_out;
            int *ids_in, *ids_out, *cell_start, *cell_end;
            float *new_means, *new_dc, *new_sh, *new_opacity;
            float4* new_rots;
            unsigned char* active;
            void* cub_scratch;
            int hash_size;

            static size_t align256(size_t x) { return (x + 255ull) & ~size_t(255); }
            static size_t prefix(int n) {
                const size_t h = size_t(sheet_hash_size(n));
                size_t off = 0;
                off = align256(off + 2ull * n * sizeof(uint32_t));
                off = align256(off + 2ull * n * sizeof(int));
                off = align256(off + 2ull * h * sizeof(int));
                off = align256(off + 3ull * n * sizeof(float));
                off = align256(off + 3ull * n * sizeof(float));
                off = align256(off + 9ull * n * sizeof(float));
                off = align256(off + 1ull * n * sizeof(float));
                off = align256(off + 1ull * n * sizeof(float4));
                off = align256(off + 1ull * n * sizeof(unsigned char));
                return off;
            }
            SheetStorage(void* p, int n) {
                hash_size = sheet_hash_size(n);
                char* base = static_cast<char*>(p);
                size_t off = 0;
                keys_in = reinterpret_cast<uint32_t*>(base + off);
                keys_out = keys_in + n;
                off = align256(off + 2ull * n * sizeof(uint32_t));
                ids_in = reinterpret_cast<int*>(base + off);
                ids_out = ids_in + n;
                off = align256(off + 2ull * n * sizeof(int));
                cell_start = reinterpret_cast<int*>(base + off);
                cell_end = cell_start + hash_size;
                off = align256(off + 2ull * size_t(hash_size) * sizeof(int));
                new_means = reinterpret_cast<float*>(base + off);
                off = align256(off + 3ull * n * sizeof(float));
                new_dc = reinterpret_cast<float*>(base + off);
                off = align256(off + 3ull * n * sizeof(float));
                new_sh = reinterpret_cast<float*>(base + off);
                off = align256(off + 9ull * n * sizeof(float));
                new_opacity = reinterpret_cast<float*>(base + off);
                off = align256(off + 1ull * n * sizeof(float));
                new_rots = reinterpret_cast<float4*>(base + off);
                off = align256(off + 1ull * n * sizeof(float4));
                active = reinterpret_cast<unsigned char*>(base + off);
                off = align256(off + 1ull * n * sizeof(unsigned char));
                cub_scratch = base + off;
            }
        };

        size_t sheet_sort_temp(int n) {
            size_t bytes = 0;
            uint32_t *ka = nullptr, *kb = nullptr;
            int *va = nullptr, *vb = nullptr;
            const int bits = sheet_hash_bits(sheet_hash_size(n));
            check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, ka, kb, va, vb, n, 0, bits));
            return bytes;
        }

        __device__ __forceinline__ uint32_t hash_cell(int cx, int cy, int cz, int mask) {
            return ((uint32_t(cx) * 73856093u) ^ (uint32_t(cy) * 19349663u) ^ (uint32_t(cz) * 83492791u)) & uint32_t(mask);
        }

        __device__ __forceinline__ int3 cell_of(float3 mu, float inv_h) {
            return make_int3(__float2int_rd(mu.x * inv_h),
                             __float2int_rd(mu.y * inv_h),
                             __float2int_rd(mu.z * inv_h));
        }

        __global__ void sheet_hash_kernel(const float* means, int n, float inv_h, int mask,
                                          uint32_t* keys, int* ids) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float3 mu = read3(means + 3 * i);
            const bool ok = isfinite(mu.x) && isfinite(mu.y) && isfinite(mu.z);
            const int3 c = ok ? cell_of(mu, inv_h) : make_int3(0, 0, 0);
            keys[i] = hash_cell(c.x, c.y, c.z, mask);
            ids[i] = i;
        }

        __global__ void sheet_bounds_kernel(const uint32_t* keys, int n, int* start, int* end) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const uint32_t k = keys[i];
            if (i == 0 || keys[i - 1] != k) start[k] = i;
            if (i + 1 == n || keys[i + 1] != k) end[k] = i + 1;
        }

        __device__ __forceinline__ float sample_cam_dist(float3 mu, const float2* field, float4 grid, float fallback) {
            if (!field) return fallback;
            constexpr int n = clearance_side;
            const float3 q = (mu - make_float3(grid)) / grid.w;
            const int x = __float2int_rd(q.x), y = __float2int_rd(q.y), z = __float2int_rd(q.z);
            if (unsigned(x) >= n - 1 || unsigned(y) >= n - 1 || unsigned(z) >= n - 1) return fallback;
            const float3 t = q - make_float3(float(x), float(y), float(z));
            float cam = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
                const float u = a ? t.x : 1.f - t.x;
                const float v = b ? t.y : 1.f - t.y;
                const float w = c ? t.z : 1.f - t.z;
                cam += u * v * w * field[((x + a) * n + y + b) * n + z + c].x;
            }
            return fmaxf(cam, grid.w);
        }

        __device__ __forceinline__ bool sample_anchor(float3 mu, const float4* plane, const float4* meta,
                                                      float4 grid, float3& n_out, float& d_out,
                                                      float& rel_out, float& sig_out, float& band_out, float& d2d_out) {
            constexpr int n = sheet_side;
            const float3 q = (mu - make_float3(grid)) / grid.w;
            const int x = __float2int_rd(q.x), y = __float2int_rd(q.y), z = __float2int_rd(q.z);
            if (unsigned(x) >= n - 1 || unsigned(y) >= n - 1 || unsigned(z) >= n - 1) return false;
            const float3 t = q - make_float3(float(x), float(y), float(z));

            float best_tw = -1.f;
            float4 ref_p = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 ref_m = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
                const int idx = ((x + a) * n + y + b) * n + z + c;
                const float4 m = meta[idx];
                if (m.x <= 0.f) continue;
                const float tw = (a ? t.x : 1.f - t.x) * (b ? t.y : 1.f - t.y) * (c ? t.z : 1.f - t.z);
                if (tw > best_tw) {
                    best_tw = tw;
                    ref_p = plane[idx];
                    ref_m = m;
                }
            }
            if (best_tw < 0.f) return false;
            const float3 n0 = make_float3(ref_p);
            const float r0 = dot(n0, mu) + ref_p.w;

            float3 n_sum = make_float3(0.f);
            float d_sum = 0.f, rel_sum = 0.f, sig_sum = 0.f, band_sum = 0.f, d2d_sum = 0.f, w_compat = 0.f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int a = k >> 2, b = (k >> 1) & 1, c = k & 1;
                const int idx = ((x + a) * n + y + b) * n + z + c;
                const float4 m = meta[idx];
                if (m.x <= 0.f) continue;
                const float4 p = plane[idx];
                const float3 nc = make_float3(p);
                const float rc = dot(nc, mu) + p.w;
                if (dot(n0, nc) < 0.90f || fabsf(rc - r0) > 3.f * fmaxf(ref_m.y, m.y)) continue;
                const float tw = (a ? t.x : 1.f - t.x) * (b ? t.y : 1.f - t.y) * (c ? t.z : 1.f - t.z);
                n_sum += tw * nc;
                d_sum += tw * p.w;
                rel_sum += tw * m.x;
                sig_sum += tw * m.y;
                band_sum += tw * m.z;
                d2d_sum += tw * m.w;
                w_compat += tw;
            }
            if (w_compat <= 1e-6f || rel_sum <= 1e-4f) return false;
            const float nlen = length(n_sum);
            if (!(nlen > 1e-6f)) return false;
            n_out = n_sum / nlen;
            d_out = d_sum / w_compat;
            rel_out = rel_sum; // smoothly ramps toward 0 near abstaining corners/shelves
            sig_out = fmaxf(sig_sum / w_compat, 1e-5f);
            band_out = fmaxf(band_sum / w_compat, 1e-5f);
            d2d_out = d2d_sum / w_compat;
            return isfinite(n_out.x) && isfinite(d_out) && isfinite(rel_out) && isfinite(sig_out) && isfinite(d2d_out);
        }

        __device__ __forceinline__ float normal_certainty_dev(float3 s) {
            const float smin = fminf(s.x, fminf(s.y, s.z));
            const float smax = fmaxf(s.x, fmaxf(s.y, s.z));
            const float smid = s.x + s.y + s.z - smin - smax;
            const float t = fmaxf(0.f, smid / fmaxf(smin, 1e-12f) - 1.f);
            return (t * t) / (t * t + 1.f);
        }

        __device__ __forceinline__ float3 minor_axis_dev(float4 q, float3 l) {
            float3 a[3];
            frame(q, a);
            const int k = (l.x <= l.y && l.x <= l.z) ? 0 : (l.y <= l.z ? 1 : 2);
            return a[k];
        }

        __device__ __forceinline__ float3 mean_view_dir(const State& st) {
            if (!(st.sh[9] > 1e-12f)) return make_float3(0.f);
            const float3 d = read3(st.direction);
            const float len = length(d);
            return len > 1e-12f ? d / len : make_float3(0.f);
        }

        __device__ __forceinline__ float smoothstep_dev(float t) {
            const float u = __saturatef(t);
            return u * u * (3.f - 2.f * u);
        }

        __device__ __forceinline__ float tangent_radius_sq(float3 s) {
            const float smin = fminf(s.x, fminf(s.y, s.z));
            const float smax = fmaxf(s.x, fmaxf(s.y, s.z));
            const float smid = s.x + s.y + s.z - smin - smax;
            return fmaxf(smax * smid, 1e-10f);
        }

        __global__ void sheet_step_kernel(Step s, int n, const float4* grid_plane, const float4* grid_meta,
                                          float4 grid_box, float gain, float bend, float h_nb, float r_med,
                                          const float2* clearances, float4 clear_grid,
                                          const int* sorted_ids, const int* cell_start, const int* cell_end,
                                          int hash_mask, float* new_means, float4* new_rots,
                                          float* new_dc, float* new_sh, float* new_opacity,
                                          unsigned char* active, SheetStats* stats, bool gap_only) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            active[i] = 0;

            const float3 mu = read3(s.model.mean + 3 * i);
            if (!isfinite(mu.x) || !isfinite(mu.y) || !isfinite(mu.z)) return;
            const float logit_i = s.model.opacity[i];
            const float alpha_i = 1.f / (1.f + expf(-logit_i));
            if (alpha_i < 0.01f) return;

            float3 n_ref;
            float d_ref, rel, sigma_i, band_i, d2d_i;
            if (!sample_anchor(mu, grid_plane, grid_meta, grid_box, n_ref, d_ref, rel, sigma_i, band_i, d2d_i))
                return;

            const float r_i = dot(n_ref, mu) + d_ref;
            const float r_fine = 0.25f * r_med;
            const float b_pos = 1.15f * band_i;
            const float b_neg = (d2d_i <= 0.15f * r_med) ? (1.15f * 0.35f * r_fine) : (1.15f * 0.15f * r_fine);
            const float b_cap = (r_i >= 0.f) ? b_pos : fminf(b_pos, b_neg);
            const float u_band = r_i / fmaxf(b_cap, 1e-6f);
            if (fabsf(u_band) >= 1.f) return;
            const float g_band = (1.f - u_band * u_band) * (1.f - u_band * u_band);

            const float3 l_i = read3(s.model.width + 3 * i);
            const float3 sc_i = make_float3(expf(l_i.x), expf(l_i.y), expf(l_i.z));
            const float s_max = fmaxf(sc_i.x, fmaxf(sc_i.y, sc_i.z));
            const float rt2_i = tangent_radius_sq(sc_i);
            const float rt_i = sqrtf(rt2_i);
            const float cam_d = sample_cam_dist(mu, clearances, clear_grid, r_med);
            const float g_fil = s.filament > 0.f ? diffuse_weight(sc_i, cam_d, s.filament) : 1.f;
            if (g_fil <= 1e-5f) return;

            const float a_gap = smoothstep_dev((d2d_i - 0.06f * r_med) / (0.18f * r_med));
            const float a_off = smoothstep_dev((fabsf(r_i) / fmaxf(sigma_i, 1e-5f) - 2.5f) / 2.5f);
            const float a_old = fmaxf(a_gap, a_off);
            const float a_sparse = gap_only ? a_gap : a_old;
            if (stats) {
                atomicAdd(&stats->eligible, 1);
                if (a_off > a_gap + 1e-6f) atomicAdd(&stats->bypass_rows, 1);
            }
            if (a_sparse <= 1e-5f && !stats) return;

            constexpr float dc0 = 0.282094792f;
            const float3 dc_i = read3(s.model.dc + 3 * i);
            const float3 col_i = make_float3(0.5f) + dc0 * dc_i;
            const float inv_h = 1.f / h_nb;
            const int3 ci = cell_of(mu, inv_h);
            const float r2_max = 4.f * h_nb * h_nb;
            const float inv_2h2 = 0.5f * inv_h * inv_h;
            const float copl_thresh = fmaxf(3.f * sigma_i, 0.04f * r_med);

            // Pass 1: neighbor-centered color moments, co-located overlap optical depth, & bending normalization.
            float w_ov_sum = 0.f;
            float3 col_sum = make_float3(0.f);
            float col_sq_sum = 0.f;
            float w_coloc_sum = 0.f;
            float3 dc_coloc = make_float3(0.f);
            float sh_coloc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float tau_nb = 0.f;
            float3 rep_acc = make_float3(0.f);

            const float4 q_i = normalize(reinterpret_cast<const float4*>(s.model.rotation)[i]);
            const float3 n_i = minor_axis_dev(q_i, l_i);
            const float c_norm_i = normal_certainty_dev(sc_i);
            const float3 vdir_i = mean_view_dir(s.state[i]);
            const bool has_vdir_i = dot(vdir_i, vdir_i) > 0.25f;

            float nb_w_sum = 0.f;
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        const int nx = ci.x + dx, ny = ci.y + dy, nz = ci.z + dz;
                        const uint32_t bucket = hash_cell(nx, ny, nz, hash_mask);
                        const int st = cell_start[bucket];
                        if (st < 0) continue;
                        const int en = cell_end[bucket];
                        const int cnt = en - st;
                        const int stride = (cnt > 8) ? ((cnt + 7) / 8) : 1;
                        for (int idx = st; idx < en; idx += stride) {
                            const int j = sorted_ids[idx];
                            if (j == i) continue;
                            const float3 muj = read3(s.model.mean + 3 * j);
                            const int3 cj = cell_of(muj, inv_h);
                            if (cj.x != nx || cj.y != ny || cj.z != nz) continue;
                            const float3 dv = mu - muj;
                            const float d2 = dot(dv, dv);
                            if (d2 > r2_max || d2 < 1e-12f) continue;
                            const float alpha_j = 1.f / (1.f + expf(-s.model.opacity[j]));
                            if (alpha_j < 0.05f) continue;
                            float w_vis = 1.f;
                            if (has_vdir_i) {
                                const float3 vdir_j = mean_view_dir(s.state[j]);
                                if (dot(vdir_j, vdir_j) > 0.25f) {
                                    const float vd = fmaxf(0.f, dot(vdir_i, vdir_j));
                                    w_vis = vd * vd;
                                }
                            }
                            const float w_dist = expf(-d2 * inv_2h2);
                            const float3 dc_j = read3(s.model.dc + 3 * j);
                            const float3 col_j = make_float3(0.5f) + dc0 * dc_j;
                            const float3 l_j = read3(s.model.width + 3 * j);
                            const float3 sc_j = make_float3(expf(l_j.x), expf(l_j.y), expf(l_j.z));

                            const float d_perp = dot(n_ref, dv);
                            const float d_par2 = fmaxf(0.f, d2 - d_perp * d_perp);
                            if (fabsf(d_perp) < copl_thresh && w_vis > 0.25f) {
                                const float rt2_j = tangent_radius_sq(sc_j);
                                const float a_ji = alpha_j * expf(-0.5f * d_par2 / rt2_j);
                                tau_nb += -logf(fmaxf(1e-4f, 1.f - 0.99f * a_ji));
                                const float r_comb2 = fmaxf(0.5f * (rt2_i + rt2_j), 1e-8f);
                                if (d_par2 < r_comb2) {
                                    const float w_cl = alpha_j * w_vis * expf(-d_par2 / r_comb2);
                                    w_coloc_sum += w_cl;
                                    dc_coloc += w_cl * dc_j;
                                    #pragma unroll
                                    for (int k = 0; k < 9; ++k) sh_coloc[k] += w_cl * s.model.sh[slot(j, k)];
                                }
                                const float r_rep = fmaxf(0.6f * (rt_i + sqrtf(rt2_j)), 1e-4f);
                                if (d_par2 > 1e-10f && d_par2 < 2.25f * r_rep * r_rep) {
                                    const float3 t_ij = dv - d_perp * n_ref;
                                    const float inv_r2 = 1.f / (r_rep * r_rep);
                                    rep_acc += (alpha_j * expf(-0.5f * d_par2 * inv_r2) * inv_r2) * t_ij;
                                }
                                const float w_ov = alpha_j * w_vis * w_dist;
                                w_ov_sum += w_ov;
                                col_sum += w_ov * col_j;
                                col_sq_sum += w_ov * dot(col_j, col_j);
                            }

                            if (bend > 0.f) {
                                const float3 dc_diff = col_i - col_j;
                                const float w_col = expf(-dot(dc_diff, dc_diff) * (0.5f / (0.08f * 0.08f)));
                                const float c_norm_j = normal_certainty_dev(sc_j);
                                const float4 q_j = normalize(reinterpret_cast<const float4*>(s.model.rotation)[j]);
                                const float3 n_j = minor_axis_dev(q_j, l_j);
                                const float nd = dot(n_i, n_j);
                                const float w_norm = 1.f - c_norm_i * c_norm_j * (1.f - nd * nd);
                                nb_w_sum += alpha_j * w_vis * w_dist * w_col * w_norm;
                            }
                        }
                    }
                }
            }

            float sig_col2 = 0.f;
            if (w_ov_sum > 1e-6f) {
                const float3 c_bar = col_sum / w_ov_sum;
                sig_col2 = fmaxf(0.f, (col_sq_sum / w_ov_sum) - dot(c_bar, c_bar));
            }
            const float a_tex = 1.f / (1.f + sig_col2 / (0.06f * 0.06f));
            const float base_w = rel * g_band * a_tex * g_fil;
            if (stats) {
                atomicAdd(&stats->sum_w_old, base_w * a_old);
                atomicAdd(&stats->sum_w_new, base_w * a_gap);
            }
            if (a_sparse <= 1e-5f) return;
            const float w_anc = base_w * a_sparse;
            const float w_gap_anc = rel * g_band * a_gap * g_fil;
            if (w_anc <= 1e-5f && w_gap_anc <= 1e-5f) return;

            const float s_mob = fmaxf(s_max, 0.02f * r_med);
            const float eta_x = gain * s_mob * s_mob;
            const float inv_eta = 1.f / fmaxf(eta_x, 1e-12f);

            // 3x3 symmetric SPD Hessian H and right-hand side rhs
            float h00 = inv_eta, h01 = 0.f, h02 = 0.f, h11 = inv_eta, h12 = 0.f, h22 = inv_eta;
            float3 rhs = make_float3(0.f);
            float3 torque = make_float3(0.f);

            // Anchor point-to-plane MM precision & sign-invariant normal alignment
            if (w_anc > 1e-5f) {
                const float u_a = r_i / sigma_i;
                const float p_anc = w_anc / (sigma_i * sigma_i * sqrtf(1.f + u_a * u_a));
                h00 += p_anc * n_ref.x * n_ref.x;
                h01 += p_anc * n_ref.x * n_ref.y;
                h02 += p_anc * n_ref.x * n_ref.z;
                h11 += p_anc * n_ref.y * n_ref.y;
                h12 += p_anc * n_ref.y * n_ref.z;
                h22 += p_anc * n_ref.z * n_ref.z;
                rhs -= (p_anc * r_i) * n_ref;

                constexpr float lam_orient = 0.5f;
                if (c_norm_i > 0.f) {
                    const float dot_ar = dot(n_i, n_ref);
                    torque -= (w_anc * lam_orient * c_norm_i * dot_ar) * cross(n_i, n_ref);
                }
            }

            // Pass 2: neighbor coplanarity bending + sign-invariant normal disagreement (gated by w_anc)
            constexpr float gamma_n = 0.5f;
            if (w_anc > 1e-5f && bend > 0.f && nb_w_sum > 1e-6f) {
                const float inv_nb_w = 1.f / nb_w_sum;
                const float h_ij = fmaxf(sigma_i, 0.01f * r_med);
                const float inv_hij2 = 1.f / (h_ij * h_ij);
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            const int nx = ci.x + dx, ny = ci.y + dy, nz = ci.z + dz;
                            const uint32_t bucket = hash_cell(nx, ny, nz, hash_mask);
                            const int st = cell_start[bucket];
                            if (st < 0) continue;
                            const int en = cell_end[bucket];
                            const int cnt = en - st;
                            const int stride = (cnt > 8) ? ((cnt + 7) / 8) : 1;
                            for (int idx = st; idx < en; idx += stride) {
                                const int j = sorted_ids[idx];
                                if (j == i) continue;
                                const float3 muj = read3(s.model.mean + 3 * j);
                                const int3 cj = cell_of(muj, inv_h);
                                if (cj.x != nx || cj.y != ny || cj.z != nz) continue;
                                const float3 dv = mu - muj;
                                const float d2 = dot(dv, dv);
                                if (d2 > r2_max || d2 < 1e-12f) continue;
                                const float alpha_j = 1.f / (1.f + expf(-s.model.opacity[j]));
                                if (alpha_j < 0.05f) continue;
                                float w_vis = 1.f;
                                if (has_vdir_i) {
                                    const float3 vdir_j = mean_view_dir(s.state[j]);
                                    if (dot(vdir_j, vdir_j) > 0.25f) {
                                        const float vd = fmaxf(0.f, dot(vdir_i, vdir_j));
                                        w_vis = vd * vd;
                                    }
                                }
                                const float w_dist = expf(-d2 * inv_2h2);
                                const float3 col_j = make_float3(0.5f) + dc0 * read3(s.model.dc + 3 * j);
                                const float3 dc = col_i - col_j;
                                const float w_col = expf(-dot(dc, dc) * (0.5f / (0.08f * 0.08f)));
                                const float3 l_j = read3(s.model.width + 3 * j);
                                const float3 sc_j = make_float3(expf(l_j.x), expf(l_j.y), expf(l_j.z));
                                const float c_norm_j = normal_certainty_dev(sc_j);
                                const float4 q_j = normalize(reinterpret_cast<const float4*>(s.model.rotation)[j]);
                                const float3 n_j = minor_axis_dev(q_j, l_j);
                                const float nd = dot(n_i, n_j);
                                const float w_norm = 1.f - c_norm_i * c_norm_j * (1.f - nd * nd);
                                const float wn = (alpha_j * w_vis * w_dist * w_col * w_norm) * inv_nb_w;
                                if (wn <= 1e-6f) continue;

                                float3 nb_n = n_ref;
                                if (c_norm_i + c_norm_j >= 0.2f) {
                                    const float sgn = nd >= 0.f ? 1.f : -1.f;
                                    const float3 raw_n = c_norm_i * n_i + (c_norm_j * sgn) * n_j;
                                    const float rn_len = length(raw_n);
                                    if (rn_len > 1e-6f) nb_n = raw_n / rn_len;
                                }
                                const float proj = dot(nb_n, dv);
                                const float u_p = proj / h_ij;
                                const float p_b = (bend * w_anc * wn) * inv_hij2 / sqrtf(1.f + u_p * u_p);
                                h00 += p_b * nb_n.x * nb_n.x;
                                h01 += p_b * nb_n.x * nb_n.y;
                                h02 += p_b * nb_n.x * nb_n.z;
                                h11 += p_b * nb_n.y * nb_n.y;
                                h12 += p_b * nb_n.y * nb_n.z;
                                h22 += p_b * nb_n.z * nb_n.z;
                                rhs -= (p_b * proj) * nb_n;

                                if (c_norm_i > 0.f && c_norm_j > 0.f) {
                                    torque -= (bend * gamma_n * w_anc * wn * c_norm_i * c_norm_j * nd) * cross(n_i, n_j);
                                }
                            }
                        }
                    }
                }
            }

            // Closed-form 3x3 symmetric SPD solve via cofactors
            const float c00 = h11 * h22 - h12 * h12;
            const float c01 = h02 * h12 - h01 * h22;
            const float c02 = h01 * h12 - h02 * h11;
            const float c11 = h00 * h22 - h02 * h02;
            const float c12 = h01 * h02 - h00 * h12;
            const float c22 = h00 * h11 - h01 * h01;
            const float det = h00 * c00 + h01 * c01 + h02 * c02;
            if (!(det > 1e-24f) || !isfinite(det)) return;
            const float inv_det = 1.f / det;
            float3 dx_pos = make_float3(
                (c00 * rhs.x + c01 * rhs.y + c02 * rhs.z) * inv_det,
                (c01 * rhs.x + c11 * rhs.y + c12 * rhs.z) * inv_det,
                (c02 * rhs.x + c12 * rhs.y + c22 * rhs.z) * inv_det);
            if (!isfinite(dx_pos.x) || !isfinite(dx_pos.y) || !isfinite(dx_pos.z)) return;

            // In-plane tangent de-crowding when coplanar optical depth is heavy (featureless gaps only)
            if (w_gap_anc > 1e-4f && tau_nb > 1.8f) {
                float3 rep = (0.08f * w_gap_anc * s_mob * s_mob) * rep_acc;
                const float rlen = length(rep);
                const float rcap = 0.15f * s_mob;
                if (rlen > rcap) rep *= rcap / rlen;
                if (isfinite(rep.x) && isfinite(rep.y) && isfinite(rep.z)) dx_pos += rep;
            }

            const float step_cap = fminf(0.35f * r_med, fmaxf(2.f * s_max, 0.04f * r_med));
            float dnorm = length(dx_pos);
            if (dnorm > step_cap) {
                dx_pos *= step_cap / dnorm;
                dnorm = step_cap;
            }
            const float3 mu_new = mu + dx_pos;

            float3 omega = (-0.15f) * torque;
            const float onorm = length(omega);
            if (onorm > 0.15f) omega *= 0.15f / onorm;
            float4 q_new = q_i;
            if (onorm > 1e-10f && isfinite(omega.x) && isfinite(omega.y) && isfinite(omega.z)) {
                const float3 half = 0.5f * omega;
                const float3 imag = make_float3(q_i.y, q_i.z, q_i.w);
                const float3 next = imag + q_i.x * half + cross(half, imag);
                q_new = normalize(make_float4(q_i.x - dot(half, imag), next.x, next.y, next.z));
            }

            // Co-located coplanar color/SH1 harmony & safe excess-overdraw opacity relief
            float3 dc_new = dc_i;
            float sh_new[9];
            #pragma unroll
            for (int k = 0; k < 9; ++k) sh_new[k] = s.model.sh[slot(i, k)];
            float logit_new = logit_i;
            if (w_gap_anc > 1e-4f && w_coloc_sum > 1e-6f) {
                const float3 dc_bar = dc_coloc / w_coloc_sum;
                if (tau_nb > 2.0f) {
                    const float ov_str = __saturatef((tau_nb - 2.0f) / 3.0f);
                    const float beta_c = fminf(0.30f, 0.35f * w_gap_anc * ov_str);
                    dc_new = clamp((1.f - beta_c) * dc_i + beta_c * dc_bar, -1.79f, 2.4f);
                    #pragma unroll
                    for (int k = 0; k < 9; ++k) {
                        const float sh_bar = sh_coloc[k] / w_coloc_sum;
                        sh_new[k] = clamp((1.f - beta_c) * sh_new[k] + beta_c * sh_bar, -1.f, 1.f);
                    }
                }
                if (tau_nb > 2.8f && alpha_i > 0.15f) {
                    const float cdiff = dc0 * length(dc_i - dc_bar);
                    const float excess = __saturatef((tau_nb - 2.8f) / 3.0f);
                    logit_new = fmaxf(-7.f, logit_i - 0.15f * w_gap_anc * excess * (1.f + 4.f * cdiff));
                }
            }

            if (!isfinite(mu_new.x) || !isfinite(mu_new.y) || !isfinite(mu_new.z) ||
                !isfinite(q_new.x) || !isfinite(q_new.y) || !isfinite(q_new.z) || !isfinite(q_new.w) ||
                !isfinite(dc_new.x) || !isfinite(dc_new.y) || !isfinite(dc_new.z) || !isfinite(logit_new))
                return;

            write3(new_means + 3 * i, mu_new);
            new_rots[i] = q_new;
            write3(new_dc + 3 * i, dc_new);
            #pragma unroll
            for (int k = 0; k < 9; ++k) new_sh[9 * i + k] = isfinite(sh_new[k]) ? sh_new[k] : s.model.sh[slot(i, k)];
            new_opacity[i] = logit_new;
            active[i] = 1;
            if (stats) {
                atomicAdd(&stats->active, 1);
                atomicAdd(&stats->sum_shift, dnorm);
                atomicAdd(&stats->sum_rel, rel);
                atomicMaxFloat(&stats->max_shift, dnorm);
            }
        }

        __global__ void sheet_commit_kernel(Model m, int n, const float* new_means,
                                            const float4* new_rots, const float* new_dc,
                                            const float* new_sh, const float* new_opacity,
                                            const unsigned char* active) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n || !active[i]) return;
            write3(m.mean + 3 * i, read3(new_means + 3 * i));
            reinterpret_cast<float4*>(m.rotation)[i] = new_rots[i];
            write3(m.dc + 3 * i, read3(new_dc + 3 * i));
            #pragma unroll
            for (int k = 0; k < 9; ++k) m.sh[slot(i, k)] = new_sh[9 * i + k];
            m.opacity[i] = new_opacity[i];
        }
    } // namespace

    size_t sheet_workspace(int n) {
        if (n <= 0) return 0;
        return SheetStorage::prefix(n) + sheet_sort_temp(n);
    }

    void apply_sheet(Step s, int n, const float4* plane, const float4* meta, float4 grid,
                     float gain, float bend, float h_nb, float r_med,
                     const float2* clearances, float4 clear_grid,
                     void* scratch, SheetStats* stats, cudaStream_t stream,
                     bool gap_only) {
        if (n <= 0 || gain <= 0.f || !plane || !meta || !scratch) return;
        SheetStorage w(scratch, n);
        const int mask = w.hash_size - 1;
        const float inv_h = 1.f / fmaxf(h_nb, 1e-5f);
        sheet_hash_kernel<<<(n + block - 1) / block, block, 0, stream>>>(
            s.model.mean, n, inv_h, mask, w.keys_in, w.ids_in);
        check(cudaGetLastError());

        size_t sort_bytes = sheet_sort_temp(n);
        const int bits = sheet_hash_bits(w.hash_size);
        check(cub::DeviceRadixSort::SortPairs(
            w.cub_scratch, sort_bytes, w.keys_in, w.keys_out, w.ids_in, w.ids_out, n, 0, bits, stream));

        check(cudaMemsetAsync(w.cell_start, 0xff, size_t(w.hash_size) * sizeof(int), stream));
        sheet_bounds_kernel<<<(n + block - 1) / block, block, 0, stream>>>(
            w.keys_out, n, w.cell_start, w.cell_end);
        check(cudaGetLastError());

        sheet_step_kernel<<<(n + block - 1) / block, block, 0, stream>>>(
            s, n, plane, meta, grid, gain, bend, h_nb, r_med,
            clearances, clear_grid, w.ids_out, w.cell_start, w.cell_end, mask,
            w.new_means, w.new_rots, w.new_dc, w.new_sh, w.new_opacity, w.active, stats, gap_only);
        check(cudaGetLastError());

        sheet_commit_kernel<<<(n + block - 1) / block, block, 0, stream>>>(
            s.model, n, w.new_means, w.new_rots, w.new_dc, w.new_sh, w.new_opacity, w.active);
        check(cudaGetLastError());
    }
    void bound_width(Step s, int n, float3 center, float fraction, cudaStream_t stream,
                     const unsigned char* support, float4 lattice, float local) {
        if (n > 0) {
            envelope_kernel<<<(n+block-1)/block,block,0,stream>>>(s,n,center,fraction,support,lattice,local);
            check(cudaGetLastError());
        }
    }
    void pack_photo(const void* photo, bool bytes, float* map, int n, cudaStream_t stream) {
        pack_photo_kernel<<<(n+block-1)/block,block,0,stream>>>(photo,bytes,map,n);
        check(cudaGetLastError());
    }
    void regularize_photo(Step s, int n, float gain, float mist, cudaStream_t stream) {
        photo_kernel<<<(n+block-1)/block,block,0,stream>>>(s,n,gain,mist);
        check(cudaGetLastError());
    }
    void track_gradient(Tracks t, cudaStream_t stream) {
        if (t.n>0) {
            track_kernel<<<(t.n+block-1)/block,block,0,stream>>>(t);
            check(cudaGetLastError());
        }
    }
} // namespace lfs::training::serv

namespace lfs::training::serv {
    namespace {
        // A histogram of exposure errors cannot tell which parts of an image
        // are consistently dark. Project onto a local constant RGB basis.
        // Generic-viewpoint prior on the rendered surface. A depth discontinuity
        // seen without any photometric edge requires the occluder to match its
        // background exactly, which is non-generic. Penalize the second difference
        // of inverse range (zero on a plane for a pinhole camera, smooth for a
        // fisheye) wherever the training photo is locally uniform.
        __global__ void edge_depth_kernel(EdgeDepth v) {
            const int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
            const int s=v.stride;
            if (x<s || y<s || x>=v.width-s || y>=v.height-s) return;
            const int n=v.width*v.height, k=y*v.width+x;
            auto photo=[&](int i, int c) {
                const int at = v.hwc ? 3*i+c : c*n+i;
                return v.bytes ? static_cast<const unsigned char*>(v.photo)[at]*(1.f/255.f)
                               : static_cast<const float*>(v.photo)[at];
            };
            auto inv=[&](int i) {
                const float a=v.alpha[i], d=v.depth[i];
                return (a>.5f && d>1.e-6f) ? a/d : -1.f;
            };
            const float qc=inv(k);
            if (qc<=0.f) return;
            const float eps=.01f, inv_s2=1.f/(v.sigma*v.sigma);
            float cost=0.f;
            #pragma unroll
            for (int dir=0; dir<2; ++dir) {
                const int unit = dir ? v.width : 1;
                const int ka=k-s*unit, kb=k+s*unit;
                const float qa=inv(ka), qb=inv(kb);
                if (qa<=0.f || qb<=0.f) continue;
                float c=0.f;
                const int hop=v.dense ? 1 : max(1,s/4);
                for (int t=hop; t<=s; t+=hop) {
                    #pragma unroll
                    for (int ch=0; ch<3; ++ch) {
                        const float pc=photo(k,ch);
                        c=fmaxf(c,fmaxf(fabsf(photo(k-t*unit,ch)-pc),fabsf(photo(k+t*unit,ch)-pc)));
                    }
                }
                const float w=v.weight*expf(-c*c*inv_s2);
                if (w<1.e-6f) continue;
                const float e=(qa+qb-2.f*qc)/qc;
                const float r=sqrtf(e*e+eps*eps);
                cost+=w*(r-eps);
                const float g=w*e/r;  // dL/de
                const float dqa=g/qc, dqb=g/qc, dqc=-g*(qa+qb)/(qc*qc);
                // q = alpha/D with D the accumulated (unnormalized) depth.
                atomicAdd(v.gd+ka, -dqa*qa/v.depth[ka]); atomicAdd(v.ga+ka, v.alpha_scale*dqa/v.depth[ka]);
                atomicAdd(v.gd+kb, -dqb*qb/v.depth[kb]); atomicAdd(v.ga+kb, v.alpha_scale*dqb/v.depth[kb]);
                atomicAdd(v.gd+k,  -dqc*qc/v.depth[k]);  atomicAdd(v.ga+k,  v.alpha_scale*dqc/v.depth[k]);
            }
            if (cost>0.f) atomicAdd(v.loss,cost);
        }
        __global__ void chart_kernel(const float* image, const void* gt, bool bytes, float* grad,
                                     float* loss, int width, int height, float gain) {
            const int x=blockIdx.x*8+(threadIdx.x%8), y=blockIdx.y*8+threadIdx.x/8;
            const int k=(blockIdx.z*height+y)*width+x;
            const int lane=threadIdx.x%32;
            const bool valid=x<width && y<height;
            float residual=0.f;
            if (valid) {
                const float value=bytes ? static_cast<const unsigned char*>(gt)[k]*(1.f/255.f)
                                        : static_cast<const float*>(gt)[k];
                residual=image[k]-value;
            }
            __shared__ float sum[2];
            for (int delta=16;delta>0;delta>>=1)
                residual+=__shfl_down_sync(0xffffffffu,residual,delta);
            if (lane==0) sum[threadIdx.x/32]=residual;
            __syncthreads();
            const int n=min(8,width-int(blockIdx.x)*8)*min(8,height-int(blockIdx.y)*8);
            const float u=(sum[0]+sum[1])/n;
            constexpr float soft=.04f;
            const float length=sqrtf(u*u+soft*soft);
            const float w=gain/(3.f*width*height);
            if (valid) grad[k]+=w*u/length;
            if (threadIdx.x==0) atomicAdd(loss,w*n*(length-soft));
        }
    }
    void edge_depth_gradient(EdgeDepth v, cudaStream_t stream) {
        if (v.weight<=0.f || v.width<3 || v.height<3) return;
        const dim3 block2(16,16), grid2((v.width+15)/16,(v.height+15)/16);
        edge_depth_kernel<<<grid2,block2,0,stream>>>(v);
        check(cudaGetLastError());
    }
    void chart_gradient(const float* image, const void* gt, bool bytes, float* grad, float* loss,
                        int width, int height, float gain, cudaStream_t stream) {
        chart_kernel<<<dim3((width+7)/8,(height+7)/8,3),64,0,stream>>>(
            image,gt,bytes,grad,loss,width,height,gain);
        check(cudaGetLastError());
    }
} // namespace lfs::training::serv
