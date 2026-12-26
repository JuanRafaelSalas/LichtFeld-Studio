// SPDX-License-Identifier: GPL-3.0-or-later
#include <stdexcept>
#include "serv.hpp"
#include "serv_tracks.h"
#include "core/camera.hpp"
#include <cstring>
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "rasterization/fast_rasterizer.hpp"
#include "training/dataset.hpp"
#include "nanoflann.hpp"
#include <tbb/parallel_for.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace lfs::training {
    namespace serv {
        void init_transport21(Model, float*, int, int, cudaStream_t);
        void apply_transport21(Model, Model, const float*, float*, int, void*, cudaStream_t);
    }
    namespace {
        using namespace lfs::core;
        float option(const char* name, float fallback) {
            const char* s = std::getenv(name);
            if (!s) return fallback;
            char* end = nullptr;
            float x = std::strtof(s, &end);
            if (!std::isfinite(x) || x < 0 || end == s || *end)
                throw std::runtime_error(std::string("Invalid nonnegative SERV parameter ") + name);
            return x;
        }
        serv::Model pointers(SplatData& m) {
            return {m.means().ptr<float>(), m.scaling_raw().ptr<float>(), m.rotation_raw().ptr<float>(),
                    m.opacity_raw().ptr<float>(), m.sh0().ptr<float>(), m.shN().ptr<float>()};
        }
        constexpr size_t state_cols = sizeof(serv::State) / sizeof(float);
        constexpr size_t probe_cols = sizeof(serv::Probe) / sizeof(float);

        struct Sites {
            const float* xyz;
            size_t count;
            size_t kdtree_get_point_count() const { return count; }
            float kdtree_get_pt(size_t i, size_t k) const { return xyz[3*i+k]; }
            template <class Box>
            bool kdtree_get_bbox(Box&) const { return false; }
        };
        using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Sites>, Sites, 3>;

        float distance_to(const Tree& tree, const float* position) {
            uint32_t index;
            float squared;
            tree.knnSearch(position, 1, &index, &squared);
            return std::sqrt(squared);
        }
    }

    void Serv::initialize_clearance() {
        distances_ = {};
        cam_offsets_ = {};
        cam_pos_ = {};
        cam_grid_ = {};
        trials_ = {};
        ridges_ = {};
        ribbon_ = option("SERV_RIBBON", 0.f);
        line_reserve_ = option("SERV_LINE_RESERVE", 0.f);
        if (line_reserve_ > 1.f || (line_reserve_ > 0.f && ribbon_ <= 0.f))
            throw std::runtime_error("SERV_LINE_RESERVE needs SERV_RIBBON and a value in [0,1]");
        clearance_ = option("SERV_CLEARANCE", 0.f);
        angular_width_ = option("SERV_ANGLE", 0.f);
        const float quantile = option("SERV_REACH", 0.f);
        const bool no_trials = option("SERV_NO_TRIALS", 0.f) > 0.f;
        const bool local_clearance = option("SERV_LOCAL_CLEARANCE", 0.f) > 0.f;
        const bool exact_cam = option("SERV_EXACT_CAM", 0.f) > 0.f;
        const char* strands = std::getenv("SERV_STRANDS");
        if (ribbon_ > 1.f || (ribbon_ > 0.f && (!strands || !*strands)))
            throw std::runtime_error("SERV_RIBBON needs SERV_STRANDS and gain in [0,1]");
        if (strands && *strands && quantile <= 0.f)
            throw std::runtime_error("SERV_STRANDS requires SERV_REACH and SERV_CLEARANCE");
        if (quantile > 1.f || (quantile > 0.f && clearance_ == 0.f))
            throw std::runtime_error("SERV_REACH requires positive clearance and a quantile in [0,1]");
        if (local_clearance && (quantile <= 0.f || clearance_ <= 0.f))
            throw std::runtime_error("SERV_LOCAL_CLEARANCE requires positive SERV_CLEARANCE and SERV_REACH");
        if (clearance_ == 0.f && angular_width_ == 0.f) return;
        if (!views_ || views_->size() == 0)
            throw std::runtime_error("SERV clearance needs training cameras");

        std::vector<float> eyes;
        eyes.reserve(3 * views_->size());
        for (const auto& camera : views_->get_cameras()) {
            const auto pos = camera->cam_position().cpu().contiguous();
            if (pos.numel() != 3) throw std::runtime_error("Invalid SERV camera position");
            eyes.insert(eyes.end(), pos.ptr<float>(), pos.ptr<float>() + 3);
        }
        const auto seeds = model_.means().cpu().contiguous();
        const Sites cameras{eyes.data(), eyes.size()/3}, points{seeds.ptr<float>(), size_t(initial_)};
        const auto finite = [](float x) { return std::isfinite(x); };
        if (!std::all_of(eyes.begin(), eyes.end(), finite) ||
            !std::all_of(points.xyz, points.xyz + 3*points.count, finite))
            throw std::runtime_error("Nonfinite SERV clearance site");
        const Tree camera_tree(3, cameras), point_tree(3, points);
        std::array<float, 3> low{}, high{}, origin{};
        float span = base_.scene;
        for (int k = 0; k < 3; ++k) {
            low[k] = high[k] = eyes[k];
            for (size_t i = k; i < eyes.size(); i += 3) {
                low[k] = std::min(low[k], eyes[i]);
                high[k] = std::max(high[k], eyes[i]);
            }
            span = std::max(span, high[k] - low[k]);
        }
        // One immutable pair of distance fields. Growth and Morton reordering
        // cannot change the evidence that defines the margin.
        constexpr int n = serv::clearance_side;
        // Diagnostic only: SERV_CLEAR_COARSEN > 1 widens the field cells (reproduces a big-scene grid in a small one).
        const float spacing = 1.5f * span / (n - 1) * std::max(1.f, option("SERV_CLEAR_COARSEN", 1.f));
        for (int k = 0; k < 3; ++k)
            origin[k] = .5f * (low[k] + high[k] - spacing*(n-1));
        grid_ = make_float4(origin[0], origin[1], origin[2], spacing);
        auto host = Tensor::empty({n, n, n, 2}, core::Device::CPU);
        auto* field = host.ptr<float>();
        tbb::parallel_for(0, n*n, [&](int line) {
            const float x = origin[0] + (line/n)*spacing;
            const float y = origin[1] + (line%n)*spacing;
            for (int z = 0; z < n; ++z) {
                const float position[3] = {x, y, origin[2] + z*spacing};
                const int offset = 2*(line*n+z);
                field[offset] = distance_to(camera_tree, position);
                field[offset+1] = clearance_ > 0.f ? distance_to(point_tree, position) : 0.f;
            }
        });
        float reach_lo_for_cam = 0.5f * base_.scene;
        if (quantile > 0.f) {
            std::vector<float> ranges(points.count);
            tbb::parallel_for(size_t{0}, points.count, [&](size_t i) {
                ranges[i] = distance_to(camera_tree, points.xyz + 3*i);
            });
            const auto rank = size_t(quantile * double(ranges.size()-1));
            std::nth_element(ranges.begin(), ranges.begin()+rank, ranges.end());
            const float reach = ranges[rank];
            if (!(reach > 0.f) || !std::isfinite(reach))
                throw std::runtime_error("Degenerate SERV camera to seed range");
            const auto rank_lo_cam = size_t(0.25 * double(ranges.size() - 1));
            std::nth_element(ranges.begin(), ranges.begin() + rank_lo_cam, ranges.end());
            reach_lo_for_cam = std::max(ranges[rank_lo_cam], 1.e-6f);
            std::vector<float4> trials;
            if (local_clearance) {
                std::vector<float> ranges_copy = ranges;
                const auto rank_lo = size_t(0.25 * double(ranges_copy.size() - 1));
                std::nth_element(ranges_copy.begin(), ranges_copy.begin() + rank_lo, ranges_copy.end());
                const float reach_lo = std::max(ranges_copy[rank_lo], 1.e-6f);
                const auto rank_hi = size_t(0.85 * double(ranges_copy.size() - 1));
                std::nth_element(ranges_copy.begin(), ranges_copy.begin() + rank_hi, ranges_copy.end());
                const float reach_hi = std::max(ranges_copy[rank_hi], reach_lo);

                const auto& cam_list = views_->get_cameras();
                std::vector<float> cam_reach(cameras.count, reach);
                float cr_min = reach, cr_max = reach;
                std::vector<float> cam_ds;
                for (size_t m = 0; m < cam_list.size() && m < cameras.count; ++m) {
                    const float cx_m = eyes[3 * m], cy_m = eyes[3 * m + 1], cz_m = eyes[3 * m + 2];
                    cam_ds.clear();
                    for (const auto& ob : cam_list[m]->sfm_observations()) {
                        if (!std::isfinite(ob.x) || !std::isfinite(ob.y) || !std::isfinite(ob.z)) continue;
                        cam_ds.push_back(std::hypot(ob.x - cx_m, ob.y - cy_m, ob.z - cz_m));
                    }
                    if (cam_ds.size() >= 16) {
                        const auto c_rank = size_t(quantile * double(cam_ds.size() - 1));
                        std::nth_element(cam_ds.begin(), cam_ds.begin() + c_rank, cam_ds.end());
                        cam_reach[m] = std::clamp(cam_ds[c_rank], 0.5f * reach_lo, 2.0f * reach_hi);
                    }
                    if (m == 0) {
                        cr_min = cr_max = cam_reach[m];
                    } else {
                        cr_min = std::min(cr_min, cam_reach[m]);
                        cr_max = std::max(cr_max, cam_reach[m]);
                    }
                }
                std::vector<float> cr_sorted = cam_reach;
                std::nth_element(cr_sorted.begin(), cr_sorted.begin() + cr_sorted.size() / 2, cr_sorted.end());
                const float cr_med = cr_sorted[cr_sorted.size() / 2];

                const size_t k_nn = std::min<size_t>(4, cameras.count);
                tbb::parallel_for(0, n * n, [&](int line) {
                    const float px = origin[0] + (line / n) * spacing;
                    const float py = origin[1] + (line % n) * spacing;
                    std::array<uint32_t, 4> nn_idx{};
                    std::array<float, 4> nn_sq{};
                    for (int z = 0; z < n; ++z) {
                        const float position[3] = {px, py, origin[2] + z * spacing};
                        const size_t found_k = camera_tree.knnSearch(position, k_nn, nn_idx.data(), nn_sq.data());
                        float w_sum = 0.f, r_sum = 0.f;
                        for (size_t m = 0; m < found_k; ++m) {
                            const float w = 1.f / (std::sqrt(std::max(0.f, nn_sq[m])) + 0.1f * reach_lo);
                            w_sum += w;
                            r_sum += w * cam_reach[nn_idx[m]];
                        }
                        const float r_loc = w_sum > 0.f ? (r_sum / w_sum) : reach;
                        const int i = 2 * (line * n + z);
                        field[i + 1] = std::min(field[i + 1], r_loc / clearance_);
                    }
                });
                LOG_INFO("SERV local clearance: quantile {}, global {:.3f}, cam reach min/med/max {:.3f}/{:.3f}/{:.3f}, 0 ordinary trials",
                         quantile, reach, cr_min, cr_med, cr_max);
            } else {
                const float radius = .055f*reach;
                for (int x = 0; x < n; ++x) {
                    for (int y = 0; y < n; ++y) {
                        for (int z = 0; z < n; ++z) {
                            const int i = 2*((x*n+y)*n+z);
                            // Only propose births when the grid resolves this band.
                            if (!no_trials && radius >= .5f*spacing && ((x|y|z)&1) == 0 &&
                                std::abs(field[i]-reach) <= 1.2f*spacing && field[i+1] > .65f*reach) {
                                trials.push_back(make_float4(origin[0]+x*spacing, origin[1]+y*spacing,
                                                             origin[2]+z*spacing, std::log(radius)));
                            }
                            field[i+1] = std::min(field[i+1], reach/clearance_);
                        }
                    }
                }
            }
            // Only initial guesses. These share the ordinary trial budget and
            // visibility test, without any constraint to stay on the line.
            if (strands && *strands) {
                std::ifstream input(strands, std::ios::binary | std::ios::ate);
                if (!input) throw std::runtime_error("Cannot open SERV strand proposals");
                const std::streamoff bytes = input.tellg();
                constexpr std::streamoff stride = sizeof(float4);
                if (bytes <= 0 || bytes%stride || bytes > stride*1000000)
                    throw std::runtime_error("Invalid SERV strand proposal count");
                const auto original = trials.size();
                trials.resize(original + size_t(bytes/stride));
                input.seekg(0);
                if (!input.read(reinterpret_cast<char*>(trials.data()+original), bytes))
                    throw std::runtime_error("Truncated SERV strand proposals");
                for (size_t i = original; i < trials.size(); ++i) {
                    const auto t = trials[i];
                    if (!finite(t.x) || !finite(t.y) || !finite(t.z) || !finite(t.w) ||
                        t.w < std::log(base_.scene*1.e-7f) || t.w > std::log(base_.scene))
                        throw std::runtime_error("Invalid SERV strand proposal");
                }
                LOG_INFO("SERV strand sites {}, ordinary sites {}", trials.size()-original, original);
                if (ribbon_ > 0.f) {
                    // Consecutive samples in the proposal file are ordered by
                    // height. Break at gaps in the photographic evidence.
                    std::vector<float4> lines;
                    for (size_t a = original; a < trials.size();) {
                        const auto p = trials[a];
                        const float r = std::exp(p.w);
                        size_t b = a+1;
                        while (b < trials.size() && trials[b].w == p.w) {
                            const auto u = trials[b-1], v = trials[b];
                            if (std::hypot(v.x-u.x, v.y-u.y, v.z-u.z) > 1.6f*r) break;
                            ++b;
                        }
                        const auto q = trials[b-1];
                        const float len = std::hypot(q.x-p.x, q.y-p.y, q.z-p.z);
                        if (b-a >= 8 && len >= 8.f*r && finite(len)) {
                            lines.push_back(make_float4(p.x, p.y, p.z, r));
                            lines.push_back(make_float4((q.x-p.x)/len, (q.y-p.y)/len, (q.z-p.z)/len, len));
                        }
                        a = b;
                    }
                    if (lines.empty() || lines.size() > 512)
                        throw std::runtime_error("SERV_RIBBON requires 1 to 256 continuous ridge segments");
                    auto segments = Tensor::empty({lines.size()/2, size_t(8)}, core::Device::CPU);
                    std::memcpy(segments.ptr<float>(), lines.data(), lines.size()*sizeof(float4));
                    ridges_ = segments.cuda();
                    LOG_INFO("SERV ridge segments {}, gain {}, opacity reserve {}", lines.size()/2, ribbon_, line_reserve_);
                }
            }
            if (!trials.empty()) {
                auto candidates = Tensor::empty({trials.size(), 4}, core::Device::CPU);
                std::memcpy(candidates.ptr<float>(), trials.data(), trials.size()*sizeof(float4));
                trials_ = candidates.cuda();
            }
            LOG_INFO("SERV reach quantile {}, radius {}, {} trial sites", quantile, reach, trials.size());
        }
        if (exact_cam && cameras.count > 0) {
            constexpr int cs = serv::cam_grid_side;
            constexpr size_t cs3 = size_t(cs) * size_t(cs) * size_t(cs);
            const float cam_span = std::max({high[0] - low[0], high[1] - low[1], high[2] - low[2], 1.e-4f});
            const float cam_cell = std::max(cam_span / float(cs - 2), 2.f * spacing);
            float cam_origin[3];
            for (int k = 0; k < 3; ++k)
                cam_origin[k] = 0.5f * (low[k] + high[k] - cam_cell * cs);
            cam_grid_ = make_float4(cam_origin[0], cam_origin[1], cam_origin[2], cam_cell);

            std::vector<int> cell_id(cameras.count, 0);
            std::vector<int> counts(cs3, 0);
            std::vector<float> r_safe(cameras.count, 0.f);
            const size_t k_sfm = std::min<size_t>(8, points.count);
            float s_min = 1.e30f, s_max = 0.f;
            for (size_t m = 0; m < cameras.count; ++m) {
                float med_sq = reach_lo_for_cam * reach_lo_for_cam;
                if (k_sfm > 0) {
                    std::array<uint32_t, 8> s_idx{};
                    std::array<float, 8> s_sq{};
                    const size_t got = point_tree.knnSearch(eyes.data() + 3 * m, k_sfm, s_idx.data(), s_sq.data());
                    if (got > 0) {
                        std::sort(s_sq.begin(), s_sq.begin() + got);
                        med_sq = s_sq[got / 2];
                    }
                }
                const float r_omni = std::clamp(std::sqrt(std::max(0.f, med_sq)),
                                                0.05f * reach_lo_for_cam, 0.5f * reach_lo_for_cam);
                r_safe[m] = 0.65f * r_omni;
                s_min = std::min(s_min, r_safe[m]);
                s_max = std::max(s_max, r_safe[m]);
                const int cx = std::clamp(int(std::floor((eyes[3 * m + 0] - cam_origin[0]) / cam_cell)), 0, cs - 1);
                const int cy = std::clamp(int(std::floor((eyes[3 * m + 1] - cam_origin[1]) / cam_cell)), 0, cs - 1);
                const int cz = std::clamp(int(std::floor((eyes[3 * m + 2] - cam_origin[2]) / cam_cell)), 0, cs - 1);
                const int cid = (cx * cs + cy) * cs + cz;
                cell_id[m] = cid;
                counts[cid] += 1;
            }
            std::vector<float> rs_sorted = r_safe;
            std::nth_element(rs_sorted.begin(), rs_sorted.begin() + rs_sorted.size() / 2, rs_sorted.end());
            const float s_med = rs_sorted[rs_sorted.size() / 2];

            auto off_cpu = Tensor::empty({cs3 + 1}, core::Device::CPU, core::DataType::Int32);
            int* off_ptr = off_cpu.ptr<int>();
            off_ptr[0] = 0;
            for (size_t c = 0; c < cs3; ++c)
                off_ptr[c + 1] = off_ptr[c] + counts[c];

            std::vector<int> cursor(off_ptr, off_ptr + cs3);
            auto pos_cpu = Tensor::empty({cameras.count, size_t(4)}, core::Device::CPU);
            float4* pos_ptr = reinterpret_cast<float4*>(pos_cpu.ptr<float>());
            for (size_t m = 0; m < cameras.count; ++m) {
                const int dst = cursor[cell_id[m]]++;
                pos_ptr[dst] = make_float4(eyes[3 * m + 0], eyes[3 * m + 1], eyes[3 * m + 2], r_safe[m]);
            }
            cam_offsets_ = off_cpu.cuda();
            cam_pos_ = pos_cpu.cuda();
            LOG_INFO("SERV exact near-camera grid {}^3, cell {:.3f}, {} cameras, safe min/med/max {:.3f}/{:.3f}/{:.3f}",
                     cs, cam_cell, cameras.count, s_min, s_med, s_max);
        }
        distances_ = host.cuda();
        LOG_INFO("SERV clearance {}, angle {}, {} eyes, grid spacing {}",
                 clearance_, angular_width_, cameras.count, spacing);
    }

    namespace {
        struct Vec3d {
            double x = 0., y = 0., z = 0.;
        };
        inline Vec3d operator+(Vec3d a, Vec3d b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
        inline Vec3d operator-(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
        inline Vec3d operator*(double s, Vec3d a) { return {s * a.x, s * a.y, s * a.z}; }
        inline double dot3(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
        inline Vec3d cross3(Vec3d a, Vec3d b) {
            return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
        }
        inline double norm3(Vec3d a) { return std::sqrt(dot3(a, a)); }

        // Smallest eigenvector of a 3x3 symmetric matrix via cyclic Jacobi sweeps.
        Vec3d smallest_eigenvector_3x3(double a00, double a01, double a02, double a11, double a12, double a22) {
            double a[3][3] = {{a00, a01, a02}, {a01, a11, a12}, {a02, a12, a22}};
            double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            for (int sweep = 0; sweep < 10; ++sweep) {
                for (int p = 0; p < 3; ++p) {
                    for (int q = p + 1; q < 3; ++q) {
                        const double apq = a[p][q];
                        if (std::abs(apq) <= 1e-18) continue;
                        const double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                        const double c = 1.0 / std::sqrt(1.0 + t * t);
                        const double s = t * c;
                        const double app = a[p][p] - t * apq;
                        const double aqq = a[q][q] + t * apq;
                        a[p][p] = app;
                        a[q][q] = aqq;
                        a[p][q] = a[q][p] = 0.0;
                        const int r = 3 - p - q;
                        const double arp = a[r][p], arq = a[r][q];
                        a[r][p] = a[p][r] = c * arp - s * arq;
                        a[r][q] = a[q][r] = s * arp + c * arq;
                        for (int k = 0; k < 3; ++k) {
                            const double vkp = v[k][p], vkq = v[k][q];
                            v[k][p] = c * vkp - s * vkq;
                            v[k][q] = s * vkp + c * vkq;
                        }
                    }
                }
            }
            int k = 0;
            if (a[1][1] < a[k][k]) k = 1;
            if (a[2][2] < a[k][k]) k = 2;
            Vec3d e{v[0][k], v[1][k], v[2][k]};
            const double len = norm3(e);
            return len > 1e-15 ? (1.0 / len) * e : Vec3d{0., 0., 1.};
        }

        inline uint64_t splitmix64(uint64_t& state) {
            uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        }

        struct LandmarkKey {
            uint32_t x, y, z;
            bool operator==(const LandmarkKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
        };
        struct LandmarkKeyHash {
            size_t operator()(const LandmarkKey& k) const noexcept {
                uint64_t h = (uint64_t(k.x) * 0x9e3779b185ebca87ULL) ^
                             (uint64_t(k.y) * 0xc2b2ae3d27d4eb4fULL) ^
                             (uint64_t(k.z) * 0x165667b19e3779f9ULL);
                return size_t(h ^ (h >> 32));
            }
        };
        inline uint32_t canonical_bits(float f) {
            if (f == 0.f) f = 0.f; // normalize -0.0f
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            return u;
        }
        struct VoxelKey {
            int64_t x, y, z;
            bool operator==(const VoxelKey& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
        };
        struct VoxelKeyHash {
            size_t operator()(const VoxelKey& k) const noexcept {
                uint64_t h = (uint64_t(k.x) * 73856093ULL) ^
                             (uint64_t(k.y) * 19349663ULL) ^
                             (uint64_t(k.z) * 83492791ULL);
                return size_t(h ^ (h >> 29));
            }
        };
        struct PlaneAnchor {
            Vec3d n{};
            double d = 0., rel = 0., sigma = 0., band = 0., d2d = 0.;
            int scale_idx = -1;
        };
    } // namespace

    void Serv::initialize_sheet() {
        sheet_plane_ = {};
        sheet_meta_ = {};
        sheet_scratch_ = {};
        sheet_stats_ = {};
        sheet_ = option("SERV_SHEET", 0.f);
        sheet_bend_ = option("SERV_SHEET_BEND", 1.f);
        const float gap_opt = option("SERV_SHEET_GAP_ONLY", 0.f);
        if (gap_opt != 0.f && gap_opt != 1.f)
            throw std::runtime_error("SERV_SHEET_GAP_ONLY must be 0 or 1");
        sheet_gap_only_ = gap_opt > 0.f;
        if (sheet_ > 4.f || sheet_bend_ > 10.f)
            throw std::runtime_error("SERV_SHEET must be in [0,4] and SERV_SHEET_BEND in [0,10]");
        if (sheet_ == 0.f) return;
        if (!views_ || views_->size() == 0)
            throw std::runtime_error("SERV sheet needs training cameras");

        const auto t_start = std::chrono::steady_clock::now();
        std::vector<float> eyes;
        eyes.reserve(3 * views_->size());
        struct TrackAccum {
            Vec3d pos{};
            Vec3d vsum{};
            int count = 0;
        };
        std::unordered_map<LandmarkKey, TrackAccum, LandmarkKeyHash> tracks;
        tracks.reserve(size_t(initial_) * 2);

        for (const auto& camera : views_->get_cameras()) {
            const auto pos = camera->cam_position().cpu().contiguous();
            if (pos.numel() != 3) throw std::runtime_error("Invalid SERV camera position");
            const float* c = pos.ptr<float>();
            if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2]))
                throw std::runtime_error("Nonfinite SERV camera position");
            eyes.insert(eyes.end(), c, c + 3);
            const Vec3d eye{c[0], c[1], c[2]};
            for (const auto& ob : camera->sfm_observations()) {
                if (!std::isfinite(ob.x) || !std::isfinite(ob.y) || !std::isfinite(ob.z)) continue;
                const LandmarkKey key{canonical_bits(ob.x), canonical_bits(ob.y), canonical_bits(ob.z)};
                const Vec3d p{ob.x, ob.y, ob.z};
                const Vec3d v = eye - p;
                const double dist = norm3(v);
                if (!(dist > 1e-6)) continue;
                auto& acc = tracks[key];
                if (acc.count == 0) acc.pos = p;
                acc.vsum = acc.vsum + (1.0 / dist) * v;
                acc.count += 1;
            }
        }
        if (tracks.empty())
            throw std::runtime_error("SERV sheet requires training SfM observations");

        // Filter for trustworthy multi-view landmarks (track length >= 3, angular spread >= 0.04).
        std::vector<float> raw_xyz;
        std::vector<Vec3d> raw_v;
        std::vector<double> raw_w;
        raw_xyz.reserve(tracks.size() * 3);
        raw_v.reserve(tracks.size());
        raw_w.reserve(tracks.size());
        for (const auto& [_, acc] : tracks) {
            if (acc.count < 3) continue;
            const Vec3d vbar = (1.0 / acc.count) * acc.vsum;
            const double vn = norm3(vbar);
            const double sp2 = std::max(0.0, 1.0 - vn * vn);
            if (sp2 < 0.04 * 0.04 || vn < 0.1) continue;
            const double w = (double(acc.count - 2) / double(acc.count)) * (sp2 / (sp2 + 0.04 * 0.04));
            raw_xyz.push_back(float(acc.pos.x));
            raw_xyz.push_back(float(acc.pos.y));
            raw_xyz.push_back(float(acc.pos.z));
            raw_v.push_back((1.0 / vn) * vbar);
            raw_w.push_back(w);
        }
        const size_t n_trust = raw_w.size();
        if (n_trust < 32) {
            LOG_WARN("SERV sheet: only {} trustworthy landmarks; abstaining", n_trust);
            return;
        }

        const Sites cameras{eyes.data(), eyes.size() / 3};
        const Tree cam_tree(3, cameras);
        std::vector<float> ranges(n_trust);
        tbb::parallel_for(size_t{0}, n_trust, [&](size_t i) {
            ranges[i] = distance_to(cam_tree, raw_xyz.data() + 3 * i);
        });
        std::nth_element(ranges.begin(), ranges.begin() + n_trust / 2, ranges.end());
        const double r_med = double(ranges[n_trust / 2]);
        if (!(r_med > 1e-6) || !std::isfinite(r_med))
            throw std::runtime_error("Degenerate SERV sheet camera-to-landmark range");
        sheet_r_med_ = float(r_med);

        // Area-equalized voxel decimation so dense texture clumps cannot outvote sparse walls.
        const double h_vox = 0.04 * r_med;
        struct VoxelAccum {
            Vec3d psum{}, vsum{};
            double wsum = 0.;
        };
        std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> vox_map;
        vox_map.reserve(n_trust);
        for (size_t i = 0; i < n_trust; ++i) {
            const Vec3d p{raw_xyz[3 * i], raw_xyz[3 * i + 1], raw_xyz[3 * i + 2]};
            const VoxelKey vk{int64_t(std::floor(p.x / h_vox)),
                              int64_t(std::floor(p.y / h_vox)),
                              int64_t(std::floor(p.z / h_vox))};
            auto& va = vox_map[vk];
            const double w = raw_w[i];
            va.psum = va.psum + w * p;
            va.vsum = va.vsum + w * raw_v[i];
            va.wsum += w;
        }

        const size_t n_dec = vox_map.size();
        std::vector<float> dec_xyz;
        std::vector<Vec3d> dec_v;
        std::vector<double> dec_w;
        dec_xyz.reserve(n_dec * 3);
        dec_v.reserve(n_dec);
        dec_w.reserve(n_dec);
        for (const auto& [_, va] : vox_map) {
            if (!(va.wsum > 0.)) continue;
            const Vec3d p = (1.0 / va.wsum) * va.psum;
            const double vn = norm3(va.vsum);
            if (!(vn > 1e-6)) continue;
            dec_xyz.push_back(float(p.x));
            dec_xyz.push_back(float(p.y));
            dec_xyz.push_back(float(p.z));
            dec_v.push_back((1.0 / vn) * va.vsum);
            dec_w.push_back(std::min(1.0, va.wsum));
        }

        const Sites dec_sites{dec_xyz.data(), dec_w.size()};
        const Tree lm_tree(3, dec_sites);

        // Subsample training cameras (<= 256) for fast opaque-camera validation.
        std::vector<Vec3d> check_cams;
        const size_t n_cams = cameras.count;
        const size_t cam_cap = std::min<size_t>(n_cams, 256);
        check_cams.reserve(cam_cap);
        for (size_t i = 0; i < cam_cap; ++i) {
            const size_t idx = (i * n_cams) / cam_cap;
            check_cams.push_back({eyes[3 * idx], eyes[3 * idx + 1], eyes[3 * idx + 2]});
        }

        // Bounded 64^3 world grid covering the training-eye / scene box.
        std::array<float, 3> low{}, high{}, origin{};
        float span = base_.scene;
        for (int k = 0; k < 3; ++k) {
            low[k] = high[k] = eyes[k];
            for (size_t i = k; i < eyes.size(); i += 3) {
                low[k] = std::min(low[k], eyes[i]);
                high[k] = std::max(high[k], eyes[i]);
            }
            span = std::max(span, high[k] - low[k]);
        }
        constexpr int n = serv::sheet_side;
        const float spacing = 1.5f * span / float(n - 1);
        for (int k = 0; k < 3; ++k)
            origin[k] = 0.5f * (low[k] + high[k] - spacing * float(n - 1));
        sheet_grid_ = make_float4(origin[0], origin[1], origin[2], spacing);

        const double radii[3] = {0.25 * r_med, 0.55 * r_med, 1.10 * r_med};
        auto host_plane = Tensor::zeros({size_t(n), size_t(n), size_t(n), 4}, core::Device::CPU);
        auto host_meta = Tensor::zeros({size_t(n), size_t(n), size_t(n), 4}, core::Device::CPU);
        auto* plane_ptr = host_plane.ptr<float>();
        auto* meta_ptr = host_meta.ptr<float>();

        std::atomic<int> count_scale[3] = {0, 0, 0};

        tbb::parallel_for(0, n * n, [&](int line) {
            const int gx = line / n;
            const int gy = line % n;
            const float qx = origin[0] + float(gx) * spacing;
            const float qy = origin[1] + float(gy) * spacing;
            std::vector<nanoflann::ResultItem<uint32_t, float>> matches;
            matches.reserve(512);
            std::vector<Vec3d> P, V;
            std::vector<double> W, D2, E, VD, U1, U2, Angles;
            std::vector<uint8_t> Inlier;
            P.reserve(384); V.reserve(384); W.reserve(384); D2.reserve(384);
            E.reserve(384); VD.reserve(384); U1.reserve(384); U2.reserve(384);
            Inlier.reserve(384); Angles.reserve(384);

            for (int gz = 0; gz < n; ++gz) {
                const float qz = origin[2] + float(gz) * spacing;
                const float qf[3] = {qx, qy, qz};
                const double d_nn = double(distance_to(lm_tree, qf));
                if (d_nn > 0.85 * radii[2]) continue;

                const Vec3d q{qx, qy, qz};
                PlaneAnchor best{};
                bool found = false;

                for (int s_idx = 0; s_idx < 3 && !found; ++s_idx) {
                    const double R_s = radii[s_idx];
                    matches.clear();
                    const size_t n_found = lm_tree.radiusSearch(qf, float(R_s * R_s), matches);
                    int n_core = 0;
                    const float core_r2 = float((0.35 * R_s) * (0.35 * R_s));
                    for (size_t m = 0; m < n_found; ++m)
                        if (matches[m].second <= core_r2) ++n_core;

                    if (n_found >= 12) {
                        P.clear(); V.clear(); W.clear(); D2.clear();
                        const size_t use_n = std::min<size_t>(n_found, 384);
                        double w_all = 0.;
                        for (size_t j = 0; j < use_n; ++j) {
                            const size_t src = (use_n == n_found) ? j : size_t((j * n_found) / use_n);
                            const uint32_t id = matches[src].first;
                            P.push_back({dec_xyz[3 * id], dec_xyz[3 * id + 1], dec_xyz[3 * id + 2]});
                            V.push_back(dec_v[id]);
                            W.push_back(dec_w[id]);
                            D2.push_back(double(matches[src].second));
                            w_all += dec_w[id];
                        }
                        if (w_all >= 10.0) {
                            const double tau = 0.035 * R_s;
                            const double inv_tau2 = 1.0 / (tau * tau);
                            const double min_area2 = (0.04 * R_s * R_s) * (0.04 * R_s * R_s);
                            uint64_t rng_state = (uint64_t(gx) * 73856093ULL) ^
                                                 (uint64_t(gy) * 19349663ULL) ^
                                                 (uint64_t(gz) * 83492791ULL) ^
                                                 (uint64_t(s_idx + 1) * 0x517cc1b727220a95ULL);

                            struct Hyp { double score; Vec3d n; double d; };
                            Hyp top[3];
                            int n_top = 0;

                            for (int trial = 0; trial < 128; ++trial) {
                                const size_t i = splitmix64(rng_state) % use_n;
                                const size_t j = splitmix64(rng_state) % use_n;
                                const size_t k = splitmix64(rng_state) % use_n;
                                if (i == j || j == k || i == k) continue;
                                const Vec3d cr = cross3(P[j] - P[i], P[k] - P[i]);
                                const double a2 = dot3(cr, cr);
                                if (a2 < min_area2) continue;
                                Vec3d pn = (1.0 / std::sqrt(a2)) * cr;
                                if (dot3(pn, V[i]) < 0.0) pn = (-1.0) * pn;
                                if (dot3(pn, V[i]) < 0.15 || dot3(pn, V[j]) < 0.15 || dot3(pn, V[k]) < 0.15)
                                    continue;
                                const double pd = -dot3(pn, P[i]);
                                if (std::abs(dot3(pn, q) + pd) > 0.35 * R_s) continue;

                                double in_score = 0., behind_w = 0.;
                                for (size_t m = 0; m < use_n; ++m) {
                                    if (dot3(pn, V[m]) <= 0.15) continue;
                                    const double e = dot3(pn, P[m]) + pd;
                                    const double u2 = e * e * inv_tau2;
                                    if (u2 < 1.0) {
                                        const double t = 1.0 - u2;
                                        in_score += W[m] * t * t;
                                    } else if (e < -2.5 * tau) {
                                        behind_w += W[m];
                                    }
                                }
                                const double score = in_score - 1.5 * behind_w;
                                if (score < 8.0) continue;

                                bool replaced = false;
                                for (int h = 0; h < n_top; ++h) {
                                    const double dn = dot3(pn, top[h].n);
                                    const double sgn = dn >= 0.0 ? 1.0 : -1.0;
                                    if (std::abs(dn) > 0.85 && std::abs(pd - top[h].d * sgn) < 2.0 * tau) {
                                        if (score > top[h].score) top[h] = {score, pn, pd};
                                        replaced = true;
                                        break;
                                    }
                                }
                                if (!replaced) {
                                    if (n_top < 3) {
                                        top[n_top++] = {score, pn, pd};
                                    } else {
                                        int worst = 0;
                                        for (int h = 1; h < 3; ++h)
                                            if (top[h].score < top[worst].score) worst = h;
                                        if (score > top[worst].score) top[worst] = {score, pn, pd};
                                    }
                                }
                            }
                            std::sort(top, top + n_top, [](const Hyp& a, const Hyp& b) { return a.score > b.score; });

                            E.resize(use_n); VD.resize(use_n); Inlier.resize(use_n);
                            U1.resize(use_n); U2.resize(use_n);

                            for (int h = 0; h < n_top && !found; ++h) {
                                Vec3d pn = top[h].n;
                                double pd = top[h].d;
                                bool irls_ok = true;
                                for (int it = 0; it < 3; ++it) {
                                    double ws = 0.;
                                    Vec3d pbar{}, vbar{};
                                    int cnt = 0;
                                    for (size_t m = 0; m < use_n; ++m) {
                                        const double vd = dot3(pn, V[m]);
                                        const double e = dot3(pn, P[m]) + pd;
                                        const double u2 = e * e * inv_tau2;
                                        if (vd > 0.15 && u2 < 1.0) {
                                            const double t = 1.0 - u2;
                                            const double wt = W[m] * t * t;
                                            ws += wt;
                                            pbar = pbar + wt * P[m];
                                            vbar = vbar + wt * V[m];
                                            ++cnt;
                                        }
                                    }
                                    if (cnt < 12 || ws < 8.0) { irls_ok = false; break; }
                                    pbar = (1.0 / ws) * pbar;
                                    double c00 = 0., c01 = 0., c02 = 0., c11 = 0., c12 = 0., c22 = 0.;
                                    for (size_t m = 0; m < use_n; ++m) {
                                        const double vd = dot3(pn, V[m]);
                                        const double e = dot3(pn, P[m]) + pd;
                                        const double u2 = e * e * inv_tau2;
                                        if (vd > 0.15 && u2 < 1.0) {
                                            const double t = 1.0 - u2;
                                            const double wt = W[m] * t * t;
                                            const Vec3d dp = P[m] - pbar;
                                            c00 += wt * dp.x * dp.x;
                                            c01 += wt * dp.x * dp.y;
                                            c02 += wt * dp.x * dp.z;
                                            c11 += wt * dp.y * dp.y;
                                            c12 += wt * dp.y * dp.z;
                                            c22 += wt * dp.z * dp.z;
                                        }
                                    }
                                    pn = smallest_eigenvector_3x3(c00 / ws, c01 / ws, c02 / ws,
                                                                  c11 / ws, c12 / ws, c22 / ws);
                                    if (dot3(pn, vbar) < 0.0) pn = (-1.0) * pn;
                                    pd = -dot3(pn, pbar);
                                }
                                if (!irls_ok) continue;

                                double w_in = 0., w_in_sq = 0., mean_vis = 0., e2_sum = 0.;
                                Vec3d pbar{};
                                int n_in = 0;
                                for (size_t m = 0; m < use_n; ++m) {
                                    E[m] = dot3(pn, P[m]) + pd;
                                    VD[m] = dot3(pn, V[m]);
                                    const bool ok = (std::abs(E[m]) <= tau) && (VD[m] > 0.15);
                                    Inlier[m] = ok ? 1 : 0;
                                    if (ok) {
                                        w_in += W[m];
                                        w_in_sq += W[m] * W[m];
                                        mean_vis += W[m] * VD[m];
                                        e2_sum += W[m] * E[m] * E[m];
                                        pbar = pbar + W[m] * P[m];
                                        ++n_in;
                                    }
                                }
                                if (n_in < 12 || w_in < 10.0) continue;
                                const double n_eff = (w_in * w_in) / (w_in_sq + 1e-12);
                                if (n_eff < 10.0) continue;
                                if (mean_vis / w_in < 0.25) continue;
                                const double s_perp = std::sqrt(e2_sum / w_in);
                                if (s_perp > 0.025 * R_s) continue;
                                pbar = (1.0 / w_in) * pbar;

                                // Tangent basis (t1, t2) and 2D support covariance
                                const Vec3d ref = (std::abs(pn.x) < 0.9) ? Vec3d{1., 0., 0.} : Vec3d{0., 1., 0.};
                                Vec3d t1 = cross3(pn, ref);
                                t1 = (1.0 / norm3(t1)) * t1;
                                const Vec3d t2 = cross3(pn, t1);
                                double s11 = 0., s12 = 0., s22 = 0.;
                                for (size_t m = 0; m < use_n; ++m) {
                                    const Vec3d dp = P[m] - pbar;
                                    U1[m] = dot3(dp, t1);
                                    U2[m] = dot3(dp, t2);
                                    if (Inlier[m]) {
                                        s11 += W[m] * U1[m] * U1[m];
                                        s12 += W[m] * U1[m] * U2[m];
                                        s22 += W[m] * U2[m] * U2[m];
                                    }
                                }
                                s11 /= w_in; s12 /= w_in; s22 /= w_in;
                                const double tr = s11 + s22;
                                const double diff_s = s11 - s22;
                                const double disc = std::sqrt(diff_s * diff_s + 4.0 * s12 * s12);
                                const double lam1 = std::max(0.0, 0.5 * (tr + disc));
                                const double lam2 = std::max(0.0, 0.5 * (tr - disc));
                                const double std1 = std::sqrt(lam1), std2 = std::sqrt(lam2);
                                const double iso = std2 / (std1 + 1e-9);
                                const double flat_ratio = s_perp / (std2 + 1e-9);
                                if (std2 < 0.16 * R_s || iso < 0.25 || flat_ratio > 0.12) continue;

                                // Inverse 2x2 covariance for Mahalanobis checks
                                const double det = s11 * s22 - s12 * s12;
                                if (!(det > 1e-14)) continue;
                                const double inv11 = s22 / det, inv12 = -s12 / det, inv22 = s11 / det;

                                // Opaque behind-plane check inside the 2D footprint
                                double behind_w = 0.;
                                for (size_t m = 0; m < use_n; ++m) {
                                    if (E[m] < -2.5 * tau && VD[m] > 0.20) {
                                        const double m2 = inv11 * U1[m] * U1[m] + 2.0 * inv12 * U1[m] * U2[m] + inv22 * U2[m] * U2[m];
                                        if (m2 <= 2.25) behind_w += W[m];
                                    }
                                }
                                if (behind_w > 0.15 * w_in && behind_w >= 4.0) continue;

                                // Reject planes that slice behind training cameras inside the footprint
                                bool cam_behind = false;
                                for (const auto& cam_p : check_cams) {
                                    const double ec = dot3(pn, cam_p) + pd;
                                    if (ec < -2.0 * tau && ec > -R_s) {
                                        const Vec3d dc = cam_p - pbar;
                                        const double cu1 = dot3(dc, t1), cu2 = dot3(dc, t2);
                                        const double m2c = inv11 * cu1 * cu1 + 2.0 * inv12 * cu1 * cu2 + inv22 * cu2 * cu2;
                                        if (m2c <= 2.25) { cam_behind = true; break; }
                                    }
                                }
                                if (cam_behind) continue;

                                // Extrapolation & angular enclosure check around u_q
                                const Vec3d dq = q - pbar;
                                const double uq1 = dot3(dq, t1), uq2 = dot3(dq, t2);
                                const double m_q = std::sqrt(std::max(0.0, inv11 * uq1 * uq1 + 2.0 * inv12 * uq1 * uq2 + inv22 * uq2 * uq2));
                                if (m_q > 1.65) continue;

                                double min_d2_2d = 1e30;
                                Angles.clear();
                                for (size_t m = 0; m < use_n; ++m) {
                                    if (!Inlier[m]) continue;
                                    const double du1 = U1[m] - uq1, du2 = U2[m] - uq2;
                                    const double d2_2 = du1 * du1 + du2 * du2;
                                    if (d2_2 < min_d2_2d) min_d2_2d = d2_2;
                                    Angles.push_back(std::atan2(du2, du1));
                                }
                                const double d_in2d = std::sqrt(min_d2_2d);
                                std::sort(Angles.begin(), Angles.end());
                                double max_gap = 0.;
                                for (size_t a = 0; a + 1 < Angles.size(); ++a)
                                    max_gap = std::max(max_gap, Angles[a + 1] - Angles[a]);
                                max_gap = std::max(max_gap, (Angles[0] + 6.283185307179586) - Angles.back());
                                const double max_gap_deg = max_gap * 57.29577951308232;
                                if (d_in2d > 0.20 * R_s && max_gap_deg > 195.0) continue;

                                // Gap-proportional normal band (never drag a recessed surface forward across an untracked gap)
                                const double r_q = dot3(pn, q) + pd;
                                const double max_band = std::min(0.35 * R_s, std::max(0.35 * radii[0], 0.85 * d_in2d));
                                const double min_neg = (d_in2d <= 0.20 * R_s) ? (-0.35 * radii[0]) : (-0.15 * radii[0]);
                                if (r_q > max_band || r_q < min_neg) continue;

                                // Near-q 3D conflict & tangent-column depth-mode conflict
                                double near_in = 0., near_all = 0.;
                                int near_cnt = 0;
                                double col_out = 0., col_all = 0.;
                                int col_cnt = 0;
                                const double near_r2 = (0.35 * R_s) * (0.35 * R_s);
                                const double col_r2 = (0.30 * R_s) * (0.30 * R_s);
                                for (size_t m = 0; m < use_n; ++m) {
                                    if (D2[m] < near_r2) {
                                        ++near_cnt;
                                        near_all += W[m];
                                        if (Inlier[m]) near_in += W[m];
                                    }
                                    const double du1 = U1[m] - uq1, du2 = U2[m] - uq2;
                                    if (du1 * du1 + du2 * du2 < col_r2) {
                                        ++col_cnt;
                                        col_all += W[m];
                                        if (std::abs(E[m]) > 2.0 * tau) col_out += W[m];
                                    }
                                }
                                if (near_cnt >= 4 && near_in / (near_all + 1e-12) < 0.60) continue;
                                if (col_cnt >= 4 && col_out / (col_all + 1e-12) > 0.25 && col_out >= 3.0) continue;

                                const double r_iso = std::min(1.0, (iso - 0.25) / 0.25);
                                const double r_flat = std::min(1.0, (0.12 - flat_ratio) / 0.06);
                                const double r_ext = std::min(1.0, (1.65 - m_q) / 0.65);
                                const double r_gap = (d_in2d <= 0.20 * R_s) ? 1.0 : std::min(1.0, (195.0 - max_gap_deg) / 45.0);
                                const double r_cnt = std::min(1.0, (n_eff - 10.0) / 20.0);
                                const double r_beh = std::max(0.0, 1.0 - behind_w / (0.15 * w_in + 1e-9));
                                const double rel = std::max(0.0, r_iso * r_flat * r_ext * r_gap * r_cnt * r_beh);
                                if (rel < 0.05) continue;

                                const double sigma = std::sqrt(
                                    s_perp * s_perp * (1.0 + (d_in2d * d_in2d) / (lam2 + 1e-9)) +
                                    (0.004 * R_s) * (0.004 * R_s));
                                best = {pn, pd, rel, sigma, max_band, d_in2d, s_idx};
                                found = true;
                            }
                        }
                    }
                    if (!found && n_core >= 10) break; // dense non-planar local core; never escalate
                }

                if (found) {
                    const size_t off = 4 * size_t((gx * n + gy) * n + gz);
                    plane_ptr[off + 0] = float(best.n.x);
                    plane_ptr[off + 1] = float(best.n.y);
                    plane_ptr[off + 2] = float(best.n.z);
                    plane_ptr[off + 3] = float(best.d);
                    meta_ptr[off + 0] = float(best.rel);
                    meta_ptr[off + 1] = float(best.sigma);
                    meta_ptr[off + 2] = float(best.band);
                    meta_ptr[off + 3] = float(best.d2d);
                    count_scale[best.scale_idx].fetch_add(1, std::memory_order_relaxed);
                }
            }
        });

        sheet_plane_ = host_plane.cuda();
        sheet_meta_ = host_meta.cuda();
        sheet_stats_ = Tensor::zeros({sizeof(serv::SheetStats)}, core::Device::CUDA, core::DataType::UInt8);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        LOG_INFO("SERV sheet {}, bend {}, gap_only {}, {} trust -> {} decimated landmarks, r_med {:.3f}, "
                 "anchored voxels {}/{}/{} (fine/med/coarse) of {}, build {:.2f}s",
                 sheet_, sheet_bend_, sheet_gap_only_ ? 1 : 0, n_trust, dec_w.size(), r_med,
                 count_scale[0].load(), count_scale[1].load(), count_scale[2].load(),
                 n * n * n, elapsed);
    }

    void Serv::initialize(const Params& p) {
        using namespace core;
        params_ = p;
        initial_ = static_cast<int>(model_.size());
        if (p.gut || p.sh_degree != 1 || model_.max_sh_coeffs_rest() != 3 ||
             p.mip_filter || p.color_variance_weight > 0 ||
            !p.headless || p.crop_to_cropbox || initial_ <= 0 || p.max_cap < initial_)
            throw std::runtime_error("SERV needs a headless FastGS run (no --gut), SH1, no crop, mip or color variance, and a positive cap covering the seed cloud");
        sh_value::ensure_shN_fp32_for_mutation(model_);
        model_.set_active_sh_degree(1);
        if (model_.shN().dtype() != DataType::Float32)
            throw std::runtime_error("SERV requires FP32 SH storage");
        model_._densification_info = {};
        model_._max_screen_share = {};
        state_ = Tensor::zeros({size_t(initial_), state_cols}, Device::CUDA);
        probe_ = Tensor::zeros({size_t(initial_), probe_cols}, Device::CUDA);
        cap_ = std::max(initial_, int(std::min(1.f, option("SERV_FRACTION", .82f)) * p.max_cap));
        period_ = std::clamp(int(p.iterations / 45), 10, 80);
        const float grow_frac = std::clamp(option("SERV_GROW_FRAC", 4.f / 7.f), 0.1f, 0.95f);
        grow_ = std::max(1, int(p.iterations * grow_frac));
        stop_ = std::max(grow_, int(p.iterations * 11 / 14));
        grow_power_ = std::clamp(option("SERV_GROW_POWER", 1.5f), 0.25f, 3.f);
        initialize_losses();
        witness_ = option("SERV_WITNESS", 0.f);
        mist_ = option("SERV_MIST", 0.f);
        if (witness_ > 0.f || mist_ > 0.f) {
            if (option("SERV_TRANSPORT", 0.f) > 0.f)
                throw std::runtime_error("SERV photo evidence and transport need separate backward maps");
            LOG_INFO("SERV photo evidence {}, mist {}, freeze {}", witness_, mist_, stop_);
        }
        base_.rho = std::min(.999f, option("SERV_RHO", .88f));
        base_.rho2 = std::min(.9995f, option("SERV_RHO2", 0.f));
        if (base_.rho2 > base_.rho)
            LOG_INFO("SERV two-timescale vote rho2 {}", base_.rho2);
        // Scale the default radii to keep cumulative random travel bounded.
        // An explicit per-block override is already in per-observation units.
        const float step_scale = option("SERV_STEP_SCALE", 1.f);
        const float pace = std::sqrt(7000.f / std::max(7000.f, float(p.iterations))) * step_scale;
        motion_decay_ = option("SERV_MOTION_DECAY", 3.5f);
        cool_drop_ = std::clamp(option("SERV_COOL_DROP", .88f), 0.f, .99f);
        if (step_scale != 1.f || motion_decay_ != 3.5f || cool_drop_ != .88f)
            LOG_INFO("SERV schedule step_scale {}, motion_decay {}, cool_drop {}",
                     step_scale, motion_decay_, cool_drop_);
        base_.margin = option("SERV_MARGIN", 0.f);
        base_.spill = option("SERV_SPILL", 0.f);
        base_.spectrum = option("SERV_SPECTRUM", 0.f);
        base_.filament = option("SERV_FILAMENT", 0.f);
        base_.gleam = option("SERV_GLEAM", 0.f);
        if (base_.gleam > 0.f || base_.filament > 0.f)
            LOG_INFO("SERV filament {}, gleam {}", base_.filament, base_.gleam);
        base_.opacity_tax = option("SERV_OPACITY_TAX", 0.f);
        if (base_.opacity_tax >= 1.f)
            throw std::runtime_error("SERV_OPACITY_TAX must be in [0, 1)");
        base_.opacity_tax_floor = option("SERV_OPACITY_TAX_FLOOR", 0.f);
        if (base_.opacity_tax_floor >= 1.f)
            throw std::runtime_error("SERV_OPACITY_TAX_FLOOR must be in [0, 1)");
        if (base_.opacity_tax > 0.f)
            LOG_INFO("SERV opacity tax {} (floor {})", base_.opacity_tax, base_.opacity_tax_floor);
        base_.cloud_push = option("SERV_CLOUD_PUSH", 0.f);
        base_.cloud_spill = option("SERV_CLOUD_SPILL", 0.f);
        if (base_.cloud_push > 0.f || base_.cloud_spill > 0.f)
            LOG_INFO("SERV cloud collapse push {}, spill {}", base_.cloud_push, base_.cloud_spill);
        base_.max_screen_share = option("SERV_SCREEN_SHARE", 0.f);
        if (base_.max_screen_share >= 1.f)
            throw std::runtime_error("SERV_SCREEN_SHARE must be in [0, 1)");
        base_.screen_share_penalty = option("SERV_SCREEN_PENALTY", base_.max_screen_share > 0.f ? 2.f : 0.f);
        if (base_.max_screen_share > 0.f)
            LOG_INFO("SERV screen share cap {}, penalty {}", base_.max_screen_share, base_.screen_share_penalty);
        base_.flat = option("SERV_FLAT", 0.f);
        if (base_.flat > 0.f)
            LOG_INFO("SERV large-splat minor-axis flattening {}", base_.flat);
        base_.motion = option("SERV_MOVE", .078f * pace);
        base_.stretch = option("SERV_SCALE", .039f * pace);
        base_.spin = option("SERV_SPIN", .027f * pace);
        base_.alpha = option("SERV_ALPHA", .075f * pace);
        base_.color = option("SERV_DC", .043f * pace);
        base_.sh = option("SERV_SH", .0075f * pace);
        base_.contraction = option("SERV_DEPTH", .0015f);
        base_.floor = option("SERV_FLOOR", .002f);
        base_.centered = std::min(1.f, option("SERV_CENTER", 1.f));
        const float ang_opt = option("SERV_ANGULAR", 0.f);
        if (ang_opt != 0.f && ang_opt != 1.f && ang_opt != 2.f)
            throw std::runtime_error("SERV_ANGULAR must be 0, 1, or 2");
        angular_mode_ = static_cast<int>(ang_opt);
        angular_q_ = {};
        angular_stats_ = {};
        angular_stats_pending_iter_ = 0;
        angular_logged_iter_ = 0;
        if (angular_mode_ > 0) {
            if (base_.centered <= 0.f)
                throw std::runtime_error("SERV_ANGULAR requires SERV_CENTER > 0");
            angular_q_ = Tensor::zeros({size_t(initial_), size_t(6)}, Device::CUDA);
            angular_stats_ = Tensor::zeros({sizeof(serv::AngularStats)}, Device::CUDA, DataType::UInt8);
            LOG_INFO("SERV angular filter mode {} enabled (24 B/row persistent, 0 B when off)", angular_mode_);
        }
        base_.log_aspect = std::log(std::max(1.f, option("SERV_ASPECT", 16.f)));
        base_.shrink = option("SERV_SHRINK", 0.f);
        base_.scene = std::max(model_.get_scene_scale(), 1.e-6f);
        initialize_clearance();
        initialize_sheet();
        envelope_ = std::min(1.f, option("SERV_ENVELOPE", 0.f));
        support_ = {};
        local_fraction_ = std::min(envelope_, option("SERV_LOCAL_WIDTH", 0.f));
        if (local_fraction_ > 0.f) {
            constexpr size_t count = 128*128*128;
            const char* path = std::getenv("SERV_EDGES");
            if (!path || !*path) throw std::runtime_error("Local width needs SERV_EDGES");
            std::ifstream f(std::filesystem::path(path)/"support.bin", std::ios::binary);
            auto cpu = Tensor::empty({count}, Device::CPU, DataType::UInt8);
            if (!f.read(reinterpret_cast<char*>(lattice_), sizeof(lattice_)) ||
                !f.read(reinterpret_cast<char*>(cpu.ptr<uint8_t>()), count) ||
                f.peek() != std::char_traits<char>::eof() || !(lattice_[3] > 0.f))
                throw std::runtime_error("Invalid SERV width lattice");
            for (float x : lattice_)
                if (!std::isfinite(x)) throw std::runtime_error("Nonfinite lattice transform");
            support_ = cpu.cuda();
            LOG_INFO("SERV local width {}, lattice spacing {}", local_fraction_, lattice_[3]);
        }
        if (envelope_ > 0.f) {
            // A robust, fixed origin. Do not let growth shift the constraint.
            const auto host = model_.means().cpu().contiguous();
            std::vector<float> values(initial_);
            for (int k = 0; k < 3; ++k) {
                for (int row = 0; row < initial_; ++row)
                    values[row] = host.ptr<float>()[3 * row + k];
                const auto mid = values.begin() + initial_ / 2;
                std::nth_element(values.begin(), mid, values.end());
                origin_[k] = *mid;
            }
            LOG_INFO("SERV width envelope {}, center ({}, {}, {})", envelope_,
                     origin_[0], origin_[1], origin_[2]);
        }
        explore_ = option("SERV_EXPLORE", .125f);
        carry_ = option("SERV_CARRY", 0.f);
        view_mean_ = option("SERV_VIEW_MEAN", 0.f);
        sample_split_ = option("SERV_SAMPLE_SPLIT", 0.f);
        if (sample_split_ < 0.f || sample_split_ > 1.f) throw std::runtime_error("SERV_SAMPLE_SPLIT must be in [0,1]");
        if (sample_split_ > 0.f) LOG_INFO("SERV sampled splits: share {}", sample_split_);
        rare_explore_ = option("SERV_RARE_EXPLORE", 0.f);
        if (rare_explore_ < 0.f || rare_explore_ > 4.f) throw std::runtime_error("SERV_RARE_EXPLORE must be in [0,4]");
        if (rare_explore_ > 0.f) LOG_INFO("SERV rare-view exploration: {}", rare_explore_);
        depth_split_ = option("SERV_DEPTH_SPLIT", 0.f);
        if (depth_split_ < 0.f || depth_split_ > 1.f || (depth_split_ > 0.f && sample_split_ <= 0.f))
            throw std::runtime_error("SERV_DEPTH_SPLIT must be in [0,1] and needs SERV_SAMPLE_SPLIT");
        if (depth_split_ > 0.f) LOG_INFO("SERV depth-explore child: {} of eye distance", depth_split_);
        if (carry_ < 0.f || carry_ >= 1.f || view_mean_ < 0.f || view_mean_ > 2.f)
            throw std::runtime_error("SERV_CARRY must be in [0,1) and SERV_VIEW_MEAN in [0,2]");
        if (carry_ > 0.f || view_mean_ > 0.f)
            LOG_INFO("SERV rare-view growth: carry {}, view mean {}", carry_, view_mean_);
        tint_ = option("SERV_TINT", .035f);
        peak_ = option("SERV_PEAK", .012f);
        extent_ = option("SERV_EXTENT", 2.f);
        texture_split_ = option("SERV_TEXTURE_SPLIT", 0.f);
        if (texture_split_ > 0.f)
            LOG_INFO("SERV texture split weight {}", texture_split_);
        unsigned_work_ = option("SERV_UNSIGNED", 0.f) > 0;
        popspa_guard_ = option("SERV_POPSPA_GUARD", 0.f) > 0.f;
        if (popspa_guard_)
            LOG_INFO("SERV POPSpa guard enabled (envelope {}, clearance {}, angle {}, filament {})",
                     envelope_, clearance_, angular_width_, base_.filament);
        popspa_recover_op_scale_ = option("SERV_POPSPA_RECOVER_OP_SCALE", 1.f);
        popspa_clearance_ = option("SERV_POPSPA_CLEARANCE", 0.f);
        if (popspa_clearance_ < 0.f || popspa_clearance_ > 16.f)
            throw std::runtime_error("SERV_POPSPA_CLEARANCE must be in [0,16]");
        popspa_fade_ = option("SERV_POPSPA_FADE", 1.f);
        popspa_clear_alpha_ = std::clamp(option("SERV_POPSPA_CLEAR_ALPHA", 1.f), .01f, 1.f);
        if (popspa_fade_ < 0.f || popspa_fade_ > 10.f) throw std::runtime_error("SERV_POPSPA_FADE must be in [0,10]");
        if (popspa_clearance_ > 0.f) LOG_INFO("SERV clearance kept during POPSpa: weight {}, fade x{}", popspa_clearance_, popspa_fade_);
        if (popspa_recover_op_scale_ != 1.f)
            LOG_INFO("SERV POPSpa recover opacity LR scale {}", popspa_recover_op_scale_);
        if (grow_power_ != 1.5f)
            LOG_INFO("SERV growth power {}", grow_power_);
        LOG_INFO("SERV: {} seeds, scene scale {}, budget {}, period {}, growth end {}, freeze {}, rho {}",
                 initial_, base_.scene, cap_, period_, grow_, stop_, base_.rho);
        transport21_ = {};
        if (option("SERV_TRANSPORT21", 0.f) == 1.f) {
            if (sample_split_ > 0.f)
                throw std::runtime_error("SERV_TRANSPORT21 requires deterministic paired births");
            const auto stream21 = core::getCurrentCUDAStream();
            transport21_ = Tensor::empty({size_t(initial_), size_t(1)}, Device::CUDA);
            transport21_.set_stream(stream21);
            model_.scaling_raw().sync_to_stream(stream21);
            serv::init_transport21(pointers(model_), transport21_.ptr<float>(), 0, initial_, stream21);
            LOG_INFO("SERV transport21: inherited displacement enabled for {} seeds", initial_);
        }
        trace_open();
    }

    void ServLosses::initialize_losses() {
        using namespace core;
        chart_ = option("SERV_CHART", .25f);
        chart_loss_ = Tensor::zeros({1}, Device::CUDA);
        tracks_ = option("SERV_TRACK", .32f);
        edge_depth_ = option("SERV_EDGE_DEPTH", 0.f);
        edge_depth_sigma_ = option("SERV_EDGE_DEPTH_SIGMA", .04f);
        edge_depth_pop_ = option("SERV_EDGE_DEPTH_POP", 1.f);
        edge_depth_alpha_ = option("SERV_EDGE_DEPTH_ALPHA", 1.f);
        edge_depth_main_ = option("SERV_EDGE_DEPTH_MAIN", 1.f);
        edge_wide_ = option("SERV_EDGE_DEPTH_WIDE", 0.f);
        edge_wide_stride_ = int(option("SERV_EDGE_DEPTH_WIDE_STRIDE", 8.f));
        // Opt-in: a 1-2 px photo edge (glass rim) can sit between the stride/4 samples and be smoothed over.
        edge_dense_ = option("SERV_EDGE_DEPTH_DENSE", 0.f) > 0.f;
        if (edge_dense_) LOG_INFO("SERV flatness prior checks every pixel of its span");
        if (edge_wide_ < 0.f || edge_wide_stride_ < 1 || edge_wide_stride_ > 64)
            throw std::runtime_error("SERV_EDGE_DEPTH_WIDE needs weight >= 0 and stride in 1..64");
        if (edge_wide_ > 0.f)
            LOG_INFO("SERV wide flatness prior {}, stride {} px", edge_wide_, edge_wide_stride_);
        if (edge_depth_ < 0.f || !(edge_depth_sigma_ > 0.f) || edge_depth_pop_ < 0.f)
            throw std::runtime_error("SERV_EDGE_DEPTH needs weight >= 0, sigma > 0, POPSpa scale >= 0");
        if (edge_depth_ > 0.f)
            LOG_INFO("SERV edge-aware depth prior {}, photo sigma {}, POPSpa scale {}, alpha path {}",
                     edge_depth_, edge_depth_sigma_, edge_depth_pop_, edge_depth_alpha_);
        front_ = option("SERV_FRONT", 0.f);
        front_band_ = option("SERV_FRONT_BAND", .025f);
        front_tau_ = option("SERV_FRONT_TAU", .06f);
        front_pop_ = option("SERV_FRONT_POP", 1.f);
        front_main_ = option("SERV_FRONT_MAIN", 1.f);
        front_max_gap_ = option("SERV_FRONT_MAX_GAP", 0.f);
        if (front_max_gap_ < 0.f) throw std::runtime_error("SERV_FRONT_MAX_GAP must be >= 0");
        if (front_ < 0.f || !(front_band_ > 0.f) || !(front_tau_ > 0.f) || front_pop_ < 0.f || front_main_ < 0.f)
            throw std::runtime_error("SERV_FRONT needs weight >= 0, band > 0, tau > 0, POPSpa scale >= 0");
        if (front_ > 0.f)
            LOG_INFO("SERV front redundancy cost {}, relative gap band {}, colour tau {}, POPSpa scale {}",
                     front_, front_band_, front_tau_, front_pop_);
        compact_ = option("SERV_COMPACT", 0.f);
        // These need hooks inside the blend kernels that only the development renderer has.
        if (front_ > 0.f || compact_ > 0.f || option("SERV_CLOUD_PUSH", 0.f) > 0.f || option("SERV_CLOUD_SPILL", 0.f) > 0.f)
            throw std::runtime_error("SERV_FRONT, SERV_COMPACT and SERV_CLOUD_* are not available in this build");
        compact_tau_ = option("SERV_COMPACT_TAU", .1f);
        compact_pop_ = option("SERV_COMPACT_POP", 1.f);
        compact_main_ = option("SERV_COMPACT_MAIN", 1.f);
        if (compact_ < 0.f || !(compact_tau_ > 0.f) || compact_pop_ < 0.f || compact_main_ < 0.f)
            throw std::runtime_error("SERV_COMPACT needs weight >= 0, tau > 0 and scales >= 0");
        if (compact_ > 0.f)
            LOG_INFO("SERV one-surface cost {}, colour tau {}, main scale {}, POPSpa scale {}",
                     compact_, compact_tau_, compact_main_, compact_pop_);
        popspa_tracks_ = option("SERV_POPSPA_TRACKS", 0.f);
        if (popspa_tracks_ > 0.f)
            LOG_INFO("SERV POPSpa depth tracks enabled (scale {})", popspa_tracks_);
        sigma_ = std::clamp(option("SERV_SIGMA", 3.5f), .25f, 4.f);
        observations_.clear();
        edges_.clear();
        transport_ = option("SERV_TRANSPORT", 0.f) > 0.f;
        edge_gain_ = option("SERV_EDGE_GAIN", 0.f);
        if (edge_gain_ > 0.f) {
            const auto* path = std::getenv("SERV_EDGES");
            if (!path || !std::filesystem::is_directory(path))
                throw std::runtime_error("Set SERV_EDGES to a training observation directory");
            edge_dir_ = path;
            LOG_INFO("SERV paired edge gain {}, observations {}", edge_gain_, edge_dir_);
        }
        track_loss_ = Tensor::zeros({1}, Device::CUDA);
    }

    ServLosses::Tensor ServLosses::chart(const Tensor& render, const Tensor& target, Tensor& grad) {
        const auto stream = grad.stream();
        if (target.ndim() != 3 || target.shape()[0] != 3 || target.numel() != grad.numel() ||
            !target.is_contiguous() || !render.is_contiguous() || !grad.is_contiguous() ||
            target.device() != core::Device::CUDA ||
            (target.dtype() != core::DataType::UInt8 && target.dtype() != core::DataType::Float32))
            throw std::runtime_error("SERV expects contiguous CHW CUDA image targets");
        target.sync_to_stream(stream);
        render.sync_to_stream(stream);
        chart_loss_.set_stream(stream);
        chart_loss_.zero_();
        serv::chart_gradient(render.ptr<float>(), target.data_ptr(), target.dtype()==core::DataType::UInt8,
                              grad.ptr<float>(), chart_loss_.ptr<float>(), int(target.shape()[2]),
                              int(target.shape()[1]), chart_, stream);
        return chart_loss_;
    }

    ServLosses::Tensor ServLosses::add_tracks(const core::Camera& cam, const FastRasterizeContext& ctx,
                                    Tensor& gd, Tensor& ga, float weight_scale,
                                    const Tensor* photo, bool popspa) {
        const auto stream = ctx.depth.stream();
        track_loss_.set_stream(stream);
        track_loss_.zero_();
        range_target_ = {};
        if (cam.camera_width() <= 0 || cam.camera_height() <= 0)
            return track_loss_;
        if (edge_gain_ > 0.f) {
            auto [e, fresh] = edges_.try_emplace(&cam);
            if (fresh) {
                const auto name = std::filesystem::path(cam.image_name()).filename().string();
                const auto file = std::filesystem::path(edge_dir_) / (name + ".rays");
                std::ifstream input(file, std::ios::binary | std::ios::ate);
                if (!input) throw std::runtime_error("Missing SERV observations " + file.string());
                const std::streamoff bytes = input.tellg();
                if (bytes < 0 || bytes % 20 || bytes > 20LL*ctx.width*ctx.height)
                    throw std::runtime_error("Invalid SERV ray file " + file.string());
                if (bytes) {
                    auto host = Tensor::empty({size_t(bytes/20), size_t(5)}, core::Device::CPU);
                    input.seekg(0);
                    if (!input.read(reinterpret_cast<char*>(host.ptr<float>()), bytes))
                        throw std::runtime_error("Short SERV ray file " + file.string());
                    e->second = host.cuda();
                    LOG_INFO("SERV paired edges {} rays in {}", bytes/20, name);
                }
            }
            auto& rays = e->second;
            if (rays.is_valid() && rays.numel()) {
                rays.sync_to_stream(stream);
                const int n = int(rays.shape()[0]);
                // The weight of a tiny patch should vanish with its area.
                const float gain = edge_gain_ * (16.f*n)/(ctx.width*ctx.height);
                if (transport_) {
                    range_target_ = Tensor::zeros({size_t(ctx.height), size_t(ctx.width)}, core::Device::CUDA);
                    range_target_.sync_to_stream(stream);
                    range_target_.set_stream(stream);
                }
                serv::track_gradient({rays.ptr<float>(), ctx.w2c_ptr, ctx.depth.ptr<float>(), ctx.alpha.ptr<float>(),
                                       gd.ptr<float>(), ga.ptr<float>(), track_loss_.ptr<float>(), n, ctx.width, ctx.height,
                                       float(ctx.width)/cam.camera_width(), float(ctx.height)/cam.camera_height(),
                                       gain, 2.f, cam.camera_model_type()!=core::CameraModelType::PINHOLE,
                                       transport_ ? range_target_.ptr<float>() : nullptr}, stream);
            }
        }
        const float edge_scale = popspa ? edge_depth_pop_ : edge_depth_main_;
        const float edge_weight = edge_depth_ * edge_scale, wide_weight = edge_wide_ * edge_scale;
        if ((edge_weight > 0.f || wide_weight > 0.f) && photo && photo->is_valid() && ctx.alpha.is_valid()) {
            const auto& im = *photo;
            const bool bytes = im.dtype() == core::DataType::UInt8;
            const bool chw = im.ndim() == 3 && im.shape()[0] == 3 && int(im.shape()[1]) == ctx.height &&
                             int(im.shape()[2]) == ctx.width;
            const bool hwc = im.ndim() == 3 && im.shape()[2] == 3 && int(im.shape()[0]) == ctx.height &&
                             int(im.shape()[1]) == ctx.width;
            if (!(chw || hwc) || !im.is_contiguous() || (!bytes && im.dtype() != core::DataType::Float32) ||
                im.device() != core::Device::CUDA)
                throw std::runtime_error("SERV_EDGE_DEPTH needs a contiguous CUDA photo at render size");
            im.sync_to_stream(stream);
            for (const auto [weight, stride] : {std::pair{edge_weight, 1}, std::pair{wide_weight, edge_wide_stride_}}) {
                if (weight <= 0.f) continue;
                serv::EdgeDepth v{ctx.depth.ptr<float>(), ctx.alpha.ptr<float>(), im.data_ptr(), bytes, hwc && !chw,
                                   gd.ptr<float>(), ga.ptr<float>(), track_loss_.ptr<float>(),
                                   ctx.width, ctx.height,
                                   weight / float(ctx.width * ctx.height), edge_depth_sigma_, edge_depth_alpha_};
                v.stride = stride;
                v.dense = edge_dense_;
                serv::edge_depth_gradient(v, stream);
            }
        }
        if (!cam.sfm_observation_count() || tracks_ == 0.f)
            return track_loss_;
        auto it = observations_.find(&cam);
        if (it == observations_.end()) {
            const auto& observations = cam.sfm_observations();
            if (observations.empty()) return track_loss_;
            static_assert(sizeof(core::Camera::SfmObservation) == 5*sizeof(float));
            auto host = Tensor::empty({observations.size(), size_t(5)}, core::Device::CPU);
            std::memcpy(host.ptr<float>(), observations.data(), host.numel()*sizeof(float));
            if (observations_.empty())
                LOG_INFO("SERV training tracks: first view {}, gain {}, sigma {} px", observations.size(), tracks_, sigma_);
            it = observations_.emplace(&cam, host.cuda()).first;
        }
        auto& data = it->second;
        data.sync_to_stream(stream);
        serv::track_gradient({data.ptr<float>(), ctx.w2c_ptr, ctx.depth.ptr<float>(), ctx.alpha.ptr<float>(),
                               gd.ptr<float>(), ga.ptr<float>(), track_loss_.ptr<float>(),
                               int(data.shape()[0]), ctx.width, ctx.height,
                               float(ctx.width)/cam.camera_width(), float(ctx.height)/cam.camera_height(),
                               tracks_ * weight_scale, sigma_, cam.camera_model_type()!=core::CameraModelType::PINHOLE}, stream);
        return track_loss_;
    }

    bool Serv::is_refining(int iter) const {
        return period_ > 0 && iter > 1 && iter <= stop_ && (iter % period_ == 0 || iter == stop_);
    }

    serv::Step Serv::bind(int iter, cudaStream_t stream) {
        auto s = base_;
        const float t = std::clamp(float(iter) / float(params_.iterations), 0.f, 1.f);
        const float cool = 1.f - cool_drop_ * std::max(0.f, (t - .5f) * 2.f);
        s.motion *= std::exp(-motion_decay_ * t);
        s.spin *= cool;
        s.stretch *= cool;
        s.color *= cool;
        s.sh *= cool;
        s.alpha *= cool;
        s.shrink *= cool;
        s.contraction *= std::min(1.f, 4.f*t) * cool;
        s.flat *= std::min(1.f, 4.f*t) * cool;
        s.spill *= std::clamp(4.f*t-.4f, 0.f, 1.f);
        s.cloud_push *= std::clamp((t - .18f) / .12f, 0.f, 1.f) * std::clamp((.58f - t) / .10f, 0.f, 1.f);
        s.cloud_spill *= std::clamp(4.f*t-.4f, 0.f, 1.f);
        s.opacity_tax *= std::clamp(4.f*t-.4f, 0.f, 1.f);
        state_.sync_to_stream(stream);
        probe_.sync_to_stream(stream);
        s.model = pointers(model_);
        s.state = reinterpret_cast<serv::State*>(state_.ptr<float>());
        s.probe = reinterpret_cast<serv::Probe*>(probe_.ptr<float>());
        state_.set_stream(stream);
        probe_.set_stream(stream);
        if (angular_mode_ > 0 && angular_q_.is_valid()) {
            angular_q_.sync_to_stream(stream);
            s.angular_q = angular_q_.ptr<float>();
            s.angular_mode = angular_mode_;
            angular_q_.set_stream(stream);
            if (angular_stats_.is_valid()) {
                angular_stats_.sync_to_stream(stream);
                s.angular_stats = reinterpret_cast<serv::AngularStats*>(angular_stats_.ptr<uint8_t>());
                angular_stats_.set_stream(stream);
                const bool sample_now = (iter == 160 || iter == 500 || iter == 1600 ||
                                         iter == 7000 || iter == (stop_ / 16) * 16 ||
                                         iter == int(params_.iterations));
                if (sample_now && angular_logged_iter_ != iter) {
                    s.angular_sample = 1;
                    angular_stats_pending_iter_ = iter;
                }
            }
        }
        return s;
    }

    void Serv::flush_angular_stats(cudaStream_t stream) {
        if (angular_mode_ <= 0 || !angular_stats_.is_valid() || angular_stats_pending_iter_ <= 0) return;
        angular_stats_.sync_to_stream(stream);
        angular_stats_.set_stream(stream);
        serv::AngularStats host{};
        LFS_CUDA_CHECK(cudaMemcpyAsync(&host, angular_stats_.ptr<uint8_t>(), sizeof(host),
                                       cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        const double act_pct = host.observed > 0 ? 100.0 * double(host.active) / double(host.observed) : 0.0;
        const float denom = host.sample_active > 0 ? float(host.sample_active) : 1.f;
        const float mean_f = host.sample_active > 0 ? host.sum_f / denom : 0.f;
        const float mean_tr = host.sample_active > 0 ? host.sum_tr / denom : 0.f;
        const float mean_rel = host.sample_active > 0 ? host.sum_rel_delta / denom : 0.f;
        const float pct05 = host.sample_active > 0 ? 100.f * float(host.sample_gt05) / denom : 0.f;
        const float pct10 = host.sample_active > 0 ? 100.f * float(host.sample_gt10) / denom : 0.f;
        if (angular_mode_ == 2) {
            const float eb_den = host.sample_nonzero_b > 0 ? float(host.sample_nonzero_b) : 1.f;
            const float es = host.sample_nonzero_b > 0 ? host.sum_e_strong / eb_den : 0.f;
            const float eb = host.sample_nonzero_b > 0 ? host.sum_e_boost / eb_den : 0.f;
            const float ep = host.sample_nonzero_b > 0 ? host.sum_e_suppress / eb_den : 0.f;
            LOG_INFO("SERV angular mode 2 iter {}: cum active {}/{} ({:.2f}%), fb[w={}, m={}, piv={}, nf={}], "
                     "sample[n={}, mean_f={:.4f}, mean_tr={:.4f}, mean_rel_db={:.4f}, gt5%={:.1f}%, gt10%={:.1f}%, "
                     "E(str/boo/sup)={:.3f}/{:.3f}/{:.3f}, max_gain={:.4f}]",
                     angular_stats_pending_iter_, host.active, host.observed, act_pct,
                     host.fb_small_w, host.fb_small_m, host.fb_pivot, host.fb_nonfinite,
                     host.sample_active, mean_f, mean_tr, mean_rel, pct05, pct10,
                     es, eb, ep, host.max_gain);
        } else {
            LOG_INFO("SERV angular mode {} iter {}: cum active {}/{} ({:.2f}%), fb[w={}, m={}, piv={}, nf={}], "
                     "sample[n={}, mean_f={:.4f}, mean_tr={:.4f}, mean_rel_db={:.4f}, gt5%={:.1f}%, gt10%={:.1f}%, max_gain={:.4f}]",
                     angular_mode_, angular_stats_pending_iter_, host.active, host.observed, act_pct,
                     host.fb_small_w, host.fb_small_m, host.fb_pivot, host.fb_nonfinite,
                     host.sample_active, mean_f, mean_tr, mean_rel, pct05, pct10, host.max_gain);
        }
        host.sample_active = host.sample_nonzero_b = host.sample_gt05 = host.sample_gt10 = 0;
        host.sum_f = host.sum_tr = host.sum_rel_delta = host.max_gain = 0.f;
        host.sum_e_strong = host.sum_e_boost = host.sum_e_suppress = 0.f;
        LFS_CUDA_CHECK(cudaMemcpyAsync(angular_stats_.ptr<uint8_t>(), &host, sizeof(host),
                                       cudaMemcpyHostToDevice, stream));
        angular_logged_iter_ = angular_stats_pending_iter_;
        angular_stats_pending_iter_ = 0;
    }

    void Serv::post_backward(int iter, RenderOutput&) {
        if (angular_stats_pending_iter_ > 0 && angular_stats_pending_iter_ < iter)
            flush_angular_stats(core::getCurrentCUDAStream());
        // The trainer calls this before the next forward pass.
        const auto snap20_env = [](const char* k) { const char* v = std::getenv(k); return v && std::string(v) == "1"; };
        const bool snap20 = trace_ && period_ > 0 && iter <= 11 * period_ &&
                            snap20_env("SERV_TRACE_RAYS") && snap20_env("SERV_TRACE_SPLITS");
        if (snap20 && iter == 1) trace_snapshot(iter, "initial20");
        const bool refine = is_refining(iter);
        if (trace_) trace_step(iter, false);
        if (snap20 && refine) trace_snapshot(iter, "before_split");
        if (refine) rebuild(iter, nullptr);
        const bool snap20_post = snap20 && refine && iter <= 10 * period_;
        if (snap20_post) trace_snapshot(iter, "after_split");
        if (trace_ && refine) trace_step(iter, true);
        // The FastGS hook runs before forward, including the very first view.
        // Newly emitted children also have to obey their new position's bound.
        if (snap20 && !refine && iter % 16 == 0) trace_snapshot(iter, "p20_start");
        project_width(iter, core::getCurrentCUDAStream());
        if (snap20 && !refine && iter % 16 == 0) trace_snapshot(iter, "p20_end");
        if (snap20_post) trace_snapshot(iter, "after_bound");
    }

    Serv::Tensor Serv::auxiliary(int iter, const Tensor& image, cudaStream_t stream) {
        using namespace core;
        if (iter < stop_ || (witness_ == 0.f && mist_ == 0.f)) {
            if (range_target().is_valid()) range_target().sync_to_stream(stream);
            return range_target();
        }
        if (image.ndim()!=3 || image.shape()[0]!=3 || image.device()!=Device::CUDA ||
            !image.is_contiguous() || (image.dtype()!=DataType::UInt8 && image.dtype()!=DataType::Float32))
            throw std::runtime_error("SERV needs contiguous CHW photo observations");
        image.sync_to_stream(stream);
        auto packet = Tensor::empty({image.shape()[1], image.shape()[2]}, Device::CUDA);
        packet.set_stream(stream);
        serv::pack_photo(image.data_ptr(), image.dtype()==DataType::UInt8, packet.ptr<float>(),
                          int(packet.numel()), stream);
        return packet;
    }

    void Serv::popspa_clearance(int iter) {
        // The regular phase ends the clearance push; POPSpa's Adam steps can then pull fog back into
        // the free space in front of textureless surfaces. Only the push and fade: no width limit,
        // since POPSpa needs wide splats, and no per-splat Serv state, which POPSpa pruning invalidates.
        if (popspa_clearance_ <= 0.f || !distances_.is_valid() || model_.size() == 0) return;
        // Weight w applies the regular-phase push every 16/w steps: w = 1 matches the regular phase.
        const int interval = std::max(1, int(std::lround(16.f / popspa_clearance_)));
        if (iter % interval != 0) return;
        const auto stream = core::getCurrentCUDAStream();
        distances_.sync_to_stream(stream);
        const int* c_off = nullptr;
        const float4* c_pos = nullptr;
        if (cam_offsets_.is_valid() && cam_pos_.is_valid()) {
            cam_offsets_.sync_to_stream(stream);
            cam_pos_.sync_to_stream(stream);
            c_off = cam_offsets_.ptr<int>();
            c_pos = reinterpret_cast<const float4*>(cam_pos_.ptr<float>());
        }
        auto s = base_;
        s.model = pointers(model_);
        s.state = nullptr;
        s.probe = nullptr;
        s.cloud_push = 0.f;
        s.cloud_spill = 0.f;
        s.clear_fade = .4f*popspa_fade_;
        s.clear_max_alpha = popspa_clear_alpha_;
        serv::apply_clearance(s, int(model_.size()),
                               reinterpret_cast<const float2*>(distances_.ptr<float>()), grid_,
                               clearance_, 0.f, stream, c_off, c_pos, cam_grid_);
    }

    void Serv::project_width(int iter, cudaStream_t stream) {
        const auto active20 = [](const char* key) { const char* v = std::getenv(key); return v && std::string(v) == "1"; };
        const bool scheduled20 = trace_ && iter > 0 && iter % 16 == 0 && iter < 11 * period_ &&
                                 active20("SERV_TRACE_RAYS") && active20("SERV_TRACE_SPLITS");
        if (ridges_.is_valid() && iter > 0 && iter % 80 == 0 && iter < int(params_.iterations)) {
            ridges_.sync_to_stream(stream);
            serv::diffuse_ridges(bind(iter, stream), int(model_.size()),
                                  reinterpret_cast<const float4*>(ridges_.ptr<float>()),
                                  int(ridges_.shape()[0]), ribbon_, line_reserve_, stream);
        }
        if (scheduled20 && iter % 80 == 0) trace_snapshot(iter, "p20_ridge");
        if (distances_.is_valid() && iter % 16 == 0 && iter < int(params_.iterations)) {
            distances_.sync_to_stream(stream);
            const int* c_off = nullptr;
            const float4* c_pos = nullptr;
            if (cam_offsets_.is_valid() && cam_pos_.is_valid()) {
                cam_offsets_.sync_to_stream(stream);
                cam_pos_.sync_to_stream(stream);
                c_off = cam_offsets_.ptr<int>();
                c_pos = reinterpret_cast<const float4*>(cam_pos_.ptr<float>());
            }
            const float warmup = std::clamp(2.f*iter / params_.iterations, 0.f, 1.f);
            serv::apply_clearance(bind(iter, stream), int(model_.size()),
                                   reinterpret_cast<const float2*>(distances_.ptr<float>()), grid_,
                                   clearance_*warmup, angular_width_*(2.f-warmup), stream,
                                   c_off, c_pos, cam_grid_);
        }
        if (scheduled20) trace_snapshot(iter, "p20_clear");
        if (sheet_ > 0.f && sheet_plane_.is_valid() && iter > 0 && iter % 16 == 0 && iter < int(params_.iterations)) {
            const int n = int(model_.size());
            const size_t need = serv::sheet_workspace(n);
            if (!sheet_scratch_.is_valid() || sheet_scratch_.numel() < need) {
                sheet_scratch_ = Tensor::empty({need}, core::Device::CUDA, core::DataType::UInt8);
            }
            sheet_plane_.sync_to_stream(stream);
            sheet_meta_.sync_to_stream(stream);
            sheet_scratch_.sync_to_stream(stream);
            sheet_scratch_.set_stream(stream);
            if (distances_.is_valid()) distances_.sync_to_stream(stream);
            const float warmup = std::clamp(4.f * float(iter) / float(params_.iterations), 0.f, 1.f);
            const float h_nb = std::max(0.06f * sheet_r_med_, 1e-4f);
            const bool log_now = (iter == 160 || iter == 1600 || iter == (stop_ / 16) * 16);
            serv::SheetStats* stats_ptr = nullptr;
            if (log_now && sheet_stats_.is_valid()) {
                sheet_stats_.sync_to_stream(stream);
                sheet_stats_.set_stream(stream);
                sheet_stats_.zero_();
                stats_ptr = reinterpret_cast<serv::SheetStats*>(sheet_stats_.ptr<uint8_t>());
            }
            serv::apply_sheet(bind(iter, stream), n,
                               reinterpret_cast<const float4*>(sheet_plane_.ptr<float>()),
                               reinterpret_cast<const float4*>(sheet_meta_.ptr<float>()),
                               sheet_grid_, sheet_ * warmup, sheet_bend_, h_nb, sheet_r_med_,
                               distances_.is_valid() ? reinterpret_cast<const float2*>(distances_.ptr<float>()) : nullptr,
                               grid_, sheet_scratch_.ptr<uint8_t>(), stats_ptr, stream, sheet_gap_only_);
            if (stats_ptr) {
                serv::SheetStats host_stats{};
                LFS_CUDA_CHECK(cudaMemcpyAsync(&host_stats, stats_ptr, sizeof(host_stats),
                                               cudaMemcpyDeviceToHost, stream));
                LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                const float mean_shift = host_stats.active > 0 ? host_stats.sum_shift / float(host_stats.active) : 0.f;
                const float mean_rel = host_stats.active > 0 ? host_stats.sum_rel / float(host_stats.active) : 0.f;
                const float bypass_frac = host_stats.eligible > 0 ? float(host_stats.bypass_rows) / float(host_stats.eligible) : 0.f;
                const float w_rem = host_stats.sum_w_old > 1e-9f ? (host_stats.sum_w_old - host_stats.sum_w_new) / host_stats.sum_w_old : 0.f;
                LOG_INFO("SERV sheet iter {}: active {}/{} (elig {}, off>gap {:.1f}%, w_removed {:.1f}%), "
                         "mean_shift {:.5f}, max_shift {:.5f}, mean_rel {:.3f}",
                         iter, host_stats.active, n, host_stats.eligible, 100.f * bypass_frac, 100.f * w_rem,
                         mean_shift, host_stats.max_shift, mean_rel);
            }
        }
        if (scheduled20) trace_snapshot(iter, "p20_sheet");
        // Revisit primitive priors during optimization, including rows
        // occluded on the current step. No special operation at export.
        if (iter > stop_ && (iter-stop_)%32 == 0 && iter < int(params_.iterations) &&
            (witness_ > 0.f || mist_ > 0.f)) {
            serv::regularize_photo(bind(iter, stream), int(model_.size()), witness_, mist_, stream);
        }
        if (iter == int(params_.iterations) && angular_stats_pending_iter_ == iter)
            flush_angular_stats(stream);
        if (envelope_ <= 0.f) return;
        if (local_fraction_ > 0.f) support_.sync_to_stream(stream);
        serv::bound_width(bind(iter, stream), int(model_.size()),
                           make_float3(origin_[0], origin_[1], origin_[2]), envelope_, stream,
                           local_fraction_ > 0.f ? support_.ptr<uint8_t>() : nullptr,
                           make_float4(lattice_[0], lattice_[1], lattice_[2], lattice_[3]), local_fraction_);
    }

    void Serv::project_popspa_guard(int iter, cudaStream_t stream) {
        if (!popspa_guard_ || model_.size() == 0) return;
        serv::Step s = base_;
        s.model = pointers(model_);
        s.state = nullptr;
        s.probe = nullptr;
        bool touched = false;
        if (distances_.is_valid() && iter % 16 == 0) {
            distances_.sync_to_stream(stream);
            const int* c_off = nullptr;
            const float4* c_pos = nullptr;
            if (cam_offsets_.is_valid() && cam_pos_.is_valid()) {
                cam_offsets_.sync_to_stream(stream);
                cam_pos_.sync_to_stream(stream);
                c_off = cam_offsets_.ptr<int>();
                c_pos = reinterpret_cast<const float4*>(cam_pos_.ptr<float>());
            }
            serv::apply_clearance(s, int(model_.size()),
                                   reinterpret_cast<const float2*>(distances_.ptr<float>()), grid_,
                                   clearance_, angular_width_, stream,
                                   c_off, c_pos, cam_grid_);
            touched = true;
        }
        if (envelope_ > 0.f) {
            if (local_fraction_ > 0.f) support_.sync_to_stream(stream);
            serv::bound_width(s, int(model_.size()),
                               make_float3(origin_[0], origin_[1], origin_[2]), envelope_, stream,
                               local_fraction_ > 0.f ? support_.ptr<uint8_t>() : nullptr,
                               make_float4(lattice_[0], lattice_[1], lattice_[2], lattice_[3]), local_fraction_);
            touched = true;
        }
    }

    void Serv::rebuild(int iter, const bool* remove) {
        using namespace core;
        const auto stream = getCurrentCUDAStream();
        const int n = static_cast<int>(model_.size());
        const float f = std::min(1.f, float(iter) / grow_);
        const float curve = (grow_power_ == 1.5f) ? (f * std::sqrt(f)) : std::pow(f, grow_power_);
        const int target = initial_ + int((cap_ - initial_) * curve);
        serv::Plan p{n, remove ? 0 : std::min(target, n + std::max(1, n / 3)),
                      explore_, tint_, peak_, extent_, texture_split_, unsigned_work_};
        // The freeze rebuild must clear the moments: after it they hold colour statistics.
        p.carry = iter < stop_ ? carry_ : 0.f;
        p.view_mean = view_mean_;
        p.sample_split = sample_split_;
        p.seed = unsigned(iter);
        p.rare_explore = rare_explore_;
        if (depth_split_ > 0.f && distances_.is_valid()) {
            p.depth_split = depth_split_;
            p.field = distances_.ptr<float>();
            p.grid[0] = grid_.x; p.grid[1] = grid_.y; p.grid[2] = grid_.z; p.grid[3] = grid_.w;
        }
        auto src = bind(iter, stream);
        auto temp = Tensor::empty({serv::workspace(n)}, Device::CUDA, DataType::UInt8);
        auto* scratch = temp.ptr<uint8_t>();
        const auto count = serv::select(p, src, scratch, remove, stream);
        const int original = count.live + count.births;
        int trial_count = 0;
        if (!remove && iter == period_ && 2*period_ <= stop_ && trials_.is_valid()) {
            trial_count = std::min({cap_/50, cap_-original, int(trials_.shape()[0])});
        }
        const size_t size = original + trial_count;
        if (size == 0 || size > size_t(cap_))
            throw std::runtime_error("SERV selection produced an invalid population size");
        auto resized = [size](const Tensor& t) {
            auto dims = t.shape().dims();
            dims[0] = size;
            return Tensor::empty(TensorShape(dims), Device::CUDA);
        };
        Tensor means = resized(model_.means()), scales = resized(model_.scaling_raw()),
               rotations = resized(model_.rotation_raw()), opacity = resized(model_.opacity_raw()),
               dc = resized(model_.sh0()), state = resized(state_);
        auto sh = Tensor::zeros({sh_swizzled_float_count(size, 3)}, Device::CUDA);
        auto probe = Tensor::zeros({size, probe_cols}, Device::CUDA);
        Tensor angular_q;
        if (angular_mode_ > 0 && angular_q_.is_valid())
            angular_q = Tensor::zeros({size, size_t(6)}, Device::CUDA);
        const serv::Model dest{means.ptr<float>(), scales.ptr<float>(), rotations.ptr<float>(),
                                opacity.ptr<float>(), dc.ptr<float>(), sh.ptr<float>()};
        auto* next = reinterpret_cast<serv::State*>(state.ptr<float>());
        serv::commit(p, src, scratch, dest, next, stream,
                      angular_q.is_valid() ? angular_q.ptr<float>() : nullptr);
        if (trial_count > 0) {
            trials_.sync_to_stream(stream);
            serv::propose(dest, next, original, trial_count, reinterpret_cast<const float4*>(trials_.ptr<float>()),
                           int(trials_.shape()[0]), stream);
            LOG_INFO("SERV testing {} trial births", trial_count);
        }
        Tensor next21;
        if (transport21_.is_valid()) {
            if (transport21_.numel() != size_t(n)) throw std::runtime_error("SERV transport row mismatch");
            transport21_.sync_to_stream(stream);
            next21 = Tensor::empty({size, size_t(1)}, Device::CUDA);
            next21.set_stream(stream);
            serv::apply_transport21(src.model, dest, transport21_.ptr<float>(), next21.ptr<float>(), n, scratch, stream);
            serv::init_transport21(dest, next21.ptr<float>(), original, trial_count, stream);
        }
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (trace_) trace_select(iter, p, scratch, n, original, trial_count, count.births, count.live);
        if (iter == period_) trials_ = {};
        model_.means() = std::move(means);
        model_.scaling_raw() = std::move(scales);
        model_.rotation_raw() = std::move(rotations);
        model_.opacity_raw() = std::move(opacity);
        model_.sh0() = std::move(dc);
        model_.shN() = std::move(sh);
        model_.clear_deleted();
        // The optimizer only holds the captured gradients, and it keeps its buffers at
        // their first size. Drop them so the next backward allocates for the new count.
        for (const auto type : AdamOptimizer::all_param_types()) {
            if (auto* held = adapter_.get_state_mutable(type))
                *held = AdamParamState{};
        }
        state_ = std::move(state);
        probe_ = std::move(probe);
        if (angular_q.is_valid()) angular_q_ = std::move(angular_q);
        if (next21.is_valid()) transport21_ = std::move(next21);
        LOG_INFO("SERV {}: {} - {} + {} = {}", iter, n, n-count.live, count.births+trial_count, size);
    }

    void Serv::remove_gaussians(const Tensor& mask) {
        if (mask.numel() != model_.size() || mask.dtype() != core::DataType::Bool)
            throw std::runtime_error("SERV expects one deletion flag per Gaussian");
        auto flags = mask.cuda().contiguous();
        rebuild(0, flags.ptr<bool>());
    }

    void Serv::serialize(std::ostream& out) const {
        const uint32_t magic = (angular_q_.is_valid() ? 0x41535432u : 0x41535431u) +
                               (transport21_.is_valid() ? 2u : 0u);
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&initial_), sizeof(initial_));
        auto host = state_.cpu();
        out.write(reinterpret_cast<const char*>(host.ptr<float>()), host.numel() * sizeof(float));
        if (angular_q_.is_valid()) {
            auto host_q = angular_q_.cpu();
            out.write(reinterpret_cast<const char*>(host_q.ptr<float>()), host_q.numel() * sizeof(float));
        }
        if (transport21_.is_valid()) {
            auto host21 = transport21_.cpu().contiguous();
            out.write(reinterpret_cast<const char*>(host21.ptr<float>()), host21.numel() * sizeof(float));
        }
    }
    void Serv::deserialize(std::istream& in) {
        uint32_t magic = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        const bool has21 = magic == 0x41535433u || magic == 0x41535434u;
        if (has21 != transport21_.is_valid())
            throw std::runtime_error("SERV transport checkpoint requires matching SERV_TRANSPORT21 setting");
        if (has21) magic -= 2u;
        if (magic != 0x41535431u && magic != 0x41535432u) throw std::runtime_error("Invalid SERV state");
        in.read(reinterpret_cast<char*>(&initial_), sizeof(initial_));
        auto host = Tensor::empty({size_t(model_.size()), state_cols}, core::Device::CPU);
        in.read(reinterpret_cast<char*>(host.ptr<float>()), host.numel() * sizeof(float));
        if (!in) throw std::runtime_error("Truncated SERV state");
        state_ = host.cuda();
        if (magic == 0x41535432u) {
            auto host_q = Tensor::empty({size_t(model_.size()), size_t(6)}, core::Device::CPU);
            in.read(reinterpret_cast<char*>(host_q.ptr<float>()), host_q.numel() * sizeof(float));
            if (!in) throw std::runtime_error("Truncated SERV angular state");
            angular_q_ = host_q.cuda();
        }
        if (has21) {
            auto host21 = Tensor::empty({size_t(model_.size()), size_t(1)}, core::Device::CPU);
            in.read(reinterpret_cast<char*>(host21.ptr<float>()), host21.numel() * sizeof(float));
            if (!in) throw std::runtime_error("Truncated SERV transport state");
            transport21_ = host21.cuda();
        }
    }

    // ---- Opt-in SERV_TRACE=dir (report 14). Read-only: it writes files and keeps a lineage-id column that follows
    // rebuilds, Morton reorders and POPSpa compaction. It never writes the model, Serv state, sampler or optimizer.
    // SERV_TRACE_REGIONS=file lists "name sphere x y z r" or "name capsule ax ay az bx by bz r" (at most 8).
    struct Serv::TraceState {
        struct Region { std::string name; int kind = 0; float a[3]{}, b[3]{}, r = 0.f; };
        std::filesystem::path dir;
        std::vector<Region> regions;
        size_t cap_rows = 1500;
        std::ofstream cams, summary, events, members, births, snaps;
        double max_bytes = 4.e8, bytes = 0.;
        bool capped = false;
        int next_id = 0;
        std::vector<float> birth_iter, parent; // per lineage id; parent -2 seed, -1 trial
        std::unordered_map<int, std::array<float, 11>> prev;
        std::vector<int> snap_iters;
        std::vector<int> snapped;
        void put(std::ofstream& f, const float* x, size_t count) {
            if (capped) return;
            if (bytes + count * 4 > max_bytes) { capped = true; LOG_WARN("SERV trace byte cap reached; detail records stop"); return; }
            f.write(reinterpret_cast<const char*>(x), std::streamsize(count * 4));
            bytes += double(count * 4);
        }
        static float dist(const Region& r, const float* p) {
            float d[3];
            if (r.kind == 0) {
                for (int k = 0; k < 3; ++k) d[k] = p[k] - r.a[k];
            } else {
                float ab[3], ap[3], l2 = 0.f, t = 0.f;
                for (int k = 0; k < 3; ++k) { ab[k] = r.b[k] - r.a[k]; ap[k] = p[k] - r.a[k]; l2 += ab[k] * ab[k]; t += ap[k] * ab[k]; }
                t = l2 > 0.f ? std::clamp(t / l2, 0.f, 1.f) : 0.f;
                for (int k = 0; k < 3; ++k) d[k] = ap[k] - t * ab[k];
            }
            return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        }
        // rows inside any region (closest cap_rows per region), with a region bit mask
        std::vector<std::pair<int, int>> members_of(const float* mu, int n) const {
            std::unordered_map<int, int> mask;
            for (size_t g = 0; g < regions.size(); ++g) {
                std::vector<std::pair<float, int>> in;
                for (int i = 0; i < n; ++i) {
                    const float d = dist(regions[g], mu + 3 * size_t(i));
                    if (d <= regions[g].r) in.emplace_back(d, i);
                }
                if (in.size() > cap_rows) {
                    std::nth_element(in.begin(), in.begin() + cap_rows, in.end());
                    in.resize(cap_rows);
                }
                for (const auto& [d, i] : in) mask[i] |= 1 << g;
            }
            std::vector<std::pair<int, int>> out(mask.begin(), mask.end());
            std::sort(out.begin(), out.end());
            return out;
        }
    };

    namespace {
        constexpr size_t tr_sum = offsetof(serv::State, sum) / sizeof(float);
        constexpr size_t tr_sq = offsetof(serv::State, squares) / sizeof(float);
        constexpr size_t tr_abs = offsetof(serv::State, absolute) / sizeof(float);
        constexpr size_t tr_peak = offsetof(serv::State, peak) / sizeof(float);
        constexpr size_t tr_views = offsetof(serv::State, views) / sizeof(float);
        constexpr size_t tr_mass = offsetof(serv::State, mass) / sizeof(float);
        constexpr size_t tr_energy = offsetof(serv::State, energy) / sizeof(float);
        int trace_photo(int iter) {
            auto& c = serv_trace_clock();
            std::lock_guard lock(c.m);
            const auto it = c.photo.find(iter);
            return it == c.photo.end() ? -1 : it->second;
        }
    }

    void Serv::trace_open() {
        trace_.reset();
        trace_id_ = {};
        const char* dir = std::getenv("SERV_TRACE");
        if (!dir || !*dir) return;
        auto t = std::make_shared<TraceState>();
        t->dir = dir;
        std::filesystem::create_directories(t->dir);
        if (const char* rf = std::getenv("SERV_TRACE_REGIONS"); rf && *rf) {
            std::ifstream f(rf);
            if (!f) throw std::runtime_error("Cannot open SERV_TRACE_REGIONS");
            std::string name, kind;
            while (f >> name >> kind) {
                TraceState::Region r;
                r.name = name;
                if (kind == "sphere") { r.kind = 0; f >> r.a[0] >> r.a[1] >> r.a[2] >> r.r; }
                else if (kind == "capsule") { r.kind = 1; f >> r.a[0] >> r.a[1] >> r.a[2] >> r.b[0] >> r.b[1] >> r.b[2] >> r.r; }
                else throw std::runtime_error("SERV_TRACE_REGIONS: unknown region kind " + kind);
                if (!f || !(r.r > 0.f)) throw std::runtime_error("SERV_TRACE_REGIONS: bad region " + name);
                t->regions.push_back(r);
            }
            if (t->regions.size() > 8) throw std::runtime_error("SERV_TRACE_REGIONS: at most 8 regions");
        }
        t->max_bytes = double(option("SERV_TRACE_MAX_MB", 400.f)) * 1.e6;
        t->cap_rows = size_t(std::max(1.f, option("SERV_TRACE_ROWS", 1500.f)));
        t->snap_iters = {6400, stop_, int(params_.iterations), 21000, 25000, 29999, 30000};
        if (const char* r19 = std::getenv("SERV_TRACE_RAYS"); r19 && std::string(r19) == "1") t->snap_iters.insert(t->snap_iters.end(), {2,80,160,320,500,800,1200,1600,2400,3200,4000,4800,5600,7200,8000,9600,11200,12572,14000,16001,16200,17000,18000,19000,20000,21001,22000,23000,24000,27000,28000});
        const auto open = [&](std::ofstream& f, const char* name, bool bin) {
            f.open(t->dir / name, bin ? std::ios::binary : std::ios::out);
            if (!f) throw std::runtime_error(std::string("Cannot open SERV trace file ") + name);
        };
        open(t->cams, "cams.csv", false);
        open(t->summary, "rebuilds.csv", false);
        open(t->events, "events.f32", true);
        open(t->members, "members.f32", true);
        open(t->births, "births.f32", true);
        open(t->snaps, "snaps.f32", true);
        t->cams << "iter,photo_prev,photo_cur\n";
        t->summary << "iter,n,live,births,budget,original,trials,positive,cutoff,dead,splits,target_ok\n";
        {
            std::ofstream r(t->dir / "regions.txt");
            for (size_t g = 0; g < t->regions.size(); ++g) {
                const auto& q = t->regions[g];
                r << g << ' ' << q.name << ' ' << q.kind << ' ' << q.a[0] << ' ' << q.a[1] << ' ' << q.a[2] << ' '
                  << q.b[0] << ' ' << q.b[1] << ' ' << q.b[2] << ' ' << q.r << '\n';
            }
            r << "period " << period_ << " grow " << grow_ << " stop " << stop_ << " cap " << cap_ << " initial " << initial_
              << " iterations " << params_.iterations << " carry " << carry_ << " explore " << explore_ << '\n';
        }
        const int n = int(model_.size());
        std::vector<float> ids(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) ids[size_t(i)] = float(i);
        t->next_id = n;
        t->birth_iter.assign(size_t(n), 0.f);
        t->parent.assign(size_t(n), -2.f);
        trace_id_ = Tensor::from_vector(ids, TensorShape({size_t(n), size_t(1)}), Device::CUDA);
        trace_ = t;
        {
            auto& c = serv_trace_clock();
            std::lock_guard lock(c.m);
            c.on = true;
            c.photo.clear();
        }
        LOG_INFO("SERV trace (read-only) -> {}: {} regions, {} rows per region", t->dir.string(), t->regions.size(), t->cap_rows);
    }

    void Serv::trace_step(int iter, bool after_rebuild) {
        auto& t = *trace_;
        const int n = int(model_.size());
        if (!trace_id_.is_valid() || int(trace_id_.shape()[0]) != n) {
            LOG_WARN("SERV trace: lineage ids out of step at {} ({} rows); restarting ids", iter, n);
            std::vector<float> ids(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                ids[size_t(i)] = float(t.next_id++);
                t.birth_iter.push_back(float(iter));
                t.parent.push_back(-3.f);
            }
            trace_id_ = Tensor::from_vector(ids, TensorShape({size_t(n), size_t(1)}), Device::CUDA);
            t.prev.clear();
        }
        const int ph_prev = trace_photo(iter - 1), ph_cur = trace_photo(iter);
        if (!after_rebuild) t.cams << iter << ',' << ph_prev << ',' << ph_cur << '\n';
        if (!after_rebuild && std::find(t.snap_iters.begin(), t.snap_iters.end(), iter) != t.snap_iters.end())
            trace_snapshot(iter, "regular");
        if (t.regions.empty() || iter > int(params_.iterations) || n == 0) return;
        const auto mu = model_.means().cpu().contiguous();
        const auto mem = t.members_of(mu.ptr<float>(), n);
        std::unordered_map<int, std::array<float, 11>> cur;
        if (!mem.empty()) {
            std::vector<int> rows;
            rows.reserve(mem.size());
            for (const auto& m : mem) rows.push_back(m.first);
            const auto idx = Tensor::from_vector(rows, TensorShape({rows.size()}), Device::CUDA);
            const auto st = state_.index_select(0, idx).cpu().contiguous();
            const auto id = trace_id_.index_select(0, idx).cpu().contiguous();
            for (size_t k = 0; k < mem.size(); ++k) {
                const float* s = st.ptr<float>() + k * state_cols;
                const int lid = int(id.ptr<float>()[k]);
                std::array<float, 11> v{s[tr_sum], s[tr_sum + 1], s[tr_sum + 2], s[tr_abs], s[tr_abs + 1], s[tr_abs + 2],
                                        s[tr_sq], s[tr_sq + 1], s[tr_sq + 2], s[tr_views], s[tr_mass]};
                if (!after_rebuild) {
                    const auto it = t.prev.find(lid);
                    if (it != t.prev.end() && v[9] - it->second[9] > .5f) {
                        const auto& p = it->second;
                        const float rec[13] = {float(iter), float(ph_prev), float(ph_cur), float(lid), float(mem[k].second),
                                               v[0] - p[0], v[1] - p[1], v[2] - p[2],
                                               v[3] - p[3] + v[4] - p[4] + v[5] - p[5], v[6] - p[6] + v[7] - p[7] + v[8] - p[8],
                                               v[10] - p[10], v[9] - p[9], float(rows[k])};
                        t.put(t.events, rec, 13);
                    }
                } else if (size_t(lid) < t.birth_iter.size() && int(t.birth_iter[size_t(lid)]) == iter) {
                    const float* x = mu.ptr<float>() + 3 * size_t(rows[k]);
                    const float rec[8] = {float(iter), float(lid), t.parent[size_t(lid)], float(mem[k].second), x[0], x[1], x[2], 1.f};
                    t.put(t.births, rec, 8);
                }
                cur[lid] = v;
            }
        }
        t.prev.swap(cur);
    }

    void Serv::trace_select(int iter, const serv::Plan& p, const void* scratch, int n, int original, int trial_count,
                             int births, int live) {
        auto& t = *trace_;
        if (!trace_id_.is_valid() || int(trace_id_.shape()[0]) != n) trace_step(iter, true);
        std::vector<int> copies(static_cast<size_t>(n)), offsets(static_cast<size_t>(n));
        const auto* base = static_cast<const char*>(scratch);
        LFS_CUDA_CHECK(cudaMemcpy(copies.data(), base + 16ull * size_t(n), size_t(n) * 4, cudaMemcpyDeviceToHost));
        LFS_CUDA_CHECK(cudaMemcpy(offsets.data(), base + 20ull * size_t(n), size_t(n) * 4, cudaMemcpyDeviceToHost));
        const auto ids = trace_id_.cpu().contiguous();
        const auto st = state_.cpu().contiguous();
        const auto wd = model_.scaling_raw().cpu().contiguous();
        const auto op = model_.opacity_raw().cpu().contiguous();
        const auto mu = model_.means().cpu().contiguous();
        // Exact host replica of value(), axis() and the dead rule in serv.cu score_kernel.
        std::vector<float> key(static_cast<size_t>(n)), score(static_cast<size_t>(n));
        std::vector<int> ax(static_cast<size_t>(n)), deadbits(static_cast<size_t>(n));
        int positive = 0, dead = 0, splits = 0;
        for (int i = 0; i < n; ++i) {
            const float* h = st.ptr<float>() + size_t(i) * state_cols;
            const float* l = wd.ptr<float>() + 3 * size_t(i);
            const float o = op.ptr<float>()[i];
            const float longest = std::max(l[0], std::max(l[1], l[2]));
            float best = 0.f; int chosen = 0;
            for (int k = 0; k < 3; ++k) {
                const float a = h[tr_abs + k];
                float v = a;
                if (!p.unsigned_work) {
                    const float b = h[tr_sum + k];
                    v = std::max(0.f, b * b - h[tr_sq + k]) / (a + 1.e-20f) +
                        (p.exploration + p.rare_explore * std::max(0.f, 1.f - .125f * h[tr_views])) * a;
                    if (p.view_mean > 0.f) v *= std::pow(std::max(1.f, .125f * h[tr_views]), -p.view_mean);
                }
                const float s = (v + p.texture_split * h[tr_energy]) * std::exp(.5f * (l[k] - longest));
                if (s > best) { best = s; chosen = k; }
            }
            int bits = 0;
            if (h[tr_peak] < 0.f) bits |= 1;
            if (o < -5.53f) bits |= 2;
            if (h[tr_views] >= 4.f && h[tr_peak] < p.min_peak && o < -2.f) bits |= 4;
            if (longest > std::log(base_.scene * p.extent)) bits |= 8;
            if (copies[size_t(i)] == 0 && !bits) bits |= 16; // removed by an explicit mask
            float sc = (p.budget == 0 || h[tr_mass] <= 0.f) ? 0.f : best;
            score[size_t(i)] = sc;
            key[size_t(i)] = bits ? -1.f : sc;
            ax[size_t(i)] = chosen;
            deadbits[size_t(i)] = bits;
            dead += bits ? 1 : 0;
            positive += (!bits && sc > 0.f) ? 1 : 0;
            splits += copies[size_t(i)] == 2 ? 1 : 0;
        }
        std::vector<float> sorted = key;
        std::sort(sorted.begin(), sorted.end(), std::greater<float>());
        const float cutoff = births > 0 ? sorted[size_t(births - 1)] : std::numeric_limits<float>::infinity();
        t.summary << iter << ',' << n << ',' << live << ',' << births << ',' << p.budget << ',' << original << ','
                  << trial_count << ',' << positive << ',' << cutoff << ',' << dead << ',' << splits << ','
                  << (splits == births ? 1 : 0) << '\n';
        t.summary.flush();
        // members of the traced regions at this selection
        const auto mem = t.members_of(mu.ptr<float>(), n);
        for (const auto& [i, mask] : mem) {
            const float* h = st.ptr<float>() + size_t(i) * state_cols;
            const float* l = wd.ptr<float>() + 3 * size_t(i);
            const float* x = mu.ptr<float>() + 3 * size_t(i);
            const float k = key[size_t(i)];
            const float rank = float(std::upper_bound(sorted.begin(), sorted.end(), k, std::greater<float>()) - sorted.begin());
            const float rec[32] = {float(iter), ids.ptr<float>()[i], float(mask), x[0], x[1], x[2],
                                   h[tr_abs], h[tr_abs + 1], h[tr_abs + 2], h[tr_sum], h[tr_sum + 1], h[tr_sum + 2],
                                   h[tr_sq], h[tr_sq + 1], h[tr_sq + 2], h[tr_views], h[tr_mass], h[tr_peak], h[tr_energy],
                                   op.ptr<float>()[i], l[0], l[1], l[2], score[size_t(i)], float(ax[size_t(i)]), rank,
                                   float(copies[size_t(i)]), float(deadbits[size_t(i)]), cutoff, float(births), float(n), float(i)};
            t.put(t.members, rec, 32);
        }
        // lineage: non-split rows keep their id, each split ends its parent and starts two children, trials start fresh
        std::vector<int> member_mask(static_cast<size_t>(n), 0);
        for (const auto& [i, mask] : mem) member_mask[size_t(i)] = mask;
        const size_t size = size_t(original) + size_t(trial_count);
        std::vector<float> nid(size, -1.f);
        for (int i = 0; i < n; ++i) {
            const int c = copies[size_t(i)], o = offsets[size_t(i)];
            const float old = ids.ptr<float>()[i];
            if (c == 1) nid[size_t(o)] = old;
            else if (c == 2) {
                for (int j = 0; j < 2; ++j) {
                    const int lid = t.next_id++;
                    nid[size_t(o + j)] = float(lid);
                    t.birth_iter.push_back(float(iter));
                    t.parent.push_back(old);
                    if (member_mask[size_t(i)]) {
                        const float rec[8] = {float(iter), float(lid), old, float(member_mask[size_t(i)]), 0.f, 0.f, 0.f, 0.f};
                        t.put(t.births, rec, 8);
                    }
                }
            }
        }
        for (size_t r = size_t(original); r < size; ++r) {
            const int lid = t.next_id++;
            nid[r] = float(lid);
            t.birth_iter.push_back(float(iter));
            t.parent.push_back(-1.f);
        }
        trace_id_ = Tensor::from_vector(nid, TensorShape({size, size_t(1)}), Device::CUDA);
    }

    void Serv::trace_snapshot(int iter, const char* tag) {
        if (!trace_) return;
        auto& t = *trace_;
        const std::string key = std::to_string(iter) + "_" + tag;
        const int n = int(model_.size());
        if (!trace_id_.is_valid() || int(trace_id_.shape()[0]) != n) {
            LOG_WARN("SERV trace: snapshot {} skipped, lineage ids out of step", key);
            return;
        }
        const auto ids = trace_id_.cpu().contiguous();
        {
            std::ofstream f(t.dir / ("ids_" + key + ".f32"), std::ios::binary);
            f.write(reinterpret_cast<const char*>(ids.ptr<float>()), std::streamsize(size_t(n) * 4));
        }
        {
            std::ofstream f(t.dir / "lineage.f32", std::ios::binary);
            for (size_t i = 0; i < t.birth_iter.size(); ++i) {
                const float rec[2] = {t.birth_iter[i], t.parent[i]};
                f.write(reinterpret_cast<const char*>(rec), 8);
            }
        }
        const auto mu = model_.means().cpu().contiguous();
        const auto op = model_.opacity_raw().cpu().contiguous();
        const auto sc = model_.scaling_raw().cpu().contiguous();
        const auto dc = model_.sh0().cpu().contiguous();
        if (const char* r19 = std::getenv("SERV_TRACE_RAYS"); r19 && std::string(r19) == "1") {
            const auto rot19 = model_.rotation_raw().cpu().contiguous();
            const auto shn19 = model_.shN_ply_rest_cpu().contiguous();
            const long long n19 = n;
            if ((long long)mu.numel() != n19 * 3 || (long long)sc.numel() != n19 * 3 || (long long)op.numel() != n19 ||
                (long long)dc.numel() != n19 * 3 || (long long)rot19.numel() != n19 * 4 || (long long)shn19.numel() != n19 * 9)
                throw std::runtime_error("SERV_TRACE_RAYS: state block size mismatch");
            const auto path19 = t.dir / (std::string("state_") + key + ".f32");
            std::ofstream f19(path19, std::ios::binary | std::ios::trunc);
            if (!f19) throw std::runtime_error("SERV_TRACE_RAYS: cannot open " + path19.string());
            auto w19 = [&](const float* p, long long c) {
                if (c > 0 && !p) throw std::runtime_error("SERV_TRACE_RAYS: null tensor data");
                f19.write(reinterpret_cast<const char*>(p), std::streamsize(c * (long long)sizeof(float)));
            };
            w19(mu.ptr<float>(), n19 * 3); w19(sc.ptr<float>(), n19 * 3); w19(op.ptr<float>(), n19);
            w19(dc.ptr<float>(), n19 * 3); w19(rot19.ptr<float>(), n19 * 4); w19(shn19.ptr<float>(), n19 * 9);
            const bool ok19 = bool(f19) && f19.tellp() == std::streampos(n19 * 23 * (long long)sizeof(float));
            f19.close();
            if (!ok19 || !f19) throw std::runtime_error("SERV_TRACE_RAYS: write failed " + path19.string());
        }
        if (std::string(tag).rfind("p20_", 0) == 0) return;
        if (std::string(tag) == "initial20" || std::string(tag) == "before_split" ||
            std::string(tag) == "after_split" || std::string(tag) == "after_bound") return;
        const float code = std::string(tag) == "regular" ? 0.f : std::string(tag) == "popspa" ? 1.f
                         : std::string(tag) == "pre_prune" ? 2.f : 3.f;
        for (const auto& [i, mask] : t.members_of(mu.ptr<float>(), n)) {
            const float* x = mu.ptr<float>() + 3 * size_t(i);
            const float* l = sc.ptr<float>() + 3 * size_t(i);
            const float* c = dc.ptr<float>() + 3 * size_t(i);
            const float rec[14] = {float(iter), code, ids.ptr<float>()[i], float(mask), x[0], x[1], x[2],
                                   op.ptr<float>()[i], l[0], l[1], l[2], c[0], c[1], c[2]};
            t.put(t.snaps, rec, 14);
        }
        t.snaps.flush();
        LOG_INFO("SERV trace snapshot {} ({} rows)", key, n);
    }

    void Serv::trace_popspa(int iter) {
        if (!trace_) return;
        trace_->cams << iter << ',' << trace_photo(iter - 1) << ',' << trace_photo(iter) << '\n';
        if (std::find(trace_->snap_iters.begin(), trace_->snap_iters.end(), iter) != trace_->snap_iters.end() &&
            std::find(trace_->snapped.begin(), trace_->snapped.end(), iter) == trace_->snapped.end()) {
            trace_->snapped.push_back(iter);
            trace_snapshot(iter, "popspa");
        }
    }

    void Serv::trace_compact(const Tensor& keep_indices) {
        if (!trace_ || !trace_id_.is_valid()) return;
        trace_id_ = trace_id_.index_select(0, keep_indices).contiguous();
        LOG_INFO("SERV trace: lineage ids compacted to {} rows", trace_id_.shape()[0]);
    }
} // namespace lfs::training
