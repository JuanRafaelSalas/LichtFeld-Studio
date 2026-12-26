// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

namespace lfs::training::serv {
    struct Model {
        float *mean, *width, *rotation, *opacity, *dc, *sh;
    };

    // One packet. Scalar and vector votes are stored as (signed work, total work).
    struct State {
        float mean[4], spin[4], width[6], opacity[2], color[4], sh[10];
        float sum[3], squares[3], absolute[3], peak, views, mass;
        float direction[3];
        float energy;
    };

    struct Probe {
        float mass, error, center[3], moment[3], peak, spill;
        float energy;
        float push;
    };

    struct AngularStats {
        unsigned long long observed, active;
        unsigned long long fb_small_w, fb_small_m, fb_pivot, fb_nonfinite;
        unsigned sample_active, sample_nonzero_b;
        unsigned sample_gt05, sample_gt10;
        float sum_f, sum_tr, sum_rel_delta, max_gain;
        float sum_e_strong, sum_e_boost, sum_e_suppress;
    };

    struct Step {
        Model model{};
        State* state = nullptr;
        Probe* probe = nullptr;
        float rho, motion, stretch, spin, alpha, color, sh, contraction, scene, floor;
        float rho2 = 0;
        float centered = 0, log_aspect = 0, shrink = 0, margin = 0;
        float spill = 0, spectrum = 0;
        float filament = 0, gleam = 0;
        float opacity_tax = 0;
        float opacity_tax_floor = 0;
        float cloud_push = 0, cloud_spill = 0;
        float clear_fade = .4f;
        float clear_max_alpha = 1.f; // opt-in: clearance skips splats more opaque than this // opacity logit fade per clearance push at full penetration
        float max_screen_share = 0, screen_share_penalty = 0;
        float flat = 0;
        float* angular_q = nullptr;
        AngularStats* angular_stats = nullptr;
        int angular_sample = 0;
        int angular_mode = 0;
    };

    struct Plan {
        int n, budget;
        float exploration, tint, min_peak, extent, texture_split;
        bool unsigned_work;
        // Opt-in (0 = off). carry: fraction of the split evidence kept across rebuild windows, so votes
        // from rarely seen regions can pair up across windows. view_mean: rank by per-observation work,
        // dividing by (observations/8)^view_mean above 8, so a splat seen often does not outrank one seen
        // by few views for that alone (MRNF averages its growth error over views the same way).
        float carry = 0.f, view_mean = 0.f;
        // Opt-in: share of births split the MRNF way (both children drawn from the parent Gaussian, every
        // axis shrunk by 1.6) instead of the deterministic +-0.8 sigma split along one axis. seed varies per rebuild.
        float sample_split = 0.f;
        unsigned seed = 0;
        // Opt-in: in a sampled split, the second child also moves away from the cameras along the mean
        // viewing ray by |N(0,1)| * depth_split * (distance to nearest eye), so a sheet that settled in front
        // of a textureless surface can propose detail at the depth the photos agree on. field/grid: clearance grid.
        float depth_split = 0.f;
        // Opt-in: extra exploration for splats observed fewer than 8 times in the current window,
        // fading linearly to 0 at 8, so a region few photos see can split on one strong view.
        float rare_explore = 0.f;
        const float* field = nullptr;
        float grid[4] = {0.f, 0.f, 0.f, 0.f};
    };
} // namespace lfs::training::serv
