// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "istrategy.hpp"
#include "optimizer/adam_optimizer.hpp"
#include <serv_api.h>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace lfs::training {
    // Opt-in diagnostic (SERV_TRACE=dir, report 14): the trainer records which training photo each
    // iteration used. Read only by the Serv trace writer; nothing in training reads it.
    struct ServTraceClock {
        std::mutex m;
        std::unordered_map<int, int> photo;
        bool on = false;
    };
    inline ServTraceClock& serv_trace_clock() {
        static ServTraceClock clock;
        return clock;
    }

    // Shared only with the opt-in MRNF matched-loss control. This class
    // contains no Gaussian parameters, population history or optimizer.
    class ServLosses {
        using Tensor = core::Tensor;
    public:
        void initialize_losses();
        // The front cost reads the rendered depth, so it keeps the depth channel alive.
        [[nodiscard]] bool uses_tracks() const { return tracks_ > 0.f || edge_gain_ > 0.f || edge_depth_ > 0.f || edge_wide_ > 0.f || front_ > 0.f || compact_ > 0.f; }
        [[nodiscard]] float popspa_tracks_scale() const { return popspa_tracks_; }
        [[nodiscard]] bool uses_tracks_in_popspa() const {
            return (popspa_tracks_ > 0.f || (edge_depth_ + edge_wide_) * edge_depth_pop_ > 0.f || front_ * front_pop_ > 0.f || compact_ * compact_pop_ > 0.f) && uses_tracks();
        }
        [[nodiscard]] float front_weight(bool popspa) const { return front_ * (popspa ? front_pop_ : front_main_); }
        [[nodiscard]] float front_band() const { return front_band_; }
        [[nodiscard]] float front_tau() const { return front_tau_; }
        [[nodiscard]] float compact_weight(bool popspa) const { return compact_ * (popspa ? compact_pop_ : compact_main_); }
        [[nodiscard]] float compact_tau() const { return compact_tau_; }
        [[nodiscard]] float front_max_gap() const { return front_max_gap_; }
        [[nodiscard]] float chart_weight() const { return chart_; }
        [[nodiscard]] const Tensor& range_target() const { return range_target_; }
        Tensor chart(const Tensor& render, const Tensor& target, Tensor& grad);
        Tensor add_tracks(const core::Camera&, const struct FastRasterizeContext&, Tensor& gd, Tensor& ga, float weight_scale = 1.f,
                          const Tensor* photo = nullptr, bool popspa = false);
    private:
        float tracks_ = 0.f, sigma_ = 1.f, popspa_tracks_ = 0.f;
        float edge_gain_ = 0.f;
        float edge_wide_ = 0.f; int edge_wide_stride_ = 8; bool edge_dense_ = false;
        float edge_depth_ = 0.f, edge_depth_sigma_ = .04f, edge_depth_pop_ = 1.f, edge_depth_alpha_ = 1.f, edge_depth_main_ = 1.f;
        float front_ = 0.f, front_band_ = .025f, front_tau_ = .06f, front_pop_ = 1.f, front_main_ = 1.f;
        float front_max_gap_ = 0.f;
        float compact_ = 0.f, compact_tau_ = .1f, compact_pop_ = 1.f, compact_main_ = 1.f;
        bool transport_ = false;
        Tensor range_target_;
        std::string edge_dir_;
        std::unordered_map<const core::Camera*, Tensor> edges_;
        std::unordered_map<const core::Camera*, Tensor> observations_;
        Tensor track_loss_, chart_loss_;
        float chart_ = 0.f;
    };

    class Serv final : public IStrategy, public ServLosses {
        using Tensor = core::Tensor;
        using Params = core::param::OptimizationParameters;
    public:
        explicit Serv(core::SplatData& model) : model_(model), adapter_(model, AdamConfig{}) {}
        void set_training_dataset(std::shared_ptr<CameraDataset> views) override { views_ = std::move(views); }
        void initialize(const Params&) override;
        void post_backward(int iter, RenderOutput&) override;
        void step(int) override {} // Observe and commit in the renderer, before releasing its frame.
        [[nodiscard]] bool is_refining(int iter) const override;
        void project_width(int iter, cudaStream_t stream);
        void project_popspa_guard(int iter, cudaStream_t stream);
        [[nodiscard]] bool popspa_guard_enabled() const { return popspa_guard_; }
        [[nodiscard]] float popspa_recover_op_scale() const { return popspa_recover_op_scale_; }
        // Opt-in SERV_POPSPA_CLEARANCE: keep the free-space push of the clearance prior during POPSpa.
        void popspa_clearance(int iter);
        void reset_after_compaction() { state_ = {}; probe_ = {}; angular_q_ = {}; transport21_ = {}; }
        Tensor auxiliary(int iter, const Tensor& image, cudaStream_t stream);
        [[nodiscard]] serv::Step bind(int iter, cudaStream_t stream);
        void for_each_gaussian_row(const std::function<void(Tensor&)>& visit) override {
            visit(state_);
            if (angular_q_.is_valid()) visit(angular_q_);
            if (transport21_.is_valid()) visit(transport21_);
            if (trace_id_.is_valid()) visit(trace_id_); // opt-in trace lineage ids follow Morton reorders
        }
        // Opt-in SERV_TRACE (report 14): read-only region and lineage trace. No-ops when disabled.
        void trace_popspa(int iter);
        void trace_snapshot(int iter, const char* tag);
        void trace_compact(const Tensor& keep_indices);
        core::SplatData& get_model() override { return model_; }
        const core::SplatData& get_model() const override { return model_; }
        AdamOptimizer& get_optimizer() override { return adapter_; }
        const AdamOptimizer& get_optimizer() const override { return adapter_; }
        const char* strategy_type() const override { return "serv"; }
        void remove_gaussians(const Tensor&) override;
        void reserve_optimizer_capacity(size_t) override {}
        void serialize(std::ostream&) const override;
        void deserialize(std::istream&) override;
        void set_optimization_params(const Params& p) override { params_ = p; }
    private:
        void rebuild(int iter, const bool* remove);
        void flush_angular_stats(cudaStream_t stream);
        void initialize_clearance();
        void initialize_sheet();
        std::shared_ptr<CameraDataset> views_;
        Tensor distances_;
        Tensor cam_offsets_;
        Tensor cam_pos_;
        float4 cam_grid_{};
        Tensor trials_;
        Tensor ridges_;
        Tensor sheet_plane_, sheet_meta_, sheet_scratch_, sheet_stats_;
        float4 sheet_grid_{};
        float sheet_ = 0.f, sheet_bend_ = 1.f, sheet_r_med_ = 0.f;
        bool sheet_gap_only_ = false;
        int angular_mode_ = 0;
        Tensor angular_q_, angular_stats_;
        Tensor transport21_; // Optional remaining squared displacement per lineage
        int angular_stats_pending_iter_ = 0, angular_logged_iter_ = 0;
        float ribbon_ = 0.f, line_reserve_ = 0.f;
        float4 grid_{};
        float clearance_ = 0.f, angular_width_ = 0.f;
        core::SplatData& model_;
        AdamOptimizer adapter_; // IStrategy compatibility only. Never allocate moments, gradients or take an Adam step.
        Params params_;
        Tensor state_, probe_;
        int cap_ = 0, initial_ = 0, period_ = 0, grow_ = 0, stop_ = 0;
        float grow_power_ = 1.5f;
        float motion_decay_ = 3.5f, cool_drop_ = .88f;
        float explore_, tint_, peak_, extent_, texture_split_;
        float carry_ = 0.f, view_mean_ = 0.f, sample_split_ = 0.f, depth_split_ = 0.f, rare_explore_ = 0.f;
        bool unsigned_work_;
        float envelope_ = 0.f, origin_[3]{};
        Tensor support_;
        float lattice_[4]{}, local_fraction_ = 0.f;
        float witness_ = 0.f, mist_ = 0.f;
        bool popspa_guard_ = false;
        float popspa_recover_op_scale_ = 1.f;
        float popspa_clearance_ = 0.f, popspa_fade_ = 1.f; float popspa_clear_alpha_ = 1.f;
        serv::Step base_{};
        // Opt-in trace state (null unless SERV_TRACE is set).
        struct TraceState;
        std::shared_ptr<TraceState> trace_;
        Tensor trace_id_;
        void trace_open();
        void trace_step(int iter, bool after_rebuild);
        void trace_select(int iter, const serv::Plan& p, const void* scratch, int n, int original, int trial_count,
                          int births, int live);
    };
} // namespace lfs::training
