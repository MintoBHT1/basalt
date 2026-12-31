// src/models/museglimmer/tensor.cpp - see tensor.hpp: geometry checks, two-card NVFP4 weight sharding, memory fit and
// dry-run planning for Muse Glimmer gpu-mode tensor.
#include "models/museglimmer/tensor.hpp"

#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"
#include "models/museglimmer/split.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kCardSlack = 256 * kMiB;

uint64_t main_reserve(const model::LoadRequest& req) {
    return (uint64_t) program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0).mib * kMiB;
}

/// The second prompt lane's buffers on a card (TensorShared::ahead).
uint64_t lane_bytes(const Geometry& g, bool drafter) { return core::cuda_malloc_bytes(PromptPath::bytes(g, drafter)); }

// shared_bytes on the main card of a pair. It leaves 96 MiB for what no plan counts beside a lone session, measured on one card;
// a pair keeps the 256 MiB it was measured with.
uint64_t main_shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8, int rows) {
    return shared_bytes(g, context, kv, sessions, drafter, has_stq, mx8, rows) + (sessions > 1 ? 0 : 160 * kMiB);
}

}  // namespace

int64_t draft_head_rows0(const Geometry& g) {
    constexpr int kC = kernels::kLogprobChunk;
    const int nc = kernels::row_logprobs_chunks(g.n_vocab);
    if (g.draft.layers == 0 || nc < 8 || g.n_embd % 64 != 0) return 0;
    return (int64_t) ((nc + 1) / 2 + nc / 64) * kC;
}

bool draft_mlp_shared(const Geometry& g) {
    const int64_t half = g.draft.n_ff / 2;
    return g.tensor && g.draft.layers > 0 && half % 256 == 0 && kernels::nvfp4p::fits(half, g.n_embd) && kernels::nvfp4p::fits(g.n_embd, half);
}

uint64_t draft_head_bytes1(const Geometry& g, int rows) {
    const int64_t r0 = draft_head_rows0(g);
    if (r0 == 0) return 0;
    const uint64_t R = (uint64_t) std::max(rows, kBatchRows), chunks = (uint64_t) (kernels::row_logprobs_chunks(g.n_vocab) - r0 / kernels::kLogprobChunk);
    return core::cuda_malloc_bytes(R * (uint64_t) (g.vocab_rows() - r0) * 4) +
           core::cuda_malloc_bytes(R * chunks * (uint64_t) kernels::logprob_part_floats(g.draft.top_k) * 4);
}

uint64_t window_head_bytes1(const Geometry& g, int sessions, int rows) {
    const int64_t r0 = draft_head_rows0(g);
    if (r0 == 0) return 0;
    const uint64_t row = (uint64_t) (g.n_vocab - r0) * 4;   // (at most: the cut lies at r0 or after it)
    return core::cuda_malloc_bytes((uint64_t) g.n_embd * 4) + (sessions > 1 ? core::cuda_malloc_bytes((uint64_t) kBatchRows * row) : 0) +
           (uint64_t) std::max(sessions, 1) * core::cuda_malloc_bytes((uint64_t) rows * row);
}

const char* tensor_refusal(const Pack& pack, bool kv_host_vmm) {
    if (pack.stq_drafter()) return "gpu-mode tensor: a pack with an STQ_PAIR1 drafter runs on one card or split mode";
    if (pack.mx8) return "gpu-mode tensor: 8-bit (MXFP8) packs run on one card or split mode";
    if (kv_host_vmm) return "gpu-mode tensor: --kv-resident host runs on one card or split mode";
    return nullptr;
}

bool tensor_fits(const Geometry& g, bool has_stq, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    if (g.n_head % 2 != 0 || g.n_kv % 2 != 0 || g.n_ff % 2 != 0) {
        err = "gpu-mode tensor: heads and feed-forward width must divide by 2";
        return false;
    }
    const int64_t E = g.n_embd;
    const int64_t qd_full = (int64_t) g.n_head * g.hd;
    const int64_t kd_full = (int64_t) g.n_kv * g.hd;
    const int64_t qd = (int64_t) (g.n_head / 2) * g.hd;
    const int64_t kd = (int64_t) (g.n_kv / 2) * g.hd;
    const int64_t ff = g.n_ff / 2;
    if (has_stq) {
        // STQ_PAIR1 shards: every row/K shard is a multiple of 128; the K halves of attn_output and down (K = qd, n_ff)
        // are whole 128-column blocks; the fused attention epilogue needs kd >= 128.
        if (E % 128 != 0 || E > 8192 || qd % 128 != 0 || kd % 128 != 0 || ff % 128 != 0 || (2 * qd + 2 * kd) % 128 != 0 ||
            qd_full % 256 != 0 || g.n_ff % 256 != 0) {
            err = "gpu-mode tensor: STQ-Trellis shards do not align to 128-row/column tiles";
            return false;
        }
        return true;
    }
    if (E % 8 != 0 || E > 8192 || qd % 128 != 0 || kd % 128 != 0 || !nvfp4p::fits(2 * qd + 2 * kd, E) ||
        !nvfp4p::fits(E, qd) || !nvfp4p::fits(ff, E) || !nvfp4p::fits(E, ff)) {
        err = "gpu-mode tensor: sharded projections do not align to NVFP4 tile boundaries";
        return false;
    }
    if (E % 256 != 0 || qd % 256 != 0 || ff % 256 != 0) {
        err = "gpu-mode tensor: n_embd, local query width and local feed-forward width must be multiples of 256 "
              "for the prompt products";
        return false;
    }
    return true;
}

bool MuseGlimmerModel::tensor_open(const model::GpuCards& cards, std::string& err) {
    if (const char* why = tensor_refusal(pack_, kv_host_vmm_)) {
        err = why;
        return false;
    }
    if (cards.cards.size() != kTensorCards) {
        err = "gpu-mode tensor: requires 2 GPUs";
        return false;
    }
    if (!tensor_fits(pack_.geo, pack_.has_stq, err)) return false;
    tensor_ = pack_.geo.tensor = true;
    pack_.geo.chunk = kSmallChunk;   // two chunks at a time: each card holds two sets of buffers
    tensor_devs_ = {cards.cards[0].device, cards.cards[1].device};
    kernels::wgemm::plan_device(tensor_devs_[0]);
    core::plan_sms_device(tensor_devs_[0]);
    int tried = 0;
    core::enable_peer_access(kTensorCards, tried);
    return true;
}

bool MuseGlimmerModel::mat_row_slices(const std::string& name, int64_t full_rows, int64_t K,
                                      const std::vector<std::pair<int64_t, int64_t>>& slices, core::LoadPlan& reads, int file,
                                      Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(full_rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != full_rows || !nvfp4p::fits(full_rows, K)) {
        err = name + ".weight" +
              (t ? " is not NVFP4_PLANES [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    int64_t dst_rows = 0;
    for (const auto& [r0, n] : slices) {
        if (r0 < 0 || n <= 0 || r0 + n > full_rows || r0 % 128 != 0 || n % 128 != 0) {
            err = name + ".weight: unaligned row shard";
            return false;
        }
        dst_rows += n;
    }
    const size_t dst_bytes = nvfp4p::bytes(dst_rows, K);
    void* p = device_buf(dst_bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    uint8_t* dst = static_cast<uint8_t*>(p);
    const uint64_t src_scale_base = t->offset + nvfp4p::scale_offset(full_rows, K);
    uint8_t* dst_scale_base = dst + nvfp4p::scale_offset(dst_rows, K);
    const uint64_t row_code_b = (uint64_t) K / 2;
    const uint64_t rb_scale_b = (uint64_t) (K / 64) * 512;
    int64_t dst_r = 0;
    for (const auto& [r0, n] : slices) {
        core::LoadItem ci;
        ci.file = file;
        ci.off = t->offset + (uint64_t) r0 * row_code_b;
        ci.bytes = (uint64_t) n * row_code_b;
        ci.dev = dst + (uint64_t) dst_r * row_code_b;
        ci.device = load_dev_;
        reads.add(ci);

        core::LoadItem si;
        si.file = file;
        si.off = src_scale_base + (uint64_t) (r0 / 128) * rb_scale_b;
        si.bytes = (uint64_t) (n / 128) * rb_scale_b;
        si.dev = dst_scale_base + (uint64_t) (dst_r / 128) * rb_scale_b;
        si.device = load_dev_;
        reads.add(si);
        dst_r += n;
    }
    m.w = dst;
    m.rows = dst_rows;
    m.K = K;
    weight_bytes_ += dst_bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::mat_k_shard(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                   std::vector<uint8_t>& host_tmp, std::vector<uint8_t>& host_shard, Mat* const (&to)[2][2],
                                   std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" +
              (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    const int64_t kh = K / 2;
    if (K % 2 != 0 || !nvfp4p::fits(rows, kh)) {
        err = name + ".weight: unaligned K shard";
        return false;
    }
    host_tmp.resize(t->bytes);
    if (!platform::pread_all(fd_, host_tmp.data(), t->bytes, t->offset)) {
        err = "cannot read " + name + ".weight";
        return false;
    }
    const size_t shard_bytes = nvfp4p::bytes(rows, kh);
    host_shard.resize(shard_bytes);
    const size_t src_row_b = (size_t) K / 2;
    const size_t dst_row_b = (size_t) kh / 2;
    const size_t src_rb_b = (size_t) (K / 64) * 512;
    const size_t dst_rb_b = (size_t) (kh / 64) * 512;
    const uint8_t* src_c = host_tmp.data();
    const uint8_t* src_s = host_tmp.data() + nvfp4p::scale_offset(rows, K);
    const int64_t n_rb = rows / 128;

    for (int half = 0; half < 2; ++half) {
        uint8_t* dst_c = host_shard.data();
        uint8_t* dst_s = host_shard.data() + nvfp4p::scale_offset(rows, kh);
        const size_t col_off = (size_t) half * dst_row_b;
        const size_t rb_off = (size_t) half * dst_rb_b;
        for (int64_t i = 0; i < rows; ++i)
            std::memcpy(dst_c + (size_t) i * dst_row_b, src_c + (size_t) i * src_row_b + col_off, dst_row_b);
        for (int64_t rb = 0; rb < n_rb; ++rb)
            std::memcpy(dst_s + (size_t) rb * dst_rb_b, src_s + (size_t) rb * src_rb_b + rb_off, dst_rb_b);

        for (int card = 0; card < kTensorCards; ++card) {
            Mat* const m = to[card][half];
            if (!m) continue;
            load_dev_ = device_of(card);
            void* p = device_buf(shard_bytes);
            if (!p) {
                err = "out of device memory loading " + name;
                return false;
            }
            {
                const core::OnDevice on(load_dev_);
                if (core::device_copy(p, host_shard.data(), shard_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "device copy failed loading " + name;
                    return false;
                }
            }
            m->w = static_cast<uint8_t*>(p);
            m->rows = rows;
            m->K = kh;
            weight_bytes_ += shard_bytes;
            m->scale = small_f32(name + ".scale", reads, file, err);
            if (!m->scale) return false;
        }
    }
    return true;
}

// [stq] STQ_PAIR1 row slices: the bands of the 128-row aligned `slices` concatenated into one matrix on load_dev_.
// The blob is trellis[rows/32][K/16][rate_n] uint32 (one 32-row band is K/16*rate_n words), suh[K] fp16, svh[rows] fp16.
bool MuseGlimmerModel::stq_row_slices(const std::string& name, int64_t full_rows, int64_t K,
                                      const std::vector<std::pair<int64_t, int64_t>>& slices, core::LoadPlan& reads, int file,
                                      StqMat& m, std::string& err) {
    (void) reads;
    (void) file;
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != full_rows ||
        t->bytes != stq_pair_blob_bytes(full_rows, K, rate_n)) {
        err = name + ".weight" +
              (t ? " is not an STQ_PAIR1 tensor [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    if (K % 128 != 0 || full_rows % 32 != 0) {
        err = name + ".weight: STQ shape not tile aligned";
        return false;
    }
    int64_t dst_rows = 0;
    for (const auto& [r0, n] : slices) {
        if (r0 < 0 || n <= 0 || r0 + n > full_rows || r0 % 128 != 0 || n % 128 != 0) {
            err = name + ".weight: unaligned STQ row shard";
            return false;
        }
        dst_rows += n;
    }
    const int window = basalt::kernels::cpu::stq_pair_window(t->type);
    const uint64_t band_bytes = (uint64_t) (K / 16) * (uint64_t) rate_n * 4u;
    const uint64_t full_trellis = (uint64_t) full_rows * (uint64_t) K * (uint64_t) rate_n / 128u;
    const uint64_t dst_trellis = (uint64_t) dst_rows * (uint64_t) K * (uint64_t) rate_n / 128u;
    const uint64_t shard_bytes = stq_pair_blob_bytes(dst_rows, K, rate_n);
    std::vector<uint8_t> host(shard_bytes);
    uint64_t dst_band = 0;
    for (const auto& [r0, n] : slices) {
        const uint64_t src = t->offset + (uint64_t) (r0 / 32) * band_bytes;
        const uint64_t bytes = (uint64_t) (n / 32) * band_bytes;
        if (!platform::pread_all(fd_, host.data() + dst_band * band_bytes, bytes, src)) {
            err = "cannot read " + name + ".weight";
            return false;
        }
        dst_band += (uint64_t) (n / 32);
    }
    if (!platform::pread_all(fd_, host.data() + dst_trellis, (uint64_t) K * 2, t->offset + full_trellis)) {
        err = "cannot read " + name + ".weight";
        return false;
    }
    uint64_t dst_r = 0;
    for (const auto& [r0, n] : slices) {
        if (!platform::pread_all(fd_, host.data() + dst_trellis + (uint64_t) K * 2 + dst_r * 2, (uint64_t) n * 2,
                                 t->offset + full_trellis + (uint64_t) K * 2 + (uint64_t) r0 * 2)) {
            err = "cannot read " + name + ".weight";
            return false;
        }
        dst_r += (uint64_t) n;
    }
    void* p = device_buf(shard_bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    {
        const core::OnDevice on(load_dev_);
        if (core::device_copy(p, host.data(), shard_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "device copy failed loading " + name;
            return false;
        }
    }
    m.blob = static_cast<const uint8_t*>(p);
    m.rows = dst_rows;
    m.K = K;
    m.rate_n = rate_n;
    m.window = window;
    m.bytes = shard_bytes;
    weight_bytes_ += shard_bytes;
    return true;
}

// [stq] STQ_PAIR1 K halves: half r onto card r (each band's K/16-tile range copied; suh sliced; svh shared).
bool MuseGlimmerModel::stq_k_shard(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                   std::vector<uint8_t>& host_tmp, StqMat* const (&to)[2], std::string& err) {
    (void) reads;
    (void) file;
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (!t || !stq_pair_type(t->type, rate_n) || t->section != "stq" || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != stq_pair_blob_bytes(rows, K, rate_n)) {
        err = name + ".weight" + (t ? " is not an STQ_PAIR1 tensor" : " is missing");
        return false;
    }
    const int64_t kh = K / 2;
    if (K % 256 != 0 || kh % 128 != 0 || rows % 32 != 0) {
        err = name + ".weight: unaligned STQ K shard";
        return false;
    }
    const int window = basalt::kernels::cpu::stq_pair_window(t->type);
    host_tmp.resize(t->bytes);
    if (!platform::pread_all(fd_, host_tmp.data(), t->bytes, t->offset)) {
        err = "cannot read " + name + ".weight";
        return false;
    }
    const uint64_t band_full = (uint64_t) (K / 16) * (uint64_t) rate_n * 4u;
    const uint64_t band_half = (uint64_t) (kh / 16) * (uint64_t) rate_n * 4u;
    const uint64_t full_trellis = (uint64_t) rows * (uint64_t) K * (uint64_t) rate_n / 128u;
    const uint64_t half_trellis = (uint64_t) rows * (uint64_t) kh * (uint64_t) rate_n / 128u;
    const uint64_t shard_bytes = stq_pair_blob_bytes(rows, kh, rate_n);
    std::vector<uint8_t> host_shard(shard_bytes);
    for (int half = 0; half < 2; ++half) {
        uint8_t* const dst = host_shard.data();
        const uint8_t* const src = host_tmp.data();
        for (int64_t b = 0; b < rows / 32; ++b)
            std::memcpy(dst + (uint64_t) b * band_half, src + (uint64_t) b * band_full + (uint64_t) half * band_half, band_half);
        std::memcpy(dst + half_trellis, src + full_trellis + (uint64_t) half * (uint64_t) kh * 2, (uint64_t) kh * 2);
        std::memcpy(dst + half_trellis + (uint64_t) kh * 2, src + full_trellis + (uint64_t) K * 2, (uint64_t) rows * 2);
        StqMat* const m = to[half];
        if (!m) continue;
        load_dev_ = device_of(half);
        void* p = device_buf(shard_bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        {
            const core::OnDevice on(load_dev_);
            if (core::device_copy(p, host_shard.data(), shard_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "device copy failed loading " + name;
                return false;
            }
        }
        m->blob = static_cast<const uint8_t*>(p);
        m->rows = rows;
        m->K = kh;
        m->rate_n = rate_n;
        m->window = window;
        m->bytes = shard_bytes;
        weight_bytes_ += shard_bytes;
    }
    return true;
}

bool MuseGlimmerModel::tensor_load_layer(int l, core::LoadPlan& reads, int file, std::vector<uint8_t>& host_tmp,
                                         std::vector<uint8_t>& host_shard, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd;
    const int64_t kd = (int64_t) g.n_kv * g.hd;
    const int64_t qh = qd / 2, kh = kd / 2, ffh = g.n_ff / 2;
    const std::string b = "blk." + std::to_string(l) + ".";
    LayerWeights* w[2] = {&layers_[(size_t) l], &tensor_layers_[(size_t) l]};

    const uint64_t before = weight_bytes_;
    for (int rank = 0; rank < kTensorCards; ++rank) {
        w[rank]->sh = g.shape(l);
        w[rank]->sh.n_head = g.n_head / 2;
        w[rank]->sh.n_kv = g.n_kv / 2;
        w[rank]->rope = w[rank]->sh.window > 0 ? rope_swa_[(size_t) rank] : rope_full_;
    }
    if (pack_.has_stq) {   // [stq] STQ_PAIR1 dense layer: qgkv row shards (4 segments), gate/up rows, o/down K halves
        for (int rank = 0; rank < kTensorCards; ++rank) {
            load_dev_ = device_of(rank);
            const std::vector<std::pair<int64_t, int64_t>> qgkv_slices = {
                {(int64_t) rank * qh, qh},
                {qd + (int64_t) rank * qh, qh},
                {2 * qd + (int64_t) rank * kh, kh},
                {2 * qd + kd + (int64_t) rank * kh, kh},
            };
            const std::vector<std::pair<int64_t, int64_t>> ffn_slice = {{(int64_t) rank * ffh, ffh}};
            if (!stq_row_slices(b + "attn_qgkv", 2 * qd + 2 * kd, E, qgkv_slices, reads, file, w[rank]->stq_qgkv, err) ||
                !stq_row_slices(b + "ffn_gate", g.n_ff, E, ffn_slice, reads, file, w[rank]->stq_gate, err) ||
                !stq_row_slices(b + "ffn_up", g.n_ff, E, ffn_slice, reads, file, w[rank]->stq_up, err))
                return false;
        }
        StqMat* const o_to[2] = {&w[0]->stq_o, &w[1]->stq_o};
        StqMat* const down_to[2] = {&w[0]->stq_down, &w[1]->stq_down};
        if (!stq_k_shard(b + "attn_output", E, qd, reads, file, host_tmp, o_to, err) ||
            !stq_k_shard(b + "ffn_down", E, g.n_ff, reads, file, host_tmp, down_to, err))
            return false;
        layer_bytes_.push_back(weight_bytes_ - before);
    } else {
        for (int rank = 0; rank < kTensorCards; ++rank) {
            load_dev_ = device_of(rank);
            const std::vector<std::pair<int64_t, int64_t>> qgkv_slices = {
                {(int64_t) rank * qh, qh},
                {qd + (int64_t) rank * qh, qh},
                {2 * qd + (int64_t) rank * kh, kh},
                {2 * qd + kd + (int64_t) rank * kh, kh},
            };
            const std::vector<std::pair<int64_t, int64_t>> ffn_slice = {{(int64_t) rank * ffh, ffh}};
            if (!mat_row_slices(b + "attn_qgkv", 2 * qd + 2 * kd, E, qgkv_slices, reads, file, w[rank]->qgkv, err) ||
                !mat_row_slices(b + "ffn_gate", g.n_ff, E, ffn_slice, reads, file, w[rank]->gate, err) ||
                !mat_row_slices(b + "ffn_up", g.n_ff, E, ffn_slice, reads, file, w[rank]->up, err))
                return false;
        }
        if (!mat_k_shard(b + "attn_output", E, qd, reads, file, host_tmp, host_shard,
                         {{&w[0]->o_half[0], &w[0]->o_half[1]}, {&w[1]->o_half[0], &w[1]->o_half[1]}}, err) ||
            !mat_k_shard(b + "ffn_down", E, g.n_ff, reads, file, host_tmp, host_shard, {{&w[0]->down, nullptr}, {nullptr, &w[1]->down}}, err))
            return false;
        for (int rank = 0; rank < kTensorCards; ++rank) w[rank]->o = w[rank]->o_half[rank];
        layer_bytes_.push_back(weight_bytes_ - before);
    }

    for (int rank = 0; rank < kTensorCards; ++rank) {
        load_dev_ = device_of(rank);
        const core::OnDevice on(load_dev_);
        if (!(w[rank]->attn_norm = norm(b + "attn_norm.weight", true, err)) ||
            !(w[rank]->post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
            !(w[rank]->ffn_norm = norm(b + "ffn_norm.weight", true, err)) ||
            !(w[rank]->post_ffw = norm(b + "post_ffw_norm.weight", true, err)))
            return false;
        // STQ layers do not need the NVFP4 static input scales (loaded only when the pack has them).
        const bool stq_gu = w[rank]->stq_gate.blob != nullptr && w[rank]->stq_up.blob != nullptr;
        if (!stq_gu || pack_.find(b + "ffn_gate.input_scale")) {
            if (!(w[rank]->in_gate_up = small_f32(b + "ffn_gate.input_scale", reads, file, err))) return false;
        }
        if (w[rank]->stq_down.blob == nullptr || pack_.find(b + "ffn_down.input_scale")) {
            if (!(w[rank]->in_down = small_f32(b + "ffn_down.input_scale", reads, file, err))) return false;
        }
    }
    return true;
}

model::Result MuseGlimmerModel::tensor_fit(int64_t want, uint64_t vision_extra, uint64_t vision_modules) {
    const Geometry& g = pack_.geo;
    const int n_sess = std::max(flags_.sessions, 1);
    const int rows = verify_rows();
    const int wr = std::max(rows, museglimmer::window_rows(n_sess));
    const uint64_t asked = main_reserve(flags_);
    const uint64_t reserve = asked > vision_modules ? asked - vision_modules : 0;   // [vision] staging leaves on card 0
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (flags_.kv_floor != 0 && gran == 0)
        return {model::Status::Error,
                "museglimmer: --kv-pool " + core::kv_floor_text(flags_.kv_floor) + " needs the driver's virtual memory management"};
    kv_floor_ = flags_.kv_floor;
    card_spare_ = reserve;
    pool_spares_.clear();
    floor_shapes_.clear();
    std::vector<model::KvFloorAt> at;
    for (int c = 0; c < kTensorCards; ++c) {
        size_t free_b = 0, total_b = 0;
        {
            const core::OnDevice on(device_of(c));
            core::gpu_mem_info(&free_b, &total_b);
        }
        const uint64_t spare = c == 0 ? reserve + vision_extra : kSplitMargin;
        core::KvFloorShape shape = kv_floor_shape(pack_, kv_, want, n_sess, has_drafter(), rows, gran, 0, g.n_layers, c == 0, false, -1,
                                                  g.n_kv / 2);
        shape.label = "CUDA" + std::to_string(device_of(c));
        const uint64_t own = lane_bytes(g, has_drafter()) +
                             (c == 0 ? main_shared_bytes(g, 0, kv_, n_sess, has_drafter(), pack_.stq_trunk(), pack_.mx8, rows) + kSessionOwn
                                     : later_card_bytes(g, n_sess, has_drafter(), pack_.stq_trunk(), pack_.mx8, wr, 0, 0, 0) + kCardSlack +
                                           (has_drafter() ? draft_head_bytes1(g, wr) + window_head_bytes1(g, n_sess, rows) : 0));
        const uint64_t need = own + spare + shape.plan.conv(want);
        if (need > free_b) {
            const std::string& label = flags_.gpus.cards[(size_t) c].label;
            return {model::Status::Error,
                    core::refuse_settings("gpu-mode tensor: --max-context " + std::to_string(want) + " needs " +
                                          std::to_string(need >> 20) + " MiB on " + label + ", " + std::to_string(free_b >> 20) +
                                          " MiB available; lower --max-context")};
        }
        at.push_back({shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)});
        pool_spares_.push_back(spare);
        floor_shapes_.push_back(shape);
    }
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(flags_.kv_floor, at, laid); !e.empty()) return {model::Status::Error, e};
    floor_extras_.clear();
    for (const model::KvFloorLaid& l : laid) floor_extras_.push_back(l.extra);
    floor_shape_ = floor_shapes_[0];
    ctx_ = want;
    if (host_embedding_bytes_ > 0)
        basalt::log::info("basalt museglimmer",
                          "weights: %.2f GiB of %s tensor-sharded across 2 cards + %.2f GiB in pinned RAM (token_embd mapped); "
                          "context %lld x %d sessions, %s KV",
                          (double) weight_bytes_ / (double) (1ull << 30), pack_.has_stq ? "STQ_PAIR1" : "NVFP4",
                          (double) host_embedding_bytes_ / (double) (1ull << 30), (long long) ctx_, n_sess, kv_name(kv_));
    else
        basalt::log::info("basalt museglimmer",
                          "weights: %.2f GiB of %s tensor-sharded across 2 cards; context %lld x %d sessions, %s KV",
                          (double) weight_bytes_ / (double) (1ull << 30), pack_.has_stq ? "STQ_PAIR1" : "NVFP4", (long long) ctx_, n_sess, kv_name(kv_));
    return {};
}

std::string MuseGlimmerModel::tensor_report(int card) const {
    if (!tensor_ || card < 0 || card >= kTensorCards) return {};
    const int n = pack_.geo.n_layers;
    std::string s = "layers 0-" + std::to_string(n - 1) + " (tensor shard " + std::to_string(card) + "/2)";
    if (card == 0) s += ", embedding, head" + std::string(vis_.staged() ? ", image encoder's room" : "");
    return s;
}

void plan_tensor_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p) {
    const Geometry& g = pack.geo;
    if (const char* why = tensor_refusal(pack, ask.req.kv_host_vmm && core::vmm::host_granularity() > 0)) {
        p.why = why;
        return;
    }
    std::string fit_err;
    if (!tensor_fits(g, pack.has_stq, fit_err)) {
        p.why = fit_err;
        return;
    }
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    const int n_sess = std::max(ask.req.sessions, 1);
    const int rows = verify_rows(pack, ask.req, false);
    const int wr = std::max(rows, window_rows(n_sess));
    const bool drafter = ask.req.draft && g.draft.layers > 0;
    const uint64_t reserve = main_reserve(ask.req);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (ask.req.kv_floor != 0 && gran == 0) {
        p.why = "museglimmer: --kv-pool " + core::kv_floor_text(ask.req.kv_floor) +
                " needs the driver's virtual memory management";
        return;
    }

    const char* tensor_embd_env = std::getenv("BASALT_MUSE_TENSOR_EMBD_HOST");
    const bool embd_host = tensor_embd_env && *tensor_embd_env && std::strcmp(tensor_embd_env, "0") != 0;
    uint64_t sharded_layer_w = 0, replicated_norm_w = 0, main_only_w = 0, draft1_w = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (embd_host && ask.host_available >= t.bytes && name == "token_embd.weight") continue;   // mapped pinned host RAM instead of card 0
        if (name.starts_with("dflash.")) {
            if (name.find(".ffn_gate.") != std::string::npos || name.find(".ffn_up.") != std::string::npos || name.find(".ffn_down.") != std::string::npos)
                draft1_w += core::cuda_malloc_bytes(t.bytes / 2);
            continue;
        }
        if (name.starts_with("v.")) continue;   // the image tower is staged in page-locked RAM, not on a card
        if (name.ends_with(".ffn_up.input_scale")) continue;
        if (name.rfind("blk.", 0) == 0) {
            if (t.type == kTypeBF16) replicated_norm_w += core::cuda_malloc_bytes(t.bytes * 2);
            else if (t.type == kTypeNvfp4Planes)   // the attention's output: both halves on each card
                sharded_layer_w += core::cuda_malloc_bytes(t.bytes / 2) * (name.ends_with(".attn_output.weight") ? 2 : 1);
            else {
                int rn = 0;
                const int64_t qh = (int64_t) (g.n_head / 2) * g.hd, kh = (int64_t) (g.n_kv / 2) * g.hd, ffh = g.n_ff / 2;
                uint64_t sh = 0;
                if (pack.has_stq && stq_pair_type(t.type, rn) && name.ends_with(".weight")) {   // STQ_PAIR1 shard per card
                    if (name.ends_with(".attn_qgkv.weight")) sh = stq_pair_blob_bytes(2 * qh + 2 * kh, g.n_embd, rn);
                    else if (name.ends_with(".attn_output.weight")) sh = stq_pair_blob_bytes(g.n_embd, qh, rn);
                    else if (name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight"))
                        sh = stq_pair_blob_bytes(ffh, g.n_embd, rn);
                    else if (name.ends_with(".ffn_down.weight")) sh = stq_pair_blob_bytes(g.n_embd, ffh, rn);
                }
                if (sh != 0) sharded_layer_w += core::cuda_malloc_bytes(sh);
                else replicated_norm_w += core::cuda_malloc_bytes(t.bytes);
            }
        } else {
            main_only_w += core::cuda_malloc_bytes(t.type == kTypeBF16 ? t.bytes * 2 : t.bytes);
        }
    }
    if (!drafter || !draft_mlp_shared(g)) draft1_w = 0;
    if (drafter) main_only_w += drafter_card_bytes(pack) - draft1_w;
    const int64_t head0 = drafter ? draft_head_rows0(g) : 0;
    const uint64_t head1_w = head0 > 0 ? core::cuda_malloc_bytes(kernels::nvfp4p::bytes(g.vocab_rows() - head0, g.n_embd)) : 0;
    const uint64_t rope_w = core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) +
                            core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);

    std::vector<model::KvFloorAt> at;
    for (int i = 0; i < kTensorCards; ++i) {
        model::CardMemory c;
        c.device = ask.cards[(size_t) i].device;
        c.role = i == 0 ? "main" : "tensor";
        c.free = ask.cards[(size_t) i].free;
        c.total = ask.cards[(size_t) i].total;
        c.weights = sharded_layer_w + replicated_norm_w + rope_w + (i == 0 ? main_only_w : head1_w + draft1_w);
        c.reserve = i == 0 ? reserve + vision_room(pack, ask.req.vision, drafter) : kSplitMargin;
        c.workspace = lane_bytes(g, drafter) + (i == 0 ? main_shared_bytes(g, 0, kv, n_sess, drafter, pack.stq_trunk(), pack.mx8, rows)
                                                      : later_card_bytes(g, n_sess, drafter, pack.stq_trunk(), pack.mx8, wr, 0, 0, 0) +
                                                            (drafter ? draft_head_bytes1(g, wr) + window_head_bytes1(g, n_sess, rows) : 0));
        core::KvFloorShape shape = kv_floor_shape(pack, kv, want, n_sess, drafter, rows, gran, 0, g.n_layers, i == 0, false, -1,
                                                  g.n_kv / 2);
        shape.label = "CUDA" + std::to_string(c.device);
        const uint64_t conv = shape.plan.conv(want);
        c.kv_full = conv + (i == 0 ? kSessionOwn : 0);
        for (int l = 0; l < g.n_layers; ++l)
            if (!g.swa[(size_t) l]) c.kv_per_token += 2 * (uint64_t) kv_cell_bytes(layer_kv(kv, false), g.n_kv / 2, g.hd);
        const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
        const uint64_t need = c.workspace + c.reserve + c.kv_full + (i == 0 ? 0 : kCardSlack);
        // The held floor is sized after the card's cuBLAS setup and beside the slots' window graphs.
        const uint64_t floor_extra = (i == 0 ? kCardSlack : 0) + (uint64_t) n_sess * kSessionGraphs;
        const uint64_t floor_room = free_b > need + floor_extra ? free_b - need - floor_extra + conv : 0;
        at.push_back({shape, floor_room, UINT64_MAX, 0, 0});
        const std::string label = i < (int) ask.req.gpus.cards.size()
                                      ? ask.req.gpus.cards[(size_t) i].label
                                      : "CUDA" + std::to_string(c.device);
        if (p.why.empty() && c.weights > c.free) {
            p.why = "museglimmer: out of device memory for weights on CUDA" + std::to_string(c.device);
        } else if (p.why.empty() && need > free_b) {
            p.why = "gpu-mode tensor: --max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                    " MiB on " + label + ", " + std::to_string(free_b >> 20) + " MiB available; lower --max-context";
        }
        p.cards.push_back(c);
    }
    if (p.why.empty() && ask.req.kv_floor != 0) {
        std::vector<model::KvFloorLaid> laid;
        if (const std::string e = model::plan_kv_floor(ask.req.kv_floor, at, laid); !e.empty()) {
            p.why = e;
        } else {
            for (size_t i = 0; i < laid.size() && i < p.cards.size(); ++i) {
                p.cards[i].kv = laid[i].bytes;
                p.cards[i].kv_full = std::max(p.cards[i].kv_full, p.cards[i].kv);
            }
        }
    }
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::museglimmer
