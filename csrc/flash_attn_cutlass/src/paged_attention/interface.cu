// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention.h"
#include "common/structs.h"
#include "common/funcs_declare.h"
#include "common/core/config.h"
#include "common/core/partition.h"
#include "router/problem.h"
#include "router/router.h"
#include "common/workspace.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace pa
{
namespace runtime
{

void *get_workspace(int device, cudaStream_t stream, int64_t *bytes_out)
{
    using Key = std::pair<int, uintptr_t>;
    static std::mutex workspace_mutex;
    static std::map<Key, void *> workspace_by_stream;
    struct LastWorkspace
    {
        int device;
        uintptr_t stream;
        void *ptr;
    };
    static thread_local LastWorkspace last = {-1, 0, nullptr};

    const uintptr_t stream_id = reinterpret_cast<uintptr_t>(stream);
    const Key key(device, stream_id);

    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    const bool capturing =
        hipStreamIsCapturing(stream, &capture_status) != hipSuccess || capture_status != hipStreamCaptureStatusNone;

    if (!capturing && last.ptr != nullptr && last.device == device && last.stream == stream_id)
    {
        if (bytes_out != nullptr)
            *bytes_out = pa::core::kDefaultWorkspaceBytes;
        return last.ptr;
    }

    std::lock_guard<std::mutex> lock(workspace_mutex);
    auto it = workspace_by_stream.find(key);
    if (it == workspace_by_stream.end())
    {
        if (capturing)
        {
            // Never call hipMalloc inside stream capture; reuse an already
            // allocated buffer for this stream or device if available.
            for (const auto &kv : workspace_by_stream)
            {
                if (kv.first.first == device)
                {
                    if (bytes_out != nullptr)
                        *bytes_out = pa::core::kDefaultWorkspaceBytes;
                    return kv.second;
                }
            }
            if (bytes_out != nullptr)
                *bytes_out = 0;
            return nullptr;
        }
        void *allocated = nullptr;
        const hipError_t err = hipMalloc(&allocated, static_cast<size_t>(pa::core::kDefaultWorkspaceBytes));
        TORCH_CHECK(err == hipSuccess && allocated != nullptr,
                    "PA failed to allocate workspace of ",
                    pa::core::kDefaultWorkspaceBytes,
                    " bytes on device ",
                    device,
                    ": ",
                    hipGetErrorString(err));
        it = workspace_by_stream.emplace(key, allocated).first;
    }

    if (!capturing)
        last = {device, stream_id, it->second};
    if (bytes_out != nullptr)
        *bytes_out = pa::core::kDefaultWorkspaceBytes;
    return it->second;
}

unsigned int *direct_combine_counters(int device, cudaStream_t stream)
{
    using Key = std::pair<int, uintptr_t>;
    static std::mutex lock;
    static std::map<Key, unsigned int *> counters;
    struct LastCounter
    {
        int device;
        uintptr_t stream;
        unsigned int *ptr;
    };
    static thread_local LastCounter last = {-1, 0, nullptr};
    const Key key(device, reinterpret_cast<uintptr_t>(stream));
    // Always check capture before the cache: graphs use the stateless combine
    // path even after a normal invocation on the same stream.
    hipStreamCaptureStatus capture_status;
    if (hipStreamIsCapturing(stream, &capture_status) != hipSuccess || capture_status != hipStreamCaptureStatusNone)
        return nullptr;
    if (last.ptr != nullptr && last.device == device && last.stream == key.second)
        return last.ptr;
    std::lock_guard<std::mutex> guard(lock);
    const auto found = counters.find(key);
    if (found != counters.end())
    {
        last = {device, key.second, found->second};
        return found->second;
    }
    constexpr size_t bytes =
        sizeof(unsigned int) * pa::core::kDirectCombineMaxGroups * pa::core::kDirectCombineCounterStride;
    unsigned int *ptr = nullptr;
    if (hipMalloc(&ptr, bytes) != hipSuccess)
        return nullptr;
    if (hipMemsetAsync(ptr, 0, bytes, stream) != hipSuccess)
    {
        (void)hipFree(ptr);
        return nullptr;
    }
    counters.emplace(key, ptr);
    last = {device, key.second, ptr};
    return ptr;
}

} // namespace runtime
} // namespace pa

namespace
{
bool valid_head_dim(int64_t dim) { return dim == 64 || dim == 128 || dim == 192 || dim == 256; }

pa::Dtype to_pa_dtype(at::ScalarType t)
{
    if (t == at::kHalf)
        return pa::Dtype::Fp16;
    if (t == at::kBFloat16)
        return pa::Dtype::Bf16;
    if (t == at::kFloat8_e5m2)
        return pa::Dtype::E5m2;
    return pa::Dtype::E4m3;
}
} // namespace

void paged_attention_impl(torch::Tensor &out,
                          torch::Tensor &query,
                          torch::Tensor &key_cache,
                          torch::Tensor &value_cache,
                          double scale,
                          torch::Tensor &block_tables,
                          torch::Tensor &seq_lens,
                          const c10::optional<torch::Tensor> &alibi_slopes,
                          const std::string &kv_cache_dtype,
                          const c10::optional<torch::Tensor> &q_scale,
                          const c10::optional<torch::Tensor> &k_scale,
                          const c10::optional<torch::Tensor> &v_scale,
                          int max_seq_len,
                          const c10::optional<at::Tensor> &s_aux_,
                          int layout,
                          int window_size_left,
                          int window_size_right,
                          bool is_causal,
                          bool print_param)
{
    (void)kv_cache_dtype;
    (void)q_scale;
    (void)k_scale;
    (void)v_scale;
    (void)max_seq_len;

    TORCH_CHECK(layout >= PA_LAYOUT_CUSTOM && layout <= PA_LAYOUT_BSHD, "PA layout must be 0, 1 or 2");
    TORCH_CHECK(query.is_cuda(), "PA query must be a GPU tensor");
    const at::Tensor *tensors[] = {&out, &query, &key_cache, &value_cache, &block_tables, &seq_lens};
    for (const auto *tensor : tensors)
    {
        TORCH_CHECK(tensor->device() == query.device(), "PA tensors must share a GPU");
    }
    TORCH_CHECK(out.is_contiguous(), "PA output tensor must be contiguous");
    TORCH_CHECK(query.dim() == 4 && out.dim() == 4 && key_cache.dim() == 4 && value_cache.dim() == 4,
                "PA query, output, K and V must be rank 4");

    const int64_t batch = query.size(0), mtp = query.size(1), q_heads = query.size(2);
    const int64_t dim = query.size(3);
    const int head_axis = layout == PA_LAYOUT_BSHD ? 2 : 1;
    const int token_axis = layout == PA_LAYOUT_BSHD ? 1 : 2;
    const int64_t kv_heads = key_cache.size(head_axis);
    const int64_t page_size = key_cache.size(token_axis);
    const int64_t value_dim = value_cache.size(layout == PA_LAYOUT_CUSTOM ? 2 : 3);
    TORCH_CHECK(q_heads > 0 && kv_heads > 0 && q_heads % kv_heads == 0,
                "PA query heads must be a positive multiple of KV heads");
    TORCH_CHECK(valid_head_dim(dim) && valid_head_dim(value_dim),
                "PA QK and V dimensions must each be 64, 128, 192 or 256");
    TORCH_CHECK(key_cache.size(3) == dim && (page_size == 64 || page_size == 128),
                "PA K must match the Q dimension and use 64-token or 128-token pages");
    TORCH_CHECK(value_cache.size(0) == key_cache.size(0) && value_cache.size(head_axis) == kv_heads &&
                    value_cache.size(layout == PA_LAYOUT_CUSTOM ? 3 : token_axis) == page_size,
                "PA K and V must have matching page counts, KV heads and page sizes");
    TORCH_CHECK(out.size(0) == batch && out.size(1) == mtp && out.size(2) == q_heads && out.size(3) == value_dim,
                "PA output must match Q batch/MTP/heads and V head dimension");
    TORCH_CHECK(block_tables.dim() == 2 && block_tables.size(0) == batch && seq_lens.dim() == 1 &&
                    seq_lens.size(0) == batch && block_tables.scalar_type() == at::kInt &&
                    seq_lens.scalar_type() == at::kInt,
                "PA expects int32 block_tables [batch, pages] and seq_lens [batch]");

    const auto out_dtype = out.scalar_type(), query_dtype = query.scalar_type(), cache_dtype = key_cache.scalar_type();
    const bool fp8 = cache_dtype == at::kFloat8_e5m2 || cache_dtype == at::kFloat8_e4m3fn;
    TORCH_CHECK(!fp8 || out_dtype == at::kBFloat16, "PA FP8 KV cache requires BF16 output");
    TORCH_CHECK(mtp <= 64 && q_heads / kv_heads <= 64 && mtp * (q_heads / kv_heads) <= 64,
                "PA supports at most 64 query rows per KV head");
    TORCH_CHECK((out_dtype == at::kHalf || out_dtype == at::kBFloat16) && value_cache.scalar_type() == cache_dtype &&
                    (fp8 || cache_dtype == out_dtype) &&
                    (query_dtype == out_dtype || (fp8 && query_dtype == cache_dtype)),
                "Unsupported PA output, query and KV dtype combination");

    const int64_t rows = mtp * q_heads / kv_heads;
    TORCH_CHECK(rows <= 32 || rows % 2 == 0, "PA with two Q tiles requires an even number of query rows");
    if (batch == 0 || mtp == 0)
        return;

    const c10::cuda::CUDAGuard guard(query.device());
    const auto *props = at::cuda::getCurrentDeviceProperties();
    const std::string arch_name(props->gcnArchName);
    const std::string arch = arch_name.substr(0, arch_name.find(':'));
    const bool use_gfx92a = arch == "gfx92a";
    const bool use_gfx936 = arch == "gfx936";
    const bool use_gfx938 = arch == "gfx938";
    const bool supports_e4m3 = use_gfx92a || use_gfx938;
    const bool supports_e5m2 = arch == "gfx928" || use_gfx936;
    const auto uses_fp8_format = [&](at::ScalarType dtype) {
        return query_dtype == dtype || cache_dtype == dtype || value_cache.scalar_type() == dtype;
    };
    TORCH_CHECK(!uses_fp8_format(at::kFloat8_e4m3fn) || supports_e4m3, "PA E4M3 requires gfx92a or gfx938, got ", arch);
    TORCH_CHECK(!uses_fp8_format(at::kFloat8_e5m2) || supports_e5m2, "PA E5M2 requires gfx928 or gfx936, got ", arch);

    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t workspace_bytes = 0;
    void *tmp_out_ptr = pa::runtime::get_workspace(query.device().index(), stream, &workspace_bytes);

    // Own normalized tensors until dispatch finishes launching on stream.
    const auto q = query.contiguous();
    const auto k = key_cache.contiguous();
    const auto v = value_cache.contiguous();
    const auto tables = block_tables.contiguous();
    const auto lengths = seq_lens.contiguous();
    torch::Tensor fallback_q;

    pa::DeviceInfo dev{};
    dev.device_id = query.device().index();
    dev.arch = pa::parse_arch(arch);
    dev.num_cus = props->multiProcessorCount;

    pa::ProblemDesc desc{};
    desc.layout = static_cast<pa::Layout>(layout);
    desc.out_dtype = to_pa_dtype(out_dtype);
    desc.query_dtype = to_pa_dtype(query_dtype);
    desc.cache_dtype = to_pa_dtype(cache_dtype);
    desc.batch = int(batch);
    desc.mtp = int(mtp);
    desc.q_heads = int(q_heads);
    desc.num_heads = int(mtp * q_heads);
    desc.num_kv_heads = int(kv_heads);
    desc.head_dim_qk = int(dim);
    desc.head_dim_v = int(value_dim);
    desc.page_size = int(page_size);
    desc.max_num_blocks_per_seq = int(block_tables.size(1));
    desc.reuse_kv = get_reusekv(desc.num_heads, desc.num_kv_heads);
    desc.window_size_left = window_size_left;
    desc.raw_window_right = window_size_right;
    desc.effective_window_right = is_causal ? 0 : window_size_right;
    desc.scale = static_cast<float>(scale);
    desc.is_causal = is_causal;
    desc.has_alibi = alibi_slopes.has_value();
    desc.has_sink = s_aux_.has_value();
    desc.sink_per_head = s_aux_.has_value() && s_aux_->size(0) == q_heads;
    desc.native_fp8 = cache_dtype == at::kFloat8_e4m3fn && supports_e4m3;
    desc.print_param = print_param;

    Paged_attention_params params{};
    params.layout = layout;
    params.head_dim_qk = desc.head_dim_qk;
    params.head_dim_v = desc.head_dim_v;
    params.page_size = desc.page_size;
    params.out_dtype = out_dtype;
    params.query_dtype = q.scalar_type();
    params.cache_dtype = cache_dtype;
    params.batch = desc.batch;
    params.mtp = desc.mtp;
    params.num_heads = desc.num_heads;
    params.num_kv_heads = desc.num_kv_heads;
    params.max_num_blocks_per_seq = desc.max_num_blocks_per_seq;
    params.window_size_left = desc.window_size_left;
    params.window_size_right = desc.effective_window_right;
    params.print_param = print_param;
    params.scale = desc.scale;
    params.num_cus = dev.num_cus;
    params.use_gfx936 = use_gfx936;
    params.native_fp8 = desc.native_fp8;
    params.q_scale = nullptr;
    params.k_scale = nullptr;
    params.v_scale = nullptr;
    if (alibi_slopes.has_value())
        params.alibi_slopes_ptr = alibi_slopes->data_ptr();
    if (s_aux_.has_value())
    {
        params.s_aux_ptr = s_aux_->data_ptr();
        params.sink_per_head = desc.sink_per_head;
    }
    params.reuse_kv = desc.reuse_kv;
    params.workspace_bytes = workspace_bytes;
    params.out_ptr = out.data_ptr();
    params.out_tmp = tmp_out_ptr;
    params.query_ptr = q.data_ptr();
    params.key_cache_ptr = k.data_ptr();
    params.value_cache_ptr = v.data_ptr();
    params.block_tables_ptr = tables.data_ptr<int>();
    params.seq_lens_ptr = lengths.data_ptr<int>();
    params.q_stride = int(q.stride(0));
    params.k_block_stride = int(k.stride(0));
    params.v_block_stride = int(v.stride(0));

    auto prepare_fallback_query = [&]() {
        if (query_dtype != out_dtype && !desc.native_fp8)
        {
            fallback_q = query.to(out_dtype).contiguous();
            params.query_ptr = fallback_q.data_ptr();
            params.q_stride = int(fallback_q.stride(0));
            params.query_dtype = fallback_q.scalar_type();
        }
    };

    pa::router::dispatch(desc, dev, params, prepare_fallback_query, stream);
}
