// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "workspace.h"
#include "core/config.h"

#include <c10/util/Exception.h>

#include <map>
#include <mutex>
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
