#include "perfuse_cuda_ops.h"
#include "gpu_compat.cuh"
#if defined(__HIP_PLATFORM_AMD__)
#include <hipblaslt/hipblaslt-ext.hpp>
#endif
#include "q5_k.cuh"
#include "cublaslt_plan.cuh"
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
#ifdef PERFUSE_NVJPEG
#include <nvjpeg.h>
#endif
#ifdef PERFUSE_LIBJPEG
#include <csetjmp>
#include <jpeglib.h>
#endif
#include <condition_variable>
#include <mutex>
#ifdef __linux__
#include <pthread.h>
#endif
#ifdef PERFUSE_LIBPNG
#include <png.h>
#endif
#ifdef PERFUSE_LIBWEBP
#include <webp/decode.h>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <atomic>
#include <cerrno>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }
void clear_error() { g_last_error.clear(); }

template<class F>
int32_t ffi_call(F fn) {
    clear_error();
    try {
        return fn();
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublasLt status " + std::to_string(static_cast<int>(st)));
    }
}

struct DeviceBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool owned = true;   // GPU-resident backing (false for non-resident / borrowed views)
    bool pooled = false; // Sub-allocated from WeightArena (freed with its owning slab)

    DeviceBuf() = default;
    ~DeviceBuf() { reset(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept
        : ptr(o.ptr), bytes(o.bytes), owned(o.owned), pooled(o.pooled) {
        o.ptr = nullptr;
        o.bytes = 0;
        o.owned = true;
        o.pooled = false;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            owned = o.owned;
            pooled = o.pooled;
            o.ptr = nullptr;
            o.bytes = 0;
            o.owned = true;
            o.pooled = false;
        }
        return *this;
    }

    static DeviceBuf view(void* dev_ptr, size_t nbytes) {
        DeviceBuf b;
        b.ptr = dev_ptr;
        b.bytes = nbytes;
        b.owned = false;
        b.pooled = false;
        return b;
    }

    static DeviceBuf pooled_view(void* dev_ptr, size_t nbytes) {
        DeviceBuf b;
        b.ptr = dev_ptr;
        b.bytes = nbytes;
        b.owned = true;
        b.pooled = true;
        return b;
    }

    void reset() {
        if (ptr != nullptr) {
            if (owned && !pooled) cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
            owned = true;
            pooled = false;
        }
    }

    // Returns true if underlying pointer was reallocated (invalidating captured CUDA graphs).
    bool ensure(size_t need_bytes) {
        if (owned && !pooled && need_bytes <= bytes) return false;
        reset();
        if (need_bytes > 0) {
            const cudaError_t rc = cudaMalloc(&ptr, need_bytes);
            // Clear non-sticky OOM from thread-local CUDA error state before throwing so
            // post-failure health checks and subsequent smaller rounds do not fail on a stale OOM.
            if (rc == cudaErrorMemoryAllocation && cudaPeekAtLastError() == rc) {
                (void)cudaGetLastError();
            }
            check_cuda(rc, "cudaMalloc");
            bytes = need_bytes;
            owned = true;
            pooled = false;
        }
        return true;
    }

    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

// Contiguous GPU slab pool for permanent model weights, avoiding tens of
// thousands of small cudaMalloc calls and sub-allocator VRAM fragmentation.
struct WeightArena {
    static constexpr size_t ALIGN = 256;
    static constexpr size_t MIN_SLAB_BYTES = 4ULL << 20;
    static constexpr size_t MAX_SLAB_BYTES = 32ULL << 20;
    static constexpr size_t MAX_TENSOR_BYTES = 8ULL << 20;

    std::vector<DeviceBuf> slabs;
    uint8_t* cur_base = nullptr;
    size_t cur_cap = 0;
    size_t cur_used = 0;

    bool can_alloc(size_t bytes) const noexcept {
        return bytes > 0 && bytes <= MAX_TENSOR_BYTES;
    }

    DeviceBuf try_alloc(size_t bytes, size_t fixed_slab_bytes = 0) {
        const size_t aligned = (bytes + ALIGN - 1) & ~(ALIGN - 1);
        if (!cur_base || cur_cap - cur_used < aligned) {
            const size_t grow_cap = fixed_slab_bytes ? fixed_slab_bytes : std::min<size_t>(
                MAX_SLAB_BYTES,
                MIN_SLAB_BYTES << std::min<size_t>(slabs.size(), 3));
            const size_t slab_bytes = std::max(grow_cap, aligned);
            void* slab_ptr = nullptr;
            const cudaError_t rc = cudaMalloc(&slab_ptr, slab_bytes);
            if (rc == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                return DeviceBuf{};
            }
            check_cuda(rc, "cudaMalloc weight slab");
            DeviceBuf slab;
            slab.ptr = slab_ptr;
            slab.bytes = slab_bytes;
            slabs.push_back(std::move(slab));
            cur_base = slabs.back().as<uint8_t>();
            cur_cap = slab_bytes;
            cur_used = 0;
        }
        uint8_t* dst = cur_base + cur_used;
        cur_used += aligned;
        return DeviceBuf::pooled_view(dst, bytes);
    }

    void reset() noexcept {
        slabs.clear();
        cur_base = nullptr;
        cur_cap = 0;
        cur_used = 0;
    }
};

struct PinnedBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void reset() {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    void ensure(size_t need_bytes) {
        if (need_bytes <= bytes) return;
        reset();
        if (need_bytes > 0) {
            check_cuda(cudaMallocHost(&ptr, need_bytes), "cudaMallocHost");
            bytes = need_bytes;
        }
    }

    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

#include "cohere.cuh"

struct GemmKey {
    int m;
    int n;
    int k;
    int accum;
    enum Kind { Dense, Prefill, Stable, Fp8, Bias, GeluBias, FloatOutput, Int8, Int8SplitK } kind;

    bool operator==(const GemmKey& o) const {
        return m == o.m && n == o.n && k == o.k && accum == o.accum && kind == o.kind;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        size_t h = static_cast<size_t>(k.m);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.n);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.k);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.accum);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.kind);
        return h;
    }
};

struct GemmPlan : perfuse::CublasLtPlan {
    enum Kernel { Library, ResidualBf16, SmallFp8, RepeatTile } kernel = Library;
};

#if defined(__HIP_PLATFORM_AMD__)
constexpr int stable_tile_rows = 16;

struct GemmCache : std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> {
    hipStream_t owner_stream = nullptr;
};

inline size_t rocm_dtype_bytes(hipDataType dtype) noexcept {
    switch (dtype) {
        case HIP_R_8I:
            return 1;
        case HIP_R_16F:
        case HIP_R_16BF:
            return 2;
        case HIP_R_32F:
        case HIP_R_32I:
            return 4;
        default:
            return 0;
    }
}

hipblasLtMatmulAlgo_t select_rocm_gemm_algo(
    hipblasLtHandle_t lt,
    hipStream_t owner_stream,
    const GemmPlan& plan,
    hipblasLtMatmulPreference_t pref,
    size_t workspace,
    hipDataType dtype,
    hipDataType output_type,
    const GemmKey& key,
    bool has_bias
) {
    const bool split_k = key.kind == GemmKey::Int8SplitK;
    const bool int8 = split_k || key.kind == GemmKey::Int8;
    const size_t in_elem = rocm_dtype_bytes(dtype);
    const size_t out_elem = rocm_dtype_bytes(output_type);
    const bool positive_dims = key.m > 0 && key.n > 0 && key.k > 0;
    const int64_t ops = positive_dims
        ? static_cast<int64_t>(key.m) * static_cast<int64_t>(key.n) * static_cast<int64_t>(key.k)
        : 0;

    auto align256 = [](size_t v) noexcept -> size_t {
        return (v + 255ULL) & ~size_t(255);
    };
    constexpr size_t MAX_TUNE_SCRATCH_BYTES = 256ULL * 1024ULL * 1024ULL;
    size_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
    bool scratch_fits = false;
    if (positive_dims && in_elem > 0 && out_elem > 0) {
        a_bytes = align256(static_cast<size_t>(key.n) * static_cast<size_t>(key.k) * in_elem);
        b_bytes = align256(static_cast<size_t>(key.m) * static_cast<size_t>(key.k) * in_elem);
        const size_t c_batches = split_k ? 2ULL : 1ULL;
        c_bytes = align256(c_batches * static_cast<size_t>(key.m) * static_cast<size_t>(key.n) * out_elem);
        scratch_fits = a_bytes <= MAX_TUNE_SCRATCH_BYTES && b_bytes <= MAX_TUNE_SCRATCH_BYTES &&
            c_bytes <= MAX_TUNE_SCRATCH_BYTES && (a_bytes + b_bytes + c_bytes) > 0 &&
            (a_bytes + b_bytes + c_bytes) <= MAX_TUNE_SCRATCH_BYTES;
    }
    bool want_tune = !has_bias && scratch_fits && key.m >= 128 && ops >= (1LL << 26);
    if (want_tune && owner_stream != nullptr) {
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(owner_stream, &cap_st) != hipSuccess ||
            cap_st != hipStreamCaptureStatusNone) {
            want_tune = false;
        }
    }

    struct TunedAlgoKey {
        int device;
        int dtype;
        int output_type;
        bool has_bias;
        size_t workspace;
        GemmKey key;
        bool operator==(const TunedAlgoKey& o) const {
            return device == o.device && dtype == o.dtype && output_type == o.output_type &&
                   has_bias == o.has_bias && workspace == o.workspace && key == o.key;
        }
    };
    struct TunedAlgoKeyHash {
        size_t operator()(const TunedAlgoKey& k) const {
            size_t h = GemmKeyHash{}(k.key);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.device);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.dtype);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.output_type);
            h = h * 1315423911ULL ^ static_cast<size_t>(k.has_bias);
            h = h * 1315423911ULL ^ k.workspace;
            return h;
        }
    };
    static std::mutex algo_cache_mu;
    static std::unordered_map<TunedAlgoKey, hipblasLtMatmulAlgo_t, TunedAlgoKeyHash> algo_cache;
    int dev_id = 0;
    const bool have_dev = (hipGetDevice(&dev_id) == hipSuccess);
    const TunedAlgoKey cache_key{dev_id, static_cast<int>(dtype), static_cast<int>(output_type),
                                 has_bias, workspace, key};
    if (want_tune && have_dev) {
        std::lock_guard<std::mutex> lk(algo_cache_mu);
        auto it = algo_cache.find(cache_key);
        if (it != algo_cache.end()) {
            return it->second;
        }
    }

    constexpr int MAX_HEURS = 16;
    const int req = want_tune ? MAX_HEURS : 1;
    hipblasLtMatmulHeuristicResult_t heurs[MAX_HEURS]{};
    int returned = 0;
    check_cublas(hipblasLtMatmulAlgoGetHeuristic(
        lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
        pref, req, heurs, &returned), "GetHeuristic");
    returned = std::min(returned, req);

    int valid_idx[MAX_HEURS];
    int num_valid = 0;
    size_t max_ws = 0;
    for (int i = 0; i < returned; ++i) {
        if (heurs[i].state == HIPBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= workspace) {
            valid_idx[num_valid++] = i;
            max_ws = std::max(max_ws, heurs[i].workspaceSize);
        }
    }
    if (num_valid == 0) {
        throw std::runtime_error("cublasLt found no heuristic algorithm for dense GEMM");
    }

    hipblasLtMatmulAlgo_t best_algo = heurs[valid_idx[0]].algo;
    if (!want_tune || num_valid <= 1) {
        return best_algo;
    }

    const size_t ws_bytes = align256(max_ws);
    if (ws_bytes > MAX_TUNE_SCRATCH_BYTES || (a_bytes + b_bytes + c_bytes + ws_bytes) > MAX_TUNE_SCRATCH_BYTES) {
        return best_algo;
    }
    const size_t total_bytes = a_bytes + b_bytes + c_bytes + ws_bytes;

    // Drain only the caller's compute stream (never hipDeviceSynchronize()) so
    // in-flight compute kernels do not contend with candidate timing while
    // keeping concurrent H2D transfer streams overlapped. Propagate any error.
    if (owner_stream != nullptr) {
        check_cuda(hipStreamSynchronize(owner_stream), "synchronize GEMM owner stream");
    }

    struct TuneResources {
        hipStreamCaptureMode saved_mode = hipStreamCaptureModeGlobal;
        bool mode_swapped = false;
        void* scratch = nullptr;
        hipStream_t stream = nullptr;
        hipEvent_t e0 = nullptr;
        hipEvent_t e1 = nullptr;

        ~TuneResources() {
            if (scratch && stream) (void)hipFreeAsync(scratch, stream);
            if (stream) (void)hipStreamSynchronize(stream);
            if (e1) (void)hipEventDestroy(e1);
            if (e0) (void)hipEventDestroy(e0);
            if (stream) (void)hipStreamDestroy(stream);
            if (mode_swapped) (void)hipThreadExchangeStreamCaptureMode(&saved_mode);
        }
    } res;

    auto clear_if_err = [](hipError_t rc) noexcept {
        if (rc != hipSuccess && hipPeekAtLastError() == rc) {
            (void)hipGetLastError();
        }
    };

    res.saved_mode = hipStreamCaptureModeRelaxed;
    if (hipThreadExchangeStreamCaptureMode(&res.saved_mode) == hipSuccess) {
        res.mode_swapped = true;
    }

    hipError_t rc = hipStreamCreateWithFlags(&res.stream, hipStreamNonBlocking);
    if (rc != hipSuccess ||
        (rc = hipMallocAsync(&res.scratch, total_bytes, res.stream)) != hipSuccess ||
        (rc = hipEventCreate(&res.e0)) != hipSuccess ||
        (rc = hipEventCreate(&res.e1)) != hipSuccess ||
        (rc = hipMemsetAsync(res.scratch, 0, total_bytes, res.stream)) != hipSuccess) {
        clear_if_err(rc);
        return best_algo;
    }

    auto* base = static_cast<uint8_t*>(res.scratch);
    void* a_ptr = base;
    void* b_ptr = base + a_bytes;
    void* c_ptr = base + a_bytes + b_bytes;
    void* ws_ptr = max_ws > 0 ? (base + a_bytes + b_bytes + c_bytes) : nullptr;

    const int32_t alpha_i = 1;
    const int32_t beta_i = key.accum ? 1 : 0;
    const float alpha_f = 1.0f;
    const float beta_f = key.accum ? 1.0f : 0.0f;
    const void* alpha_ptr = int8 ? static_cast<const void*>(&alpha_i) : static_cast<const void*>(&alpha_f);
    const void* beta_ptr = int8 ? static_cast<const void*>(&beta_i) : static_cast<const void*>(&beta_f);

    constexpr int TUNE_ITERS = 3;
    float best_ms = 1e30f;
    for (int vi = 0; vi < num_valid; ++vi) {
        const auto& cand = heurs[valid_idx[vi]];
        auto run_once = [&]() {
            return hipblasLtMatmul(
                lt, plan.op_desc, alpha_ptr,
                a_ptr, plan.a_desc, b_ptr, plan.b_desc, beta_ptr,
                c_ptr, plan.c_desc, c_ptr, plan.c_desc,
                &cand.algo, ws_ptr, max_ws, res.stream);
        };
        if (run_once() != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            continue;
        }
        if ((rc = hipStreamSynchronize(res.stream)) != hipSuccess ||
            (rc = hipEventRecord(res.e0, res.stream)) != hipSuccess) {
            clear_if_err(rc);
            break;
        }
        bool ok = true;
        for (int it = 0; it < TUNE_ITERS; ++it) {
            if (run_once() != HIPBLAS_STATUS_SUCCESS) {
                (void)hipGetLastError();
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        if ((rc = hipEventRecord(res.e1, res.stream)) != hipSuccess ||
            (rc = hipEventSynchronize(res.e1)) != hipSuccess) {
            clear_if_err(rc);
            break;
        }
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, res.e0, res.e1) == hipSuccess && ms > 0.0f && ms < best_ms) {
            best_ms = ms;
            best_algo = cand.algo;
        }
    }
    if (have_dev && best_ms < 1e30f) {
        std::lock_guard<std::mutex> lk(algo_cache_mu);
        return algo_cache.emplace(cache_key, best_algo).first->second;
    }
    return best_algo;
}
#else
using GemmCache = std::unordered_map<GemmKey, GemmPlan, GemmKeyHash>;
#endif

#if !defined(__HIP_PLATFORM_AMD__)
#include "stable_gemm.cuh"
#endif

const GemmPlan& dense_plan(GemmCache& cache, cublasLtHandle_t lt, size_t workspace,
                           cudaDataType_t dtype, const GemmKey& key, const void* bias = nullptr) {
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    GemmPlan plan;
    const bool split_k = key.kind == GemmKey::Int8SplitK;
    const bool int8 = split_k || key.kind == GemmKey::Int8;
    check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, int8 ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F,
                                           int8 ? CUDA_R_32I : CUDA_R_32F), "MatmulDescCreate");
    auto set = [&](auto attr, auto value) {
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, attr, &value, sizeof(value)), "set projection attribute");
    };
    set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    if (bias) {
        set(CUBLASLT_MATMUL_DESC_EPILOGUE, key.kind == GemmKey::GeluBias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_BIAS);
        set(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, dtype);
        set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias);
    }
    if (split_k && (key.k & 31)) {
        throw std::runtime_error("INT8 split-K requires 16-byte aligned halves");
    }
    const int k_part = split_k ? key.k / 2 : key.k;
    int rows = key.m;
#if defined(__HIP_PLATFORM_AMD__)
    // Even a single hipBLASLt kernel can rotate its K traversal between row
    // tiles. Batch independent decode tiles over the padded scratch rows.
    if (key.kind == GemmKey::Stable) rows = stable_tile_rows;
#endif
    check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, dtype, k_part, key.n, key.k), "LayoutA");
    check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, dtype, k_part, rows, key.k), "LayoutB");
    const auto output_type = int8 ? CUDA_R_32I : key.kind == GemmKey::FloatOutput ? CUDA_R_32F : dtype;
    check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, output_type, key.n, rows, key.n), "LayoutC");
    if (split_k || key.m > rows) {
        const int batch = split_k ? 2 : (key.m + rows - 1) / rows;
        auto set_batch = [&](cublasLtMatrixLayout_t desc, int64_t stride) {
            check_cublas(cublasLtMatrixLayoutSetAttribute(
                desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)), "LayoutBatchCount");
            check_cublas(cublasLtMatrixLayoutSetAttribute(
                desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)), "LayoutBatchStride");
        };
        set_batch(plan.a_desc, split_k ? k_part : 0);
        set_batch(plan.b_desc, split_k ? k_part : int64_t(rows) * key.k);
        set_batch(plan.c_desc, int64_t(rows) * key.n);
    }

    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
    std::unique_ptr<std::remove_pointer_t<cublasLtMatmulPreference_t>, decltype(&cublasLtMatmulPreferenceDestroy)>
        guard(pref, cublasLtMatmulPreferenceDestroy);
    check_cublas(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)), "PrefWorkspace");
    if (key.kind == GemmKey::Prefill || key.kind == GemmKey::Stable) {
        // Split-K changes the reduction order when prefix reuse changes the row count.
#if !defined(__HIP_PLATFORM_AMD__)
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)), "PrefReduction");
#endif
    }
#if defined(__HIP_PLATFORM_AMD__)
    if (key.kind == GemmKey::Stable && key.m > rows) {
        // Batch count alone can change the heuristic's split-K choice.
        auto single = key;
        single.m = rows;
        plan.algo = dense_plan(cache, lt, workspace, dtype, single).algo;
        const float alpha = 1.f, beta = key.accum ? 1.f : 0.f;
        size_t required = 0;
        const auto status = hipblaslt_ext::matmulIsAlgoSupported(
            lt, plan.op_desc, &alpha, plan.a_desc, plan.b_desc, &beta,
            plan.c_desc, plan.c_desc, plan.algo, required);
        if (status == HIPBLAS_STATUS_INVALID_VALUE || status == HIPBLAS_STATUS_NOT_SUPPORTED ||
            (status == HIPBLAS_STATUS_SUCCESS && required > workspace)) {
            plan.kernel = GemmPlan::RepeatTile;
        } else {
            check_cublas(status, "batched projection algorithm");
        }
    } else {
        plan.algo = select_rocm_gemm_algo(lt, cache.owner_stream, plan, pref, workspace, dtype, output_type, key, bias != nullptr);
    }
#else
    cublasLtMatmulHeuristicResult_t best{};
    // Disabling split-K alone still lets cuBLASLt change the reduction order.
    // Retune tile sizes within the algorithm family used for decode.
    if (key.kind == GemmKey::Stable && key.m > 16) {
        auto reference = key;
        reference.m = 16;
        best.algo = dense_plan(cache, lt, workspace, dtype, reference).algo;
        const uint32_t mode = CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID;
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_SEARCH_MODE, &mode, sizeof(mode)), "PrefSearchMode");
    }
    int returned = 0;
    check_cublas(cublasLtMatmulAlgoGetHeuristic(
        lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
        pref, 1, &best, &returned), "GetHeuristic");
    if (!returned || best.state != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLt found no heuristic algorithm for dense GEMM");
    }
    plan.algo = best.algo;
    if (key.kind == GemmKey::Stable && dtype == CUDA_R_16BF)
        tune_stable_gemm(lt, plan, workspace, key);
#endif
    return cache.emplace(key, std::move(plan)).first->second;
}

// ============================================================================
// High-Bandwidth Vectorized + SM 8.9 Tensor Core Custom CUDA Kernels
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v, unsigned mask) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset);
    }
    return v;
}

template<class T>
__device__ __forceinline__ uint32_t pair_bits(T a, T b) {
    if constexpr (std::is_same_v<T, __half>) {
        return __half_as_ushort(a) | (uint32_t(__half_as_ushort(b)) << 16);
    } else {
        return __bfloat16_as_ushort(a) | (uint32_t(__bfloat16_as_ushort(b)) << 16);
    }
}

#include "qwen4_mma.cuh"

template<class T>
__device__ __forceinline__ void mma_m16n8k16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    if constexpr (std::is_same_v<T, __half>) {
        qwen4::mma_m16n8k16_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    } else {
        qwen4::mma_m16n8k16_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
    }
}

struct alignas(16) Bf16x8 {
    __nv_bfloat162 v[4];
};

struct alignas(16) F16x8 { __half2 v[4]; };
template<class T> using Pack8 = std::conditional_t<std::is_same_v<T, __half>, F16x8, Bf16x8>;
__device__ inline float2 unpack2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ inline float2 unpack2(__half2 v) { return __half22float2(v); }
template<class T>
__device__ inline auto pack2(float a, float b) {
    if constexpr (std::is_same_v<T, __half>) return __floats2half2_rn(a, b);
    else return __floats2bfloat162_rn(a, b);
}

__global__ void embedding_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const uint32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int total_tokens,
    int hidden_size,
    uint32_t* __restrict__ amax_slots = nullptr,
    int num_amax_slots = 0,
    const uint32_t* __restrict__ prev_sampled_tokens = nullptr
) {
    int t = blockIdx.x;
    if (t >= total_tokens) return;
    if (t == 0 && amax_slots != nullptr) {
        for (int s = threadIdx.x; s < num_amax_slots; s += blockDim.x) {
            amax_slots[s] = 0u;
        }
    }
    // A negative ID selects a result from the preceding step on this stream.
    int32_t id = static_cast<int32_t>(token_ids[t]);
    uint32_t tid = id < 0 ? prev_sampled_tokens[~id] : token_ids[t];
    const __nv_bfloat16* src = embed_table + static_cast<size_t>(tid) * hidden_size;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * hidden_size;

    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

// Zero-barrier 1-warp register-resident RMSNorm for H == 1024 (Qwen3-0.6B).
__global__ void rmsnorm_h1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int rows,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x; // 0..31

    const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * 1024);
    const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);
    Bf16x8* ov = reinterpret_cast<Bf16x8*>(out + static_cast<size_t>(row) * 1024);

    Bf16x8 xp[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int vi = lane + v * 32;
        xp[v] = xv[vi];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[v].v[k]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float scale = rsqrtf(sum_sq * (1.0f / 1024.0f) + eps);

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int vi = lane + v * 32;
        Bf16x8 wp = wv[vi];
        Bf16x8 op;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[v].v[k]);
            __nv_bfloat162 n2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
            op.v[k] = __hmul2(n2, wp.v[k]);
        }
        ov[vi] = op;
    }
}

template<bool QueryEnds = false>
__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int hidden_size,
    float eps,
    const uint32_t* __restrict__ indices = nullptr
) {
    int s = blockIdx.x;
    if (s >= rows) return;
    int row = indices ? static_cast<int>(indices[s]) - int(QueryEnds) : s;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(s) * hidden_size;

    float sum_sq = 0.0f;
    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x_row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 pack = xv[i];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(pack.v[k]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            float v = __bfloat162float(x_row[d]);
            sum_sq += v * v;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x_row);
        const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);
        Bf16x8* ov = reinterpret_cast<Bf16x8*>(out_row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 xp = xv[i];
            Bf16x8 wp = wv[i];
            Bf16x8 op;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp.v[k]);
                __nv_bfloat162 n2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
                op.v[k] = __hmul2(n2, wp.v[k]);
            }
            ov[i] = op;
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[d]) * scale);
            out_row[d] = __hmul(normed, weight[d]);
        }
    }
}

// High-bandwidth vectorized uint4 BF16 small-M GEMV (M in 1..4, K % 8 == 0).
template <int M_VAL, bool ACCUM>
__global__ void gemv_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    X += size_t(blockIdx.y) * M_VAL * K;
    Y += size_t(blockIdx.y) * M_VAL * N;
    int k_vecs = K >> 3;
    const Bf16x8* w_row = reinterpret_cast<const Bf16x8*>(W + static_cast<size_t>(n) * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k_vecs; i += 32) {
        Bf16x8 w8 = w_row[i];
        float2 wf0 = __bfloat1622float2(w8.v[0]);
        float2 wf1 = __bfloat1622float2(w8.v[1]);
        float2 wf2 = __bfloat1622float2(w8.v[2]);
        float2 wf3 = __bfloat1622float2(w8.v[3]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 x8 = x_row[i];
            float2 xf0 = __bfloat1622float2(x8.v[0]);
            float2 xf1 = __bfloat1622float2(x8.v[1]);
            float2 xf2 = __bfloat1622float2(x8.v[2]);
            float2 xf3 = __bfloat1622float2(x8.v[3]);
            acc[m] += xf0.x * wf0.x + xf0.y * wf0.y
                    + xf1.x * wf1.x + xf1.y * wf1.y
                    + xf2.x * wf2.x + xf2.y * wf2.y
                    + xf3.x * wf3.x + xf3.y * wf3.y;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * N + n;
            if (ACCUM) {
                sum += __bfloat162float(Y[out_idx]);
            }
            Y[out_idx] = __float2bfloat16(sum);
        }
    }
}

// Fused Gate+Up GEMV + SiLU*Up for M in 1..4 (eliminates separate silu kernel & gate_up HBM writes).
template <int M_VAL>
__global__ void fused_gate_up_silu_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate_up, // [2*I, K]
    __nv_bfloat16* __restrict__ Y,               // [M, I]
    int I,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= I) return;

    int k_vecs = K >> 3;
    const Bf16x8* wg_row = reinterpret_cast<const Bf16x8*>(W_gate_up + static_cast<size_t>(n) * K);
    const Bf16x8* wu_row = reinterpret_cast<const Bf16x8*>(W_gate_up + static_cast<size_t>(I + n) * K);

    float g_acc[M_VAL];
    float u_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int i = lane; i < k_vecs; i += 32) {
        Bf16x8 wg8 = wg_row[i];
        Bf16x8 wu8 = wu_row[i];
        float2 gf0 = __bfloat1622float2(wg8.v[0]), gf1 = __bfloat1622float2(wg8.v[1]);
        float2 gf2 = __bfloat1622float2(wg8.v[2]), gf3 = __bfloat1622float2(wg8.v[3]);
        float2 uf0 = __bfloat1622float2(wu8.v[0]), uf1 = __bfloat1622float2(wu8.v[1]);
        float2 uf2 = __bfloat1622float2(wu8.v[2]), uf3 = __bfloat1622float2(wu8.v[3]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 x8 = x_row[i];
            float2 xf0 = __bfloat1622float2(x8.v[0]), xf1 = __bfloat1622float2(x8.v[1]);
            float2 xf2 = __bfloat1622float2(x8.v[2]), xf3 = __bfloat1622float2(x8.v[3]);
            g_acc[m] += xf0.x * gf0.x + xf0.y * gf0.y + xf1.x * gf1.x + xf1.y * gf1.y
                      + xf2.x * gf2.x + xf2.y * gf2.y + xf3.x * gf3.x + xf3.y * gf3.y;
            u_acc[m] += xf0.x * uf0.x + xf0.y * uf0.y + xf1.x * uf1.x + xf1.y * uf1.y
                      + xf2.x * uf2.x + xf2.y * uf2.y + xf3.x * uf3.x + xf3.y * uf3.y;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float g = warp_reduce_sum(g_acc[m]);
        float u = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
            float gf = __bfloat162float(__float2bfloat16(g));
            float uf = __bfloat162float(__float2bfloat16(u));
            float silu_g = gf / (1.0f + expf(-gf));
            Y[static_cast<size_t>(m) * I + n] = __float2bfloat16(silu_g * uf);
        }
    }
}

// Fused Decode QK-Norm + RoPE + Paged KV Scatter + GQA-Grouped PagedAttention (head_dim == 128).
// Eliminates separate rope_cache kernel launch, halves KV cache reads by sharing K/V across GQA heads,
// uses compile-time bitshift for block_size==16, branch-free past-KV loop, and low-register on-the-fly unpack.
// Grid: (B, num_kv_heads), Block: NUM_HW * 16 threads (16 lanes/half-warp x 8 dims/lane = 128).
template <int NUM_HW, int GQA_RATIO, int BLK_SHIFT>
__global__ void fused_rope_gqa_decode_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ cos_cache,
    const __nv_bfloat16* __restrict__ sin_cache,
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    int num_heads,
    int num_kv_heads,
    int block_size,
    int max_blocks_per_seq,
    float eps,
    uint32_t* __restrict__ amax_out = nullptr
) {
    const int s = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int tid = threadIdx.x;
    const int sw = tid >> 4;       // 0 .. NUM_HW-1
    const int slane = tid & 15;    // 0 .. 15
    const unsigned half_mask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;

    const int q_dim = num_heads * 128;
    const int kv_dim = num_kv_heads * 128;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const uint32_t pos = positions[s];
    const int ctx_len = static_cast<int>(context_lens[s]);

    const __nv_bfloat16* qkv_row = qkv_buf + static_cast<size_t>(s) * qkv_stride;
    const __nv_bfloat16* cos_row = cos_cache + static_cast<size_t>(pos) * 64;
    const __nv_bfloat16* sin_row = sin_cache + static_cast<size_t>(pos) * 64;

    __shared__ float s_q[GQA_RATIO][128];
    __shared__ alignas(16) __nv_bfloat16 s_k_cur[128];
    __shared__ alignas(16) __nv_bfloat16 s_v_cur[128];
    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Phase 1: Parallel QK-Norm + RoPE + KV Cache scatter across the first (GQA_RATIO + 2) half-warps.
    if (sw < GQA_RATIO) {
        int qh = kv_h * GQA_RATIO + sw;
        const __nv_bfloat16* q_src = qkv_row + qh * 128;
        float a_vals[4], b_vals[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            a_vals[k] = __bfloat162float(q_src[j]);
            b_vals[k] = __bfloat162float(q_src[j + 64]);
            sum_sq += a_vals[k] * a_vals[k] + b_vals[k] * b_vals[k];
        }
        sum_sq = half_warp_reduce_sum(sum_sq, half_mask);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(a_vals[k] * inv_rms), q_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(b_vals[k] * inv_rms), q_norm_w[j + 64]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            float qr0 = __bfloat162float(__float2bfloat16(af * cf - bf * sf));
            float qr1 = __bfloat162float(__float2bfloat16(bf * cf + af * sf));
            s_q[sw][j]      = qr0 * attn_scale;
            s_q[sw][j + 64] = qr1 * attn_scale;
        }
    } else if (sw == GQA_RATIO) {
        const __nv_bfloat16* k_src = qkv_row + q_dim + kv_h * 128;
        int slot = slot_mapping[s];
        int phys_blk = (BLK_SHIFT > 0) ? (slot >> BLK_SHIFT) : (slot / block_size);
        int blk_off  = (BLK_SHIFT > 0) ? (slot & ((1 << BLK_SHIFT) - 1)) : (slot % block_size);
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * 128;
        __nv_bfloat16* k_dst = k_cache + kv_base;

        float a_vals[4], b_vals[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            a_vals[k] = __bfloat162float(k_src[j]);
            b_vals[k] = __bfloat162float(k_src[j + 64]);
            sum_sq += a_vals[k] * a_vals[k] + b_vals[k] * b_vals[k];
        }
        sum_sq = half_warp_reduce_sum(sum_sq, half_mask);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(a_vals[k] * inv_rms), k_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(b_vals[k] * inv_rms), k_norm_w[j + 64]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            __nv_bfloat16 kr0 = __float2bfloat16(af * cf - bf * sf);
            __nv_bfloat16 kr1 = __float2bfloat16(bf * cf + af * sf);
            k_dst[j]        = kr0;
            k_dst[j + 64]   = kr1;
            s_k_cur[j]      = kr0;
            s_k_cur[j + 64] = kr1;
        }
    } else if (sw == GQA_RATIO + 1) {
        const __nv_bfloat16* v_src = qkv_row + q_dim + kv_dim + kv_h * 128;
        int slot = slot_mapping[s];
        int phys_blk = (BLK_SHIFT > 0) ? (slot >> BLK_SHIFT) : (slot / block_size);
        int blk_off  = (BLK_SHIFT > 0) ? (slot & ((1 << BLK_SHIFT) - 1)) : (slot % block_size);
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * 128;
        Bf16x8 vp = reinterpret_cast<const Bf16x8*>(v_src)[slane];
        reinterpret_cast<Bf16x8*>(v_cache + kv_base)[slane] = vp;
        reinterpret_cast<Bf16x8*>(s_v_cur)[slane] = vp;
    }
    __syncthreads();

    // Phase 2: All NUM_HW half-warps attend over 0..ctx_len-1 for ALL GQA_RATIO heads, sharing K/V loads!
    float q_reg[GQA_RATIO][8];
    float acc[GQA_RATIO][8];
    float m_max[GQA_RATIO];
    float l_sum[GQA_RATIO];
    #pragma unroll
    for (int g = 0; g < GQA_RATIO; ++g) {
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[g][i] = s_q[g][slane * 8 + i];
            acc[g][i] = 0.0f;
        }
    }

    auto attend_one = [&](const Bf16x8& k_pack, const Bf16x8& v_pack) {
        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 k2 = __bfloat1622float2(k_pack.v[k]);
                dot = fmaf(q_reg[g][2 * k], k2.x, dot);
                dot = fmaf(q_reg[g][2 * k + 1], k2.y, dot);
            }
            float score = half_warp_reduce_sum(dot, half_mask);
            float m_new = fmaxf(m_max[g], score);
            float alpha = (m_max[g] == -INFINITY) ? 0.0f : __expf(m_max[g] - m_new);
            float p = __expf(score - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = m_new;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 v2 = __bfloat1622float2(v_pack.v[k]);
                acc[g][2 * k]     = fmaf(acc[g][2 * k], alpha, p * v2.x);
                acc[g][2 * k + 1] = fmaf(acc[g][2 * k + 1], alpha, p * v2.y);
            }
        }
    };

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const int past_len = ctx_len - 1;
    for (int kv_pos = sw; kv_pos < past_len; kv_pos += NUM_HW) {
        int phys_blk = (BLK_SHIFT > 0) ? seq_blocks[kv_pos >> BLK_SHIFT] : seq_blocks[kv_pos / block_size];
        int blk_off  = (BLK_SHIFT > 0) ? (kv_pos & ((1 << BLK_SHIFT) - 1)) : (kv_pos % block_size);
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * 128;
        Bf16x8 k_pack = reinterpret_cast<const Bf16x8*>(k_cache + kv_base)[slane];
        Bf16x8 v_pack = reinterpret_cast<const Bf16x8*>(v_cache + kv_base)[slane];
        attend_one(k_pack, v_pack);
    }
    if (sw == 0) {
        Bf16x8 k_pack = reinterpret_cast<const Bf16x8*>(s_k_cur)[slane];
        Bf16x8 v_pack = reinterpret_cast<const Bf16x8*>(s_v_cur)[slane];
        attend_one(k_pack, v_pack);
    }

    // Phase 3: Merge across NUM_HW half-warps one head at a time to keep shared memory tiny.
    __shared__ float s_m[NUM_HW];
    __shared__ float s_l[NUM_HW];
    __shared__ float s_acc[NUM_HW][128];

    float blk_amax = 0.0f;
    #pragma unroll
    for (int g = 0; g < GQA_RATIO; ++g) {
        if (slane == 0) {
            s_m[sw] = m_max[g];
            s_l[sw] = l_sum[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_acc[sw][slane * 8 + i] = acc[g][i];
        }
        __syncthreads();

        if (tid < 128) {
            float g_max = -INFINITY;
            #pragma unroll
            for (int i = 0; i < NUM_HW; ++i) g_max = fmaxf(g_max, s_m[i]);
            float g_l = 0.0f;
            float g_val = 0.0f;
            #pragma unroll
            for (int i = 0; i < NUM_HW; ++i) {
                if (s_l[i] > 0.0f) {
                    float w = __expf(s_m[i] - g_max);
                    g_l += s_l[i] * w;
                    g_val += s_acc[i][tid] * w;
                }
            }
            float out_f = (g_l > 0.0f) ? (g_val / g_l) : 0.0f;
            __nv_bfloat16 out_bf = __float2bfloat16(out_f);
            int qh = kv_h * GQA_RATIO + g;
            __nv_bfloat16* out_ptr = attn_out + (static_cast<size_t>(s) * num_heads + qh) * 128;
            out_ptr[tid] = out_bf;
            if (amax_out != nullptr) {
                blk_amax = fmaxf(blk_amax, fabsf(__bfloat162float(out_bf)));
            }
        }
        if (g + 1 < GQA_RATIO) {
            __syncthreads();
        }
    }
    if (amax_out != nullptr) {
        // Reduce blk_amax across threads 0..127 (4 warps) and issue 1 atomicMax per block!
        __shared__ float s_amax[4];
        if (tid < 128) {
            float wm = blk_amax;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, o));
            if ((tid & 31) == 0) s_amax[tid >> 5] = wm;
        }
        __syncthreads();
        if (tid == 0) {
            float m = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
            atomicMax(amax_out, __float_as_uint(m));
        }
    }
}

#include "dense_kv.cuh"

// General Prefill/Mixed-Batch QK-Norm + RoPE + KV-Scatter kernel.
template<class T, bool Normalize = true, bool Int4 = false>
__global__ void fused_qkv_norm_rope_cache_kernel(
    const T* __restrict__ qkv_buf,
    T* __restrict__ q_buf,
    const T* __restrict__ q_norm_w,
    const T* __restrict__ k_norm_w,
    const T* __restrict__ cos_cache,
    const T* __restrict__ sin_cache,
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    std::conditional_t<Int4, dense_kv::Plane, T*> k_cache,
    std::conditional_t<Int4, dense_kv::Plane, T*> v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    float eps,
    const ushort2* image_grid = nullptr
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    int half = head_dim >> 1;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    uint32_t pos = positions[t];
    ushort2 hw = image_grid ? image_grid[t] : make_ushort2(0, 0);

    const T* qkv_row = qkv_buf + static_cast<size_t>(t) * qkv_stride;
    const T* cos_row = cos_cache + static_cast<size_t>(pos) * half;
    const T* sin_row = sin_cache + static_cast<size_t>(pos) * half;

    if (h < num_heads) {
        const T* q_src = qkv_row + h * head_dim;
        T* q_dst = q_buf + (static_cast<size_t>(t) * num_heads + h) * head_dim;

        float sum_sq = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float a = float(q_src[j]);
            float b = float(q_src[j + half]);
            sum_sq += a * a + b * b;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        for (int j = lane; j < half; j += 32) {
            T a_n = Normalize ? __hmul(T(float(q_src[j]) * inv_rms), q_norm_w[j]) : q_src[j];
            T b_n = Normalize ? __hmul(T(float(q_src[j + half]) * inv_rms), q_norm_w[j + half]) : q_src[j + half];
            float af = float(a_n);
            float bf = float(b_n);
            // Interleaved MRoPE [24,20,20]: leftover frequencies use time.
            int offset = j >= 60 ? 0 : (j % 3 == 1 ? hw.x : (j % 3 == 2 ? hw.y : 0));
            float cf = float(cos_row[offset * half + j]);
            float sf = float(sin_row[offset * half + j]);
            float lo = af * cf - bf * sf, hi = bf * cf + af * sf;
            if constexpr (Int4) {
                lo = qwen4_kv::hadamard32_warp(lo, lane);
                hi = qwen4_kv::hadamard32_warp(hi, lane);
            }
            q_dst[j] = T(lo);
            q_dst[j + half] = T(hi);
        }
    } else {
        int kv_h = h - num_heads;
        const T* k_src = qkv_row + q_dim + kv_h * head_dim;
        const T* v_src = qkv_row + q_dim + kv_dim + kv_h * head_dim;

        int slot = slot_mapping ? slot_mapping[t] : t;
        if (!Normalize && slot < 0) return; // Padding in a batched draft.
        int phys_blk = slot / block_size;
        int blk_off = slot % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * head_dim;

        float sum_sq = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float a = float(k_src[j]);
            float b = float(k_src[j + half]);
            sum_sq += a * a + b * b;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        for (int j = lane; j < half; j += 32) {
            T a_n = Normalize ? __hmul(T(float(k_src[j]) * inv_rms), k_norm_w[j]) : k_src[j];
            T b_n = Normalize ? __hmul(T(float(k_src[j + half]) * inv_rms), k_norm_w[j + half]) : k_src[j + half];
            float af = float(a_n);
            float bf = float(b_n);
            // Interleaved MRoPE [24,20,20]: leftover frequencies use time.
            int offset = j >= 60 ? 0 : (j % 3 == 1 ? hw.x : (j % 3 == 2 ? hw.y : 0));
            float cf = float(cos_row[offset * half + j]);
            float sf = float(sin_row[offset * half + j]);
            if constexpr (Int4) {
                k_cache.write(slot, kv_h, num_kv_heads, j / 32, af * cf - bf * sf);
                k_cache.write(slot, kv_h, num_kv_heads, (j + half) / 32, bf * cf + af * sf);
                v_cache.write(slot, kv_h, num_kv_heads, j / 32, float(v_src[j]));
                v_cache.write(slot, kv_h, num_kv_heads, (j + half) / 32, float(v_src[j + half]));
            } else {
                k_cache[kv_base + j] = T(af * cf - bf * sf);
                k_cache[kv_base + j + half] = T(bf * cf + af * sf);
                v_cache[kv_base + j] = v_src[j];
                v_cache[kv_base + j + half] = v_src[j + half];
            }
        }
    }
}

#include "bf16_small.cuh"
#ifdef PERFUSE_SM89
#include "fp8_small.cuh"
#endif
#include "attention.cuh"

// Split only canonical one-token rows. Other batches use the query offsets.
template<class T, bool Split = false, bool Verify = false>
__global__ void paged_attention_d128_kernel(
    const T* __restrict__ q_buf,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    T* __restrict__ attn_out,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int block_size,
    int max_blocks_per_seq, attention::Partial* partials = nullptr,
    const attention::TreePath* paths = nullptr
) {
    int t = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    int sw = tid >> 4;
    int slane = tid & 15;

    int s = 0, attend_len;
    if constexpr (Verify) {
        s = t / (gridDim.x/num_seqs);
        attend_len = attention::verified_length(context_lens[s], t, gridDim.x / num_seqs, paths);
    } else if constexpr (Split) {
        s = t;
        attend_len = context_lens[s];
    } else {
        while (s + 1 < num_seqs && int(query_starts[s+1]) <= t) ++s;
        attend_len = int(context_lens[s]) - (int(query_starts[s+1]) - 1 - t);
    }

    int start = 0;
    if constexpr (Split) {
        int chunk = attention::chunk_size(attend_len, gridDim.z);
        start = blockIdx.z * chunk;
        if (start >= attend_len) return;
        attend_len = start + min(chunk, attend_len-start);
        block_size = 16;
    }

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;
    constexpr float scale = 0.08838834764831845f;

    const Pack8<T>* q_vec = reinterpret_cast<const Pack8<T>*>(q_buf + (static_cast<size_t>(t) * num_heads + head) * 128);
    Pack8<T> q_pack = q_vec[slane];
    float q_reg[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = unpack2(q_pack.v[k]);
        q_reg[2 * k] = f.x * scale;
        q_reg[2 * k + 1] = f.y * scale;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const unsigned half_mask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;

    for (int kv_pos = start + sw; kv_pos < attend_len; kv_pos += 8) {
        int phys_blk, blk_off;
        if (Verify && paths && kv_pos >= int(context_lens[s])-1) {
            int slot = paths[t].slots[kv_pos - (int(context_lens[s])-1)];
            phys_blk = slot / 16;
            blk_off = slot % 16;
        } else {
            phys_blk = seq_blocks[kv_pos / block_size];
            blk_off = kv_pos % block_size;
        }
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * 128;

        const Pack8<T>* k_vec = reinterpret_cast<const Pack8<T>*>(k_cache + kv_base);
        const Pack8<T>* v_vec = reinterpret_cast<const Pack8<T>*>(v_cache + kv_base);
        Pack8<T> k_pack = k_vec[slane];
        Pack8<T> v_pack = v_vec[slane];

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 kf = unpack2(k_pack.v[k]);
            dot += q_reg[2 * k] * kf.x + q_reg[2 * k + 1] * kf.y;
        }
        float score = half_warp_reduce_sum(dot, half_mask);

        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 vf = unpack2(v_pack.v[k]);
            acc[2 * k] = acc[2 * k] * alpha + p * vf.x;
            acc[2 * k + 1] = acc[2 * k + 1] * alpha + p * vf.y;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];

    if (slane == 0) {
        s_m[sw] = m_max;
        s_l[sw] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[sw][slane * 8 + i] = acc[i];
    }
    __syncthreads();

    float g_max = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_max = fmaxf(g_max, s_m[i]);
    }
    float g_l = 0.0f;
    float g_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (s_l[i] > 0.0f) {
            float w = expf(s_m[i] - g_max);
            g_l += s_l[i] * w;
            g_val += s_acc[i][tid] * w;
        }
    }
    if constexpr (Split) {
        auto& dst = partials[(size_t(Verify ? t : s)*num_heads + head)*gridDim.z + blockIdx.z];
        dst.values[tid] = g_val;
        if (!tid) {
            dst.maximum = g_max;
            dst.sum = g_l;
        }
        return;
    }
    T* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * 128;
    out_ptr[tid] = T((g_l > 0.0f) ? (g_val / g_l) : 0.0f);
}

// Generic fallback PagedAttention for any head_dim != 128 (head_dim <= 512).
template<class T>
__global__ void paged_attention_generic_kernel(
    const T* __restrict__ q_buf,
    const T* __restrict__ k_cache,
    const T* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    T* __restrict__ attn_out,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq
) {
    int t = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) {
        ++s;
    }
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;
    float scale = rsqrtf(static_cast<float>(head_dim));

    const T* q_ptr = q_buf + (static_cast<size_t>(t) * num_heads + head) * head_dim;

    float q_reg[4];
    float acc[4];
    int elems = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_reg[elems] = float(q_ptr[d]) * scale;
        acc[elems] = 0.0f;
        ++elems;
    }

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    __shared__ float warp_sums[8];
    __shared__ float shared_score;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int kv_pos = 0; kv_pos < attend_len; ++kv_pos) {
        int phys_blk = seq_blocks[kv_pos / block_size];
        int blk_off = kv_pos % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * head_dim;
        const T* k_ptr = k_cache + kv_base;
        const T* v_ptr = v_cache + kv_base;

        float dot = 0.0f;
        int idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += q_reg[idx++] * float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) warp_sums[wid] = dot;
        __syncthreads();

        if (wid == 0) {
            float s_tot = (lane < num_warps) ? warp_sums[lane] : 0.0f;
            s_tot = warp_reduce_sum(s_tot);
            if (lane == 0) shared_score = s_tot;
        }
        __syncthreads();

        float score = shared_score;
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc[idx] = acc[idx] * alpha + p * float(v_ptr[d]);
            ++idx;
        }
    }

    T* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * head_dim;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int idx = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_ptr[d] = T(acc[idx++] * inv_l);
    }
}

// Vectorized Fused SiLU * Up reading directly from fused gate_up_buf [T, 2*I] -> out [T, I].
// Grid: (total_tokens, (work + 255) / 256) so total_tokens uses grid.x (up to 2^31 - 1).
// When `amax_out != nullptr`, also records per-tensor absmax via 1 atomicMax/block (zero extra launch!).
template<class T>
__global__ void fused_gate_up_silu_kernel(
    const T* __restrict__ gate_up,
    T* __restrict__ out,
    int total_tokens,
    int inter_size,
    uint32_t* __restrict__ amax_out = nullptr
) {
    int t = blockIdx.x;
    if (t >= total_tokens) return;

    const T* row_in = gate_up + static_cast<size_t>(t) * (2 * inter_size);
    T* row_out = out + static_cast<size_t>(t) * inter_size;

    float lamax = 0.0f;
    if ((inter_size & 7) == 0) {
        int vecs = inter_size >> 3;
        int i = blockIdx.y * blockDim.x + threadIdx.x;
        if (i < vecs) {
            const Pack8<T>* g_vec = reinterpret_cast<const Pack8<T>*>(row_in);
            const Pack8<T>* u_vec = reinterpret_cast<const Pack8<T>*>(row_in + inter_size);
            Pack8<T>* o_vec = reinterpret_cast<Pack8<T>*>(row_out);

            Pack8<T> gp = g_vec[i];
            Pack8<T> up = u_vec[i];
            Pack8<T> op;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 gf = unpack2(gp.v[k]);
                float2 uf = unpack2(up.v[k]);
                float rx = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                float ry = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                op.v[k] = pack2<T>(rx, ry);
                if (amax_out != nullptr) {
                    float2 rf = unpack2(op.v[k]);
                    lamax = fmaxf(lamax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
                }
            }
            o_vec[i] = op;
        }
    } else {
        int d = blockIdx.y * blockDim.x + threadIdx.x;
        if (d < inter_size) {
            float g = float(row_in[d]);
            float u = float(row_in[inter_size + d]);
            T o = T((g / (1.0f + expf(-g))) * u);
            row_out[d] = o;
            if (amax_out != nullptr) {
                lamax = fmaxf(lamax, fabsf(float(o)));
            }
        }
    }

    if (amax_out != nullptr) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lamax = fmaxf(lamax, __shfl_xor_sync(0xffffffff, lamax, o));
        __shared__ float sm[8];
        if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = lamax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = 0.0f;
            int nw = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nw; ++w) m = fmaxf(m, sm[w]);
            atomicMax(amax_out, __float_as_uint(m));
        }
    }
}

#include "sampling.cuh"

struct Fp8Matrix {
    DeviceBuf data;  // [N, K] uint8_t (__nv_fp8_e4m3)
    DeviceBuf scale; // [1] float (per-tensor scale = amax / 448.0f)
};

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float2 e4m3x2_to_float2(uint16_t raw) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Pass 1 of per-tensor absmax reduction over `total` BF16 elements.
__global__ void reduce_absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ block_max,
    size_t total
) {
    float amax = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t vecs = total >> 3;
    const Bf16x8* sv = reinterpret_cast<const Bf16x8*>(src);
    for (size_t i = tid; i < vecs; i += stride) {
        Bf16x8 p = sv[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p.v[k]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    if (tid == 0) {
        for (size_t i = vecs << 3; i < total; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
    }
    amax = warp_reduce_max(amax);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, sm[w]);
        block_max[blockIdx.x] = m;
    }
}

__global__ void finalize_fp8_scale_kernel(
    const float* __restrict__ block_max,
    float* __restrict__ scale_out,
    int num_blocks
) {
    float m = 0.0f;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        m = fmaxf(m, block_max[i]);
    }
    m = warp_reduce_max(m);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) g = fmaxf(g, sm[w]);
        scale_out[0] = (g > 0.0f) ? (g / 448.0f) : 1.0f;
    }
}

// Pass 2 of per-tensor BF16 -> FP8 quantization with optional zero-padding from [M, K] to [M_pad, K].
__global__ void quantize_bf16_to_fp8_pad_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ scale_ptr,
    uint8_t* __restrict__ dst,
    size_t active_elems,
    size_t padded_elems
) {
    float inv_s = 1.0f / scale_ptr[0];
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < padded_elems; i += stride) {
        if (i < active_elems) {
            float v = __bfloat162float(src[i]) * inv_s;
            dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        } else {
            dst[i] = 0u;
        }
    }
}

// One block per scale. Decode uses one tensor, multi-LoRA uses one scale per token.
__global__ void quantize_act_fp8_1blk_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ scale_out,
    int active_elems,
    int padded_elems,
    int rows = 1
) {
    const size_t offset = size_t(blockIdx.x) * padded_elems;
    if (blockIdx.x >= rows) {
        auto* pad = reinterpret_cast<uint2*>(dst + offset);
        for (int i = threadIdx.x; i < padded_elems / 8; i += blockDim.x) pad[i] = make_uint2(0, 0);
        return;
    }
    src += offset;
    dst += offset;
    scale_out += blockIdx.x;
    float amax = 0.0f;
    int vecs = active_elems >> 3;
    const Bf16x8* sv = reinterpret_cast<const Bf16x8*>(src);
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
        Bf16x8 p = sv[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p.v[k]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_reduce_max(amax);
    __shared__ float sm[16];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sm[wid] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) g = fmaxf(g, sm[w]);
        float s = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        sm[0] = 1.0f / s;
        scale_out[0] = s;
    }
    __syncthreads();

    float inv_s = sm[0];
    int pad_vecs = padded_elems >> 3;
    uint2* dv = reinterpret_cast<uint2*>(dst);
    for (int i = threadIdx.x; i < pad_vecs; i += blockDim.x) {
        if (i < vecs) {
            Bf16x8 p = sv[i];
            uint32_t lo = 0, hi = 0;
            float2 f0 = __bfloat1622float2(p.v[0]);
            float2 f1 = __bfloat1622float2(p.v[1]);
            float2 f2 = __bfloat1622float2(p.v[2]);
            float2 f3 = __bfloat1622float2(p.v[3]);
            uint16_t a0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            lo = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
            hi = static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16);
            dv[i] = make_uint2(lo, hi);
        } else {
            dv[i] = make_uint2(0u, 0u);
        }
    }
}

// In-place for ordinary projections, out-of-place when adding a residual.
__global__ void restore_fp8_rows(const Bf16x8* raw, const float* scales, Bf16x8* y,
                                 int width, bool residual) {
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const size_t i = size_t(blockIdx.x) * width + col;
    const float s = scales[blockIdx.x];
    const Bf16x8 value = raw[i];
    Bf16x8 out;
    if (residual) out = y[i];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 v = __bfloat1622float2(value.v[j]);
        float2 add = residual ? __bfloat1622float2(out.v[j]) : make_float2(0, 0);
        out.v[j] = __floats2bfloat162_rn(fmaf(v.x, s, add.x), fmaf(v.y, s, add.y));
    }
    y[i] = out;
}

// Fused 1-block RMSNorm + dynamic per-tensor FP8 quantizer for H == 1024, B <= 32!
// Grid: 1 block, Block: B * 32 threads (1 warp per row). Zero HBM round-trip of normed_buf!
__global__ void rmsnorm_quant_fp8_h1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ scale_out,
    int B, int B_pad, float eps
) {
    int row = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);

    float reg[32];
    float row_amax = 0.0f;

    if (row < B) {
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * 1024);
        Bf16x8 xp[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int vi = lane + v * 32;
            xp[v] = xv[vi];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp[v].v[k]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float rms_scale = rsqrtf(sum_sq * (1.0f / 1024.0f) + eps);

        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int vi = lane + v * 32;
            Bf16x8 wp = wv[vi];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp[v].v[k]);
                __nv_bfloat162 n2 = __hmul2(__floats2bfloat162_rn(f.x * rms_scale, f.y * rms_scale), wp.v[k]);
                float2 nf = __bfloat1622float2(n2);
                reg[v * 8 + 2 * k]     = nf.x;
                reg[v * 8 + 2 * k + 1] = nf.y;
                row_amax = fmaxf(row_amax, fmaxf(fabsf(nf.x), fabsf(nf.y)));
            }
        }
        row_amax = warp_reduce_max(row_amax);
    }

    __shared__ float sm[32];
    if (lane == 0) sm[row] = row_amax;
    __syncthreads();

    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int r = 0; r < B; ++r) g = fmaxf(g, sm[r]);
        float s = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        sm[0] = 1.0f / s;
        scale_out[0] = s;
    }
    __syncthreads();

    float inv_s = sm[0];
    if (row < B) {
        uint2* dst_v = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row) * 1024);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int vi = lane + v * 32;
            uint16_t a0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 0] * inv_s, reg[v * 8 + 1] * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 2] * inv_s, reg[v * 8 + 3] * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 4] * inv_s, reg[v * 8 + 5] * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 6] * inv_s, reg[v * 8 + 7] * inv_s), __NV_SATFINITE, __NV_E4M3));
            dst_v[vi] = make_uint2(
                static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
                static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16)
            );
        }
    }
    // Zero-pad rows B .. B_pad-1 for cuBLASLt FP8 alignment.
    if (B_pad > B) {
        int pad_vecs = (B_pad - B) * 128; // 1024 / 8 = 128 uint2 per row
        uint2* pad_dst = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(B) * 1024);
        for (int i = threadIdx.x; i < pad_vecs; i += blockDim.x) {
            pad_dst[i] = make_uint2(0u, 0u);
        }
    }
}

// Multi-SM 1-pass vectorized BF16 -> FP8 quantizer reading pre-reduced uint32 absmax from `amax_slot`.
// Sweeps across ALL SMs in 8-element Bf16x8 -> uint2 bursts (~2 us per call!).
__global__ void quantize_from_amax_fp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ amax_slot,
    uint8_t* __restrict__ dst,
    float* __restrict__ scale_out,
    int active_vecs,
    int padded_vecs
) {
    float amax = __uint_as_float(amax_slot[0]);
    float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    float inv_s = 1.0f / scale;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= padded_vecs) return;

    uint2* dv = reinterpret_cast<uint2*>(dst);
    if (idx < active_vecs) {
        Bf16x8 p = reinterpret_cast<const Bf16x8*>(src)[idx];
        float2 f0 = __bfloat1622float2(p.v[0]);
        float2 f1 = __bfloat1622float2(p.v[1]);
        float2 f2 = __bfloat1622float2(p.v[2]);
        float2 f3 = __bfloat1622float2(p.v[3]);
        uint16_t a0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        uint16_t a1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        uint16_t a2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        uint16_t a3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        dv[idx] = make_uint2(
            static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
            static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16)
        );
    } else {
        dv[idx] = make_uint2(0u, 0u);
    }
}

// High-bandwidth 128-bit uint4 (16 FP8 weights/lane) W8A16 GEMV for M in 1..2 (K % 16 == 0).
template <int M_VAL, bool ACCUM>
__global__ void gemv_fp8_vec16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int k_vecs = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k_vecs; i += 32) {
        uint4 w16 = w_row[i];
        float2 wf[8];
        wf[0] = e4m3x2_to_float2(static_cast<uint16_t>(w16.x));
        wf[1] = e4m3x2_to_float2(static_cast<uint16_t>(w16.x >> 16));
        wf[2] = e4m3x2_to_float2(static_cast<uint16_t>(w16.y));
        wf[3] = e4m3x2_to_float2(static_cast<uint16_t>(w16.y >> 16));
        wf[4] = e4m3x2_to_float2(static_cast<uint16_t>(w16.z));
        wf[5] = e4m3x2_to_float2(static_cast<uint16_t>(w16.z >> 16));
        wf[6] = e4m3x2_to_float2(static_cast<uint16_t>(w16.w));
        wf[7] = e4m3x2_to_float2(static_cast<uint16_t>(w16.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 xa = x_row[i * 2];
            Bf16x8 xb = x_row[i * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xfa = __bfloat1622float2(xa.v[k]);
                float2 xfb = __bfloat1622float2(xb.v[k]);
                acc[m] = fmaf(xfa.x, wf[k].x, acc[m]);
                acc[m] = fmaf(xfa.y, wf[k].y, acc[m]);
                acc[m] = fmaf(xfb.x, wf[k + 4].x, acc[m]);
                acc[m] = fmaf(xfb.y, wf[k + 4].y, acc[m]);
            }
        }
    }

    float sc = scale_ptr[0];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float sum = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * N + n;
            if constexpr (ACCUM) sum += __bfloat162float(Y[out_idx]);
            Y[out_idx] = __float2bfloat16(sum);
        }
    }
}

// Fused Gate+Up FP8 W8A16 GEMV + SiLU*Up for M in 1..2 (K % 16 == 0).
template <int M_VAL>
__global__ void fused_gate_up_silu_fp8_vec16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_gate_up, // [2*I, K]
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ Y,         // [M, I]
    int I, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= I) return;

    int k_vecs = K >> 4;
    const uint4* wg_row = reinterpret_cast<const uint4*>(W_gate_up + static_cast<size_t>(n) * K);
    const uint4* wu_row = reinterpret_cast<const uint4*>(W_gate_up + static_cast<size_t>(I + n) * K);

    float g_acc[M_VAL], u_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int i = lane; i < k_vecs; i += 32) {
        uint4 wg16 = wg_row[i];
        uint4 wu16 = wu_row[i];
        float2 gf[8], uf[8];
        gf[0] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.x));
        gf[1] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.x >> 16));
        gf[2] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.y));
        gf[3] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.y >> 16));
        gf[4] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.z));
        gf[5] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.z >> 16));
        gf[6] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.w));
        gf[7] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.w >> 16));

        uf[0] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.x));
        uf[1] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.x >> 16));
        uf[2] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.y));
        uf[3] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.y >> 16));
        uf[4] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.z));
        uf[5] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.z >> 16));
        uf[6] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.w));
        uf[7] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 xa = x_row[i * 2];
            Bf16x8 xb = x_row[i * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xfa = __bfloat1622float2(xa.v[k]);
                float2 xfb = __bfloat1622float2(xb.v[k]);
                g_acc[m] = fmaf(xfa.x, gf[k].x, g_acc[m]);
                g_acc[m] = fmaf(xfa.y, gf[k].y, g_acc[m]);
                g_acc[m] = fmaf(xfb.x, gf[k + 4].x, g_acc[m]);
                g_acc[m] = fmaf(xfb.y, gf[k + 4].y, g_acc[m]);
                u_acc[m] = fmaf(xfa.x, uf[k].x, u_acc[m]);
                u_acc[m] = fmaf(xfa.y, uf[k].y, u_acc[m]);
                u_acc[m] = fmaf(xfb.x, uf[k + 4].x, u_acc[m]);
                u_acc[m] = fmaf(xfb.y, uf[k + 4].y, u_acc[m]);
            }
        }
    }

    float sc = scale_ptr[0];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float g = warp_reduce_sum(g_acc[m]) * sc;
        float u = warp_reduce_sum(u_acc[m]) * sc;
        if (lane == 0) {
            float g_bf = __bfloat162float(__float2bfloat16(g));
            float u_bf = __bfloat162float(__float2bfloat16(u));
            float silu_g = g_bf / (1.0f + expf(-g_bf));
            Y[static_cast<size_t>(m) * I + n] = __float2bfloat16(silu_g * u_bf);
        }
    }
}

// Generic flattened 1D-grid W8A16 FP8 GEMM fallback for any unaligned (M, N, K).
template <bool ACCUM>
__global__ void fp8_w8a16_generic_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (idx >= total) return;
    int m = static_cast<int>(idx / N);
    int n = static_cast<int>(idx % N);
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    const uint8_t* w_row = W + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(w_row[k], __NV_E4M3);
        float wv = __half2float(*reinterpret_cast<const __half*>(&hr));
        acc = fmaf(__bfloat162float(x_row[k]), wv, acc);
    }
    float sum = warp_reduce_sum(acc) * scale_ptr[0];
    if (lane == 0) {
        if constexpr (ACCUM) sum += __bfloat162float(Y[idx]);
        Y[idx] = __float2bfloat16(sum);
    }
}

// Last-token pooling. The compact MRL representation follows the FP16
// storage round trip before its final normalization.
__global__ void pool_embedding(const __nv_bfloat16* hidden, float* out, int dim, int width) {
    hidden += size_t(blockIdx.x) * width;
    out += size_t(blockIdx.x) * dim;
    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += 32) {
        float v = float(hidden[i]);
        sum += v*v;
    }
    float inv = rsqrtf(fmaxf(warp_reduce_sum(sum), 1e-16f));
    sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += 32) {
        float v = float(hidden[i])*inv;
        if (dim < width) v = __half2float(__float2half(v));
        out[i] = v;
        sum += v*v;
    }
    if (dim < width) {
        inv = rsqrtf(fmaxf(warp_reduce_sum(sum), 1e-16f));
        for (int i = threadIdx.x; i < dim; i += 32) out[i] *= inv;
    }
}

#include "exl3.cuh"
#include "lora.cuh"
#include "linear.cuh"
#include "fitq_materialize.cuh"
#include "fitq_load.cuh"

struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    GraphEntry() = default;
    ~GraphEntry() { destroy(); }
    GraphEntry(const GraphEntry&) = delete;
    GraphEntry& operator=(const GraphEntry&) = delete;
    GraphEntry(GraphEntry&& o) noexcept : graph(o.graph), exec(o.exec) {
        o.graph = nullptr;
        o.exec = nullptr;
    }
    GraphEntry& operator=(GraphEntry&& o) noexcept {
        if (this != &o) {
            destroy();
            graph = o.graph;
            exec = o.exec;
            o.graph = nullptr;
            o.exec = nullptr;
        }
        return *this;
    }

    // A fork starts at a single captured node. Both paths must have disjoint
    // writes until the next launch, which depends on the tails of both paths.
    static cudaGraphNode_t capture_tail(cudaStream_t stream) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* deps = nullptr;
        size_t count = 0;
#if CUDART_VERSION >= 13000
        auto rc = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, nullptr, &count);
#else
        auto rc = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &count);
#endif
        check_cuda(rc, "get capture dependencies");
        if (status == cudaStreamCaptureStatusNone) return nullptr;
        if (status != cudaStreamCaptureStatusActive || count != 1) {
            throw std::runtime_error("expected one active capture dependency");
        }
        return deps[0];
    }

    template<class Launch>
    static void capture_sibling(cudaStream_t stream, cudaGraphNode_t start, Launch launch) {
        if (!start) return launch();
        auto update = [&](cudaGraphNode_t node, unsigned flags) {
#if CUDART_VERSION >= 13000
            auto rc = cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, flags);
#else
            auto rc = cudaStreamUpdateCaptureDependencies(stream, &node, 1, flags);
#endif
            check_cuda(rc, "update capture dependencies");
        };
        auto tail = capture_tail(stream);
        update(start, cudaStreamSetCaptureDependencies);
        launch();
        update(tail, cudaStreamAddCaptureDependencies);
    }

    template<class Launch>
    static GraphEntry capture(cudaStream_t stream, Launch launch, bool allow_oom = false) {
        GraphEntry entry;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        try {
            launch();
        } catch (...) {
            cudaGraph_t discarded = nullptr;
            cudaStreamEndCapture(stream, &discarded);
            if (discarded) cudaGraphDestroy(discarded);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &entry.graph), "EndCapture");
        const auto rc = cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0);
        if (allow_oom && rc == cudaErrorMemoryAllocation) {
            if (cudaPeekAtLastError() == rc) (void)cudaGetLastError();
            return {};
        }
        check_cuda(rc, "GraphInstantiate");
        return entry;
    }

    void destroy() {
        if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
    }
};

// Long eager passes otherwise fill the CUDA launch queue and spin inside
// kernel submission. Wait on the previous marker with a group of layers
// still queued, so the device keeps working while the host sleeps.
struct LaunchWindow {
    cudaEvent_t marker = nullptr;

    void advance(cudaStream_t stream) {
        if (!marker) {
            check_cuda(cudaEventCreateWithFlags(&marker, cudaEventDisableTiming | cudaEventBlockingSync),
                       "create launch window");
        } else {
            check_cuda(cudaEventSynchronize(marker), "wait for launch window");
        }
        check_cuda(cudaEventRecord(marker, stream), "record launch window");
    }

    ~LaunchWindow() {
        if (marker) cudaEventDestroy(marker);
    }
};

// Optional low-overhead stderr tracing gated by PERFUSE_TRACE_TIMING=1.
// Disabled runs skip all monotonic clocks, extra timing events, and formatting.
inline bool trace_timing_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("PERFUSE_TRACE_TIMING");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

inline uint64_t trace_monotonic_now_ns() {
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    return ns ? ns : 1ULL;
}

inline uint64_t trace_elapsed_us(uint64_t start_ns, uint64_t end_ns) {
    return (start_ns > 0 && end_ns > start_ns) ? ((end_ns - start_ns) / 1000ULL) : 0ULL;
}

inline uint64_t trace_event_elapsed_us(cudaEvent_t start, cudaEvent_t end) {
    if (!start || !end) return 0ULL;
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, start, end), "measure trace event time");
    if (!std::isfinite(ms) || ms <= 0.0f) return 0ULL;
    return static_cast<uint64_t>(ms * 1000.0f + 0.5f);
}

struct SpecRoundTrace {
    uint64_t submit_start_ns = 0;
    uint64_t submit_end_ns = 0;
    const char* engine = "";
    const char* path = "eager";
    uint32_t batch = 0;
    uint32_t rows = 0;
    uint32_t drafts = 0;
    uint8_t masked = 0;
    uint8_t wide = 0;

    void emit(uint64_t collect_start_ns, uint64_t collect_end_ns, uint32_t verified,
              cudaEvent_t ev_started, cudaEvent_t ev_draft_done, cudaEvent_t ev_computed) const {
        const uint64_t gpu_us = trace_event_elapsed_us(ev_started, ev_computed);
        const uint64_t gpu_draft_us = trace_event_elapsed_us(ev_started, ev_draft_done);
        const uint64_t gpu_verify_us = trace_event_elapsed_us(ev_draft_done, ev_computed);
        const uint64_t submit_us = trace_elapsed_us(submit_start_ns, submit_end_ns);
        const uint64_t collect_us = trace_elapsed_us(collect_start_ns, collect_end_ns);
        const uint64_t host_us = trace_elapsed_us(submit_start_ns, collect_end_ns);
        std::fprintf(stderr,
            "perfuse: spec engine=%s path=%s b=%u rows=%u drafts=%u verified=%u masked=%u wide=%u "
            "submit_us=%llu collect_us=%llu host_us=%llu gpu_us=%llu gpu_draft_us=%llu gpu_verify_us=%llu\n",
            engine, path, batch, rows, drafts, verified,
            static_cast<unsigned>(masked), static_cast<unsigned>(wide),
            static_cast<unsigned long long>(submit_us),
            static_cast<unsigned long long>(collect_us),
            static_cast<unsigned long long>(host_us),
            static_cast<unsigned long long>(gpu_us),
            static_cast<unsigned long long>(gpu_draft_us),
            static_cast<unsigned long long>(gpu_verify_us));
    }
};

#include "vision.cuh"
#include "logit_mask.cuh"

// Both streams share the same compute buffers. A slot owns all host data until collect.
struct StepSlot {
    bool verified = false;
    bool pooling = false;
    PinnedBuf metadata;
    PinnedBuf tokens;
    PinnedBuf logit_masks;
    PinnedBuf mask_offsets;
    DeviceBuf snapshot;
    cudaEvent_t started = nullptr;
    cudaEvent_t computed = nullptr;
    cudaEvent_t copied = nullptr;
    size_t count = 0;
    bool pending = false;

    void init() {
        check_cuda(cudaEventCreate(&started), "create started event");
        check_cuda(cudaEventCreate(&computed), "create computed event");
        check_cuda(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming | cudaEventBlockingSync),
                   "create copied event");
    }
    ~StepSlot() {
        if (started) cudaEventDestroy(started);
        if (computed) cudaEventDestroy(computed);
        if (copied) cudaEventDestroy(copied);
    }
};

// Identical layout in pinned and device memory. Graphs use a fixed block-table stride.
struct StepMetadata {
    GpuSamplingParams* sampling = nullptr;
    uint32_t* tokens = nullptr;
    uint32_t* positions = nullptr;
    int32_t* slots = nullptr;
    uint32_t* contexts = nullptr;
    uint32_t* starts = nullptr;
    uint32_t* indices = nullptr;
    int32_t* tables = nullptr;

    StepMetadata() = default;
    StepMetadata(void* buffer, size_t t, size_t ns, size_t seqs)
        : sampling(static_cast<GpuSamplingParams*>(buffer)),
          tokens(reinterpret_cast<uint32_t*>(sampling + ns)), positions(tokens + t),
          slots(reinterpret_cast<int32_t*>(positions + t)),
          contexts(reinterpret_cast<uint32_t*>(slots + t)), starts(contexts + seqs),
          indices(starts + seqs + 1), tables(reinterpret_cast<int32_t*>(indices + ns)) {}

    static size_t bytes(size_t t, size_t ns, size_t seqs, size_t blocks) {
        return ns * sizeof(GpuSamplingParams) + (3 * t + 2 * seqs + 1 + ns + blocks) * sizeof(uint32_t);
    }
};

#include "speculative.cuh"
#include "eagle.cuh"
#include "tiered_slot_cache.cuh"
#include "tiered_prefetch.cuh"
#include "grouped_prefill.cuh"
#include "qwen4_moe_cache.cuh"
#include "qwen4_offload.cuh"
// Only logical KV pages migrate. Private speculative scratch stays on device.
struct KvLayout {
    uint32_t blocks, block_size;
    std::vector<sparse_index::KvPlaneSpec> planes;
    std::vector<tiered_cache::TieredKvLayerView> tiered;
    size_t gpu_bytes = 0, host_bytes = 0;

    void add(const DeviceBuf& buf, size_t page) {
        if (!page || page > UINT32_MAX || !buf.ptr || buf.bytes / page < blocks)
            throw std::runtime_error("KV plane does not cover the logical block pool");
        planes.push_back({buf.ptr, static_cast<uint32_t>(page), true});
    }

    void add_attention(const std::vector<DeviceBuf>& keys, const std::vector<DeviceBuf>& values, size_t page) {
        for (const auto& k : keys) add(k, page);
        for (const auto& v : values) add(v, page);
    }

    void add_tiered(const tiered_cache::TieredKvLayer& layer, size_t page) {
        if (layer.num_virt_blocks != static_cast<int>(blocks) || layer.block_size != static_cast<int>(block_size) ||
            layer.host_bytes != 2 * page * blocks)
            throw std::runtime_error("tiered KV layer does not match the logical block pool");
        planes.push_back({layer.host_k_dev, static_cast<uint32_t>(page), false});
        planes.push_back({layer.host_v_dev, static_cast<uint32_t>(page), false});
        tiered.push_back(layer.view());
        gpu_bytes += layer.gpu_bytes;
        host_bytes += layer.host_bytes;
    }
};

#include "qwen4.cuh"
#define PERFUSE_QWEN4_GROUPED_EXEC 1
#include "qwen4_grouped_prefill.cuh"
#undef PERFUSE_QWEN4_GROUPED_EXEC
#include "qwen4_mtp.cuh"
#include "qwen4_mtp_rounds.cuh"
#include "qwen4_dflash2.cuh"
#include "qwen4_dflash2_rounds.cuh"
#include "eagle_rounds.cuh"
#include "state_cache.cuh"
#include "glm5.cuh"
template<bool Bf16ToFp16>
__global__ void convert_16bit_weight_inplace_kernel(uint16_t*, size_t);
#include "glm5_rounds.cuh"

static_assert(sizeof(PerfuseCudaDFlash2Config) == 112,
              "PerfuseCudaDFlash2Config ABI layout must be 112 bytes");
static_assert(alignof(PerfuseCudaDFlash2Config) == 4,
              "PerfuseCudaDFlash2Config ABI alignment must be 4 bytes");
static_assert(offsetof(PerfuseCudaDFlash2Config, num_target_layers) == 56,
              "PerfuseCudaDFlash2Config::num_target_layers offset mismatch");
static_assert(offsetof(PerfuseCudaDFlash2Config, use_block_verification) == 60,
              "PerfuseCudaDFlash2Config::use_block_verification offset mismatch");
static_assert(offsetof(PerfuseCudaDFlash2Config, rope_theta) == 64,
              "PerfuseCudaDFlash2Config::rope_theta offset mismatch");
static_assert(offsetof(PerfuseCudaDFlash2Config, target_layer_ids) == 80,
              "PerfuseCudaDFlash2Config::target_layer_ids offset mismatch");

struct PenaltyStatePool {
    int vocab_size = 0;
    int mask_words = 0;
    int capacity = 0;
    uint64_t buf_gen = 0;

    DeviceBuf gen_counts;  // [capacity, vocab_size] uint32_t
    DeviceBuf prompt_seen; // [capacity, mask_words] uint32_t

    // Standalone slot pool used when qwen4 is not active (dense models).
    std::unordered_map<uint64_t, int> standalone_seq_map;
    std::vector<int> standalone_free_slots;
    // Sequences explicitly seeded via perfuse_cuda_seed_penalty_state; consumed on pos-0 submit_step.
    std::unordered_set<uint64_t> seq_seeded;

    // Double-buffered staging for overlapped submit_step penalty metadata.
    PinnedBuf h_sample_slots[2];
    DeviceBuf d_sample_slots[2];
    PinnedBuf h_skip_mask[2];
    DeviceBuf d_skip_mask[2];

    // Staging buffers for perfuse_cuda_seed_penalty_state.
    PinnedBuf h_seed_tokens;
    DeviceBuf d_seed_tokens;
    cudaEvent_t seed_h2d_done = nullptr;
    bool seed_h2d_pending = false;

    ~PenaltyStatePool() {
        if (seed_h2d_done) {
            cudaEventDestroy(seed_h2d_done);
            seed_h2d_done = nullptr;
        }
    }

    void finalize(int vocab, int init_cap, cudaStream_t stream) {
        vocab_size = vocab;
        mask_words = (vocab + 31) / 32;
        capacity = 0;
        standalone_seq_map.clear();
        standalone_free_slots.clear();
        seq_seeded.clear();
        if (!seed_h2d_done) {
            check_cuda(cudaEventCreateWithFlags(&seed_h2d_done, cudaEventDisableTiming), "create seed_h2d_done");
        }
        seed_h2d_pending = false;
        ensure_capacity(std::max(4, init_cap), stream);
    }

    static int next_capacity(int cur, int needed) {
        if (needed <= cur) return cur;
        const int stepped = (cur < 4) ? 4 : (cur > INT_MAX - 2 ? INT_MAX : cur + 2);
        return std::max(needed, stepped);
    }

    void ensure_capacity(int needed, cudaStream_t stream) {
        if (vocab_size <= 0 || needed <= capacity) return;
        const int new_cap = next_capacity(capacity, needed);
        standalone_free_slots.reserve(static_cast<size_t>(new_cap));
        const size_t gc_slot = static_cast<size_t>(vocab_size) * sizeof(uint32_t);
        const size_t ps_slot = static_cast<size_t>(mask_words) * sizeof(uint32_t);

        DeviceBuf next_gc, next_ps;
        next_gc.ensure(static_cast<size_t>(new_cap) * gc_slot);
        next_ps.ensure(static_cast<size_t>(new_cap) * ps_slot);
        if (capacity > 0) {
            check_cuda(cudaMemcpyAsync(next_gc.ptr, gen_counts.ptr,
                                       static_cast<size_t>(capacity) * gc_slot,
                                       cudaMemcpyDeviceToDevice, stream), "grow penalty gen_counts");
            check_cuda(cudaMemcpyAsync(next_ps.ptr, prompt_seen.ptr,
                                       static_cast<size_t>(capacity) * ps_slot,
                                       cudaMemcpyDeviceToDevice, stream), "grow penalty prompt_seen");
        }
        check_cuda(cudaMemsetAsync(next_gc.as<uint8_t>() + static_cast<size_t>(capacity) * gc_slot,
                                   0, static_cast<size_t>(new_cap - capacity) * gc_slot, stream),
                   "zero new penalty gen_counts");
        check_cuda(cudaMemsetAsync(next_ps.as<uint8_t>() + static_cast<size_t>(capacity) * ps_slot,
                                   0, static_cast<size_t>(new_cap - capacity) * ps_slot, stream),
                   "zero new penalty prompt_seen");
        for (int i = new_cap - 1; i >= capacity; --i) {
            standalone_free_slots.push_back(i);
        }
        gen_counts = std::move(next_gc);
        prompt_seen = std::move(next_ps);
        capacity = new_cap;
        ++buf_gen;
    }

    size_t slot_bytes() const {
        return vocab_size > 0
            ? (static_cast<size_t>(vocab_size) + static_cast<size_t>(mask_words)) * sizeof(uint32_t)
            : 0;
    }

    void trim_pool_if_idle(int keep_slots, cudaStream_t stream) {
        const int target = std::max(4, keep_slots);
        if (vocab_size <= 0 || !standalone_seq_map.empty() || capacity <= target) return;
        if (seed_h2d_pending && seed_h2d_done) {
            check_cuda(cudaEventSynchronize(seed_h2d_done), "sync seed_penalty before trim");
            seed_h2d_pending = false;
        }
        gen_counts.reset();
        prompt_seen.reset();
        standalone_free_slots.clear();
        capacity = 0;
        ++buf_gen;
        ensure_capacity(target, stream);
    }

    void reset_slot_gpu(int slot, cudaStream_t stream) {
        if (slot < 0 || slot >= capacity) return;
        const size_t gc_slot = static_cast<size_t>(vocab_size) * sizeof(uint32_t);
        const size_t ps_slot = static_cast<size_t>(mask_words) * sizeof(uint32_t);
        check_cuda(cudaMemsetAsync(gen_counts.as<uint8_t>() + static_cast<size_t>(slot) * gc_slot,
                                   0, gc_slot, stream), "zero penalty gen_counts slot");
        check_cuda(cudaMemsetAsync(prompt_seen.as<uint8_t>() + static_cast<size_t>(slot) * ps_slot,
                                   0, ps_slot, stream), "zero penalty prompt_seen slot");
    }

    void zero_gen_counts_slot_gpu(int slot, cudaStream_t stream) {
        if (slot < 0 || slot >= capacity) return;
        const size_t gc_slot = static_cast<size_t>(vocab_size) * sizeof(uint32_t);
        check_cuda(cudaMemsetAsync(gen_counts.as<uint8_t>() + static_cast<size_t>(slot) * gc_slot,
                                   0, gc_slot, stream), "zero penalty gen_counts on restore");
    }

    int get_or_alloc_standalone_slot(uint64_t seq_id, cudaStream_t stream) {
        auto it = standalone_seq_map.find(seq_id);
        if (it != standalone_seq_map.end()) return it->second;
        if (standalone_free_slots.empty()) {
            ensure_capacity(capacity + 1, stream);
        }
        int slot = standalone_free_slots.back();
        standalone_seq_map.emplace(seq_id, slot);
        standalone_free_slots.pop_back();
        // Always zero newly assigned slots so reused dense slots cannot inherit stale state.
        reset_slot_gpu(slot, stream);
        return slot;
    }

    void release_seq(uint64_t seq_id, bool is_qwen4) {
        seq_seeded.erase(seq_id);
        if (!is_qwen4) {
            auto it = standalone_seq_map.find(seq_id);
            if (it != standalone_seq_map.end()) {
                standalone_free_slots.push_back(it->second);
                standalone_seq_map.erase(it);
            }
        }
    }
};

// The paged kernel reduces the same 64 keys in the same order for a
// prefill tile, a suffix miss, a decode or a verified candidate.
bool fixed_attention_layout(const PerfuseCudaModelConfig& cfg, uint32_t page_size) {
    return cfg.head_dim == 128 && page_size == 16;
}

// GLM-5.3 Flash EXL3 2.5 bpw has 288 routed experts per MoE layer. Pack
// 32 experts per slab so the 2.5 MiB trellises never leave a partial slab.
struct Glm5ExpertArena {
    static constexpr size_t TRELLIS_BYTES = 4096ULL * 2048 * 5 / 16;
    static constexpr size_t EXPERT_BYTES = 3 * TRELLIS_BYTES;
    static constexpr size_t SLAB_BYTES = 32 * EXPERT_BYTES;
    static constexpr int FIRST_MOE = 3;
    static constexpr int MAPPED_LAYERS = 7;
    static constexpr size_t MAPPED_BYTES = MAPPED_LAYERS * 288 * EXPERT_BYTES;

    static constexpr size_t MTP_MATRIX = 4096ULL * 2048 * 2;
    static constexpr size_t MTP_MAPPED = 27 * SLAB_BYTES;
    static constexpr size_t MTP_DEVICE = 288 * 3 * MTP_MATRIX - MTP_MAPPED;
    size_t mtp_bytes = 0;
    static_assert(SLAB_BYTES % (3 * MTP_MATRIX) == 0);

    WeightArena device;
    std::vector<std::unique_ptr<PinnedBuf>> mapped;
    uint8_t* mapped_device = nullptr;
    size_t mapped_bytes = 0;

#if defined(__HIP_PLATFORM_AMD__)
    DeviceBuf upload_mapped(const uint8_t* data, size_t bytes = TRELLIS_BYTES, size_t limit = MAPPED_BYTES) {
        if (mapped_bytes + bytes > limit || mapped_bytes % SLAB_BYTES + bytes > SLAB_BYTES)
            throw std::runtime_error("GLM expert mapping budget exceeded");
        const size_t offset = mapped_bytes % SLAB_BYTES;
        if (!offset) {
            // Leave room for the OS, loader and runtime allocations while pinning experts.
            const auto available = tiered_cache::query_host_available_bytes();
            if (available && available < limit - mapped_bytes + (4ULL << 30)) {
                throw std::runtime_error("insufficient host memory for mapped GLM experts");
            }
            auto slab = std::make_unique<PinnedBuf>();
            check_cuda(hipHostMalloc(&slab->ptr, SLAB_BYTES, hipHostMallocMapped), "pin GLM expert slab");
            slab->bytes = SLAB_BYTES;
            check_cuda(cudaHostGetDevicePointer(&mapped_device, slab->ptr, 0), "map GLM expert slab");
            mapped.push_back(std::move(slab));
        }
        std::memcpy(mapped.back()->as<uint8_t>() + offset, data, bytes);
        mapped_bytes += bytes;
        return DeviceBuf::pooled_view(mapped_device + offset, bytes);
    }
#endif

    DeviceBuf upload(const std::string& name, const uint8_t* data, size_t bytes, bool mtp = false) {
        if (bytes != (mtp ? MTP_MATRIX : TRELLIS_BYTES)) throw std::runtime_error("unexpected GLM expert tensor size: " + name);
#if defined(__HIP_PLATFORM_AMD__)
        int layer;
        if (std::sscanf(name.c_str(), "model.layers.%d", &layer) != 1)
            throw std::runtime_error("invalid GLM expert name: " + name);
        if (mtp) {
            // Upload device tensors before pinning the final slabs, keeping the file cache available.
            mtp_bytes += bytes;
            if (mtp_bytes > MTP_DEVICE) return upload_mapped(data, bytes, MAPPED_BYTES + MTP_MAPPED);
        } else if (layer >= FIRST_MOE && layer < FIRST_MOE + MAPPED_LAYERS) return upload_mapped(data);
#endif
        auto buf = device.try_alloc(bytes, SLAB_BYTES);
        if (!buf.ptr) buf.ensure(bytes);
        check_cuda(cudaMemcpy(buf.ptr, data, bytes, cudaMemcpyHostToDevice), "upload GLM expert");
        return buf;
    }
};

struct Qwen3CudaState {
    std::unique_ptr<speculative::Decoder> draft;
    std::unique_ptr<eagle::Model> eagle;
    std::unique_ptr<eagle::Rounds> eagle_rounds;
    PerfuseCudaModelConfig cfg;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    DeviceBuf cublas_workspace;
    static constexpr size_t WORKSPACE_BYTES = 32ULL * 1024ULL * 1024ULL;
    static constexpr int GRAPH_MAX_BATCH = 32;

    // Each eligible projection has a fixed reduction, independent of the
    // presence of a vision encoder, a draft model or any other requests.
    bool stable_rows() const {
        return adapters.max_rank || (!use_exl3 && !qwen4 && fixed_attention_layout(cfg, block_size));
    }

    bool stable_bf16() const { return stable_rows() && !cfg.use_fp8; }

    GemmCache gemm_cache;
    std::unordered_map<int, GraphEntry> decode_graphs;

    WeightArena weight_arena;
    Glm5ExpertArena glm5_experts;
    lora::Adapters adapters;
    std::unordered_map<std::string, LoadedWeight> raw_weights;

#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    std::unique_ptr<vision::Encoder> encoder;
    std::unique_ptr<vision::Worker> vision_worker;
    bool text_priority = false;

    void init_vision() {
        encoder->init(*this);
        adapters.install_vision(*encoder, stream);
        vision_worker = std::make_unique<vision::Worker>(*encoder);
    }

    bool receive_image(uint64_t id, bool wait) {
        if (images.count(id)) return true;
        if (!vision_worker) throw std::runtime_error("no vision encoder");
        auto image = vision_worker->take(id, wait);
        if (!image) return false;
        image->stream = stream;
        images.emplace(id, std::move(image));
        return true;
    }

    // Raise text priority only while competing with the vision transformer.
    // A permanent priority boost also slows standalone decode graphs.
    void update_text_priority() {
        bool busy = vision_worker && vision_worker->busy;
        if (busy == text_priority) return;
#if !defined(__HIP_PLATFORM_AMD__)
        cudaStreamAttrValue attr{};
        attr.priority = busy ? -1 : 0;
        check_cuda(cudaStreamSetAttribute(stream, cudaStreamAttributePriority, &attr), "set compute priority");
#endif
        text_priority = busy;
    }
#endif
    uint64_t next_image = 1;
    std::unordered_map<uint64_t, std::unique_ptr<vision::Features>> images;
    DeviceBuf image_grid;
    bool use_exl3 = false;
    bool use_glm5 = false;
    glm5::Engine glm;
    std::unique_ptr<glm5::Rounds> glm_rounds;
    bool use_fitq = false;
    fitq_load::Store fitq_store;
    std::unique_ptr<qwen4::OffloadPool> qwen4_offload;
    std::unique_ptr<qwen4::Engine> qwen4;
    qwen4::grouped_prefill::GroupedPrefillState qwen4_grouped_prefill;
    std::unique_ptr<qwen4_mtp::Engine> qwen4_mtp;
    std::unique_ptr<qwen4_mtp::RoundsEngine> qwen4_mtp_rounds;
    std::unique_ptr<qwen4_dflash2::DFlash2Engine> qwen4_dflash2;
    std::unique_ptr<qwen4_dflash2::RoundsEngine> qwen4_dflash2_rounds;
    PerfuseCudaDFlash2Config dflash2_raw_cfg{};
    exl3::Workspace exl_scratch;
    size_t exl_inputs = 0, exl_outputs = 0;
    DeviceBuf embed_tokens;
    DeviceBuf embed_tokens_q;      // FITQ int8row U8 [V, H], dequantized on the fly
    DeviceBuf embed_tokens_scales; // FITQ int8row F16 [V]
    DeviceBuf final_norm;
    Linear lm_head;
    std::vector<CudaLayerWeights> layers;

    DeviceBuf cos_cache;
    DeviceBuf sin_cache;

    uint32_t num_kv_blocks = 0;
    uint32_t requested_gpu_kv_blocks = 0;
    bool dense_int4 = false;
    std::vector<tiered_cache::TieredKvLayer> dense_tiered;
    tiered_cache::TieredPromoteScratch dense_promote;

    bool int4_kv() const { return qwen4 ? qwen4->use_int4_kv : dense_int4; }

    int dense_kv_row_bytes() const {
        return dense_int4 ? sizeof(dense_kv::Tile) : cfg.head_dim * sizeof(__nv_bfloat16);
    }

    size_t dense_kv_page_bytes() const {
        return size_t(cfg.num_key_value_heads) * block_size * dense_kv_row_bytes();
    }

    dense_kv::Plane dense_plane(int layer, bool key) const {
        auto* buf = (key ? k_cache : v_cache)[layer].ptr;
        if (dense_tiered.empty()) return {buf, dense_kv_row_bytes()};
        const auto& pool = dense_tiered[layer];
        return {key ? pool.host_k_dev : pool.host_v_dev, dense_kv_row_bytes(),
                key ? pool.gpu_k : pool.gpu_v, pool.virt_to_gpu, pool.num_virt_blocks, buf};
    }

    uint32_t block_size = 0;
    int64_t total_kv_slots = 0;
    int graph_max_blocks = 0;
    std::vector<DeviceBuf> k_cache;
    std::vector<DeviceBuf> v_cache;
    tiered_cache::TieredKvInvalidator tiered_invalidator;
    size_t tiered_gpu_kv_total_bytes = 0;
    DeviceBuf token_history;
    state_io::StrataKvPool kv_pool;
    state_io::CheckpointPool ckpt_pool;
    std::vector<int> spec_mutated_seq_slots;

    // Persistent activation & metadata scratchpads.
    DeviceBuf hidden_buf;
    DeviceBuf normed_buf;
    DeviceBuf qkv_buf;
    DeviceBuf q_buf;
    DeviceBuf attn_out_buf, attn_partials;
    DeviceBuf gate_up_buf;
    DeviceBuf mlp_act_buf;
    DeviceBuf act_fp8_buf; // E4M3 quantized activations for SM 8.9 cuBLASLt FP8
    DeviceBuf fp8_row_scales;
    DeviceBuf d_act_scale; // [1] float dynamic activation scale
    DeviceBuf d_amax_scratch; // [1024] float per-block absmax scratchpad
    DeviceBuf d_amax_slots;   // [2 * num_layers] uint32 per-layer fused absmax slots
    DeviceBuf sample_hidden_buf;
    DeviceBuf logits_buf;
    DeviceBuf out_tokens_dev;

    // GPU-resident sampling penalty state & multi-SM Top-K sampling workspaces.
    PenaltyStatePool penalty_state;
    DeviceBuf sample_ws_headers;
    DeviceBuf sample_ws_cands;
    int sample_ws_max_rows = 0;
    DeviceBuf draft_sample_ws_headers;
    DeviceBuf draft_sample_ws_cands;
    int draft_sample_ws_max_rows = 0;
    uint64_t sample_ws_gen = 0;

    size_t working_pool_allocated_bytes() const {
        size_t total = 0;
        if (qwen4) {
            for (const auto& b : qwen4->gdn_conv_states) total += b.bytes;
            for (const auto& b : qwen4->gdn_rec_states) total += b.bytes;
            total += qwen4->ple_conv_state.bytes;
            for (const auto& b : qwen4->qsa_raw_k_hist) total += b.bytes;
            total += qwen4->tiered_prefetch.pool_allocated_bytes();
            if (qwen4_mtp && qwen4_mtp->initialized) {
                total += qwen4_mtp->carry_hidden.bytes;
                total += qwen4_mtp->qsa_raw_k_hist.bytes;
            }
            if (qwen4_dflash2 && qwen4_dflash2->finalized) {
                total += static_cast<size_t>(qwen4_dflash2->pool_capacity) * qwen4_dflash2->slot_bytes();
            }
        }
        total += penalty_state.gen_counts.bytes + penalty_state.prompt_seen.bytes;
        if (eagle_rounds) total += eagle_rounds->tails.bytes;
        return total;
    }

    static void validate_sampling_params(const PerfuseCudaSamplingParams& p) {
        if (!std::isfinite(p.temperature) || p.temperature < 0.0f) {
            throw std::runtime_error("invalid sampling temperature");
        }
        if (!std::isfinite(p.top_p) || !(p.top_p > 0.0f) || p.top_p > 1.0f) {
            throw std::runtime_error("invalid sampling top_p");
        }
        if (!std::isfinite(p.presence_penalty) || p.presence_penalty < -2.0f || p.presence_penalty > 2.0f) {
            throw std::runtime_error("invalid presence_penalty (must be in [-2, 2])");
        }
        if (!std::isfinite(p.frequency_penalty) || p.frequency_penalty < -2.0f || p.frequency_penalty > 2.0f) {
            throw std::runtime_error("invalid frequency_penalty (must be in [-2, 2])");
        }
        if (!std::isfinite(p.repetition_penalty) || !(p.repetition_penalty > 0.0f)) {
            throw std::runtime_error("invalid repetition_penalty (must be a positive finite float)");
        }
    }

    SamplingWorkspaceView ensure_sampling_workspace(int rows) {
        if (rows > sample_ws_max_rows) {
            const int cap = std::max(rows, std::max(32, sample_ws_max_rows * 2));
            // Invalidate before DeviceBuf::ensure frees live pointers so OOM cannot leave stale
            // graphs or a non-zero max_rows masking a null headers/cands buffer on smaller batches.
            ++sample_ws_gen;
            sample_ws_max_rows = 0;
            sample_ws_headers.ensure(static_cast<size_t>(cap) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
            sample_ws_cands.ensure(static_cast<size_t>(cap) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
            sample_ws_max_rows = cap;
        }
        return {sample_ws_headers.as<BlockTopKHeader>(), sample_ws_cands.as<TopKCand>(),
                sample_ws_max_rows, SAMPLING_MULTISM_MAX_GROUPS};
    }

    SamplingWorkspaceView ensure_draft_sampling_workspace(int rows) {
        if (rows > draft_sample_ws_max_rows) {
            const int cap = std::max(rows, std::max(8, draft_sample_ws_max_rows * 2));
            ++sample_ws_gen;
            draft_sample_ws_max_rows = 0;
            draft_sample_ws_headers.ensure(static_cast<size_t>(cap) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
            draft_sample_ws_cands.ensure(static_cast<size_t>(cap) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
            draft_sample_ws_max_rows = cap;
        }
        return {draft_sample_ws_headers.as<BlockTopKHeader>(), draft_sample_ws_cands.as<TopKCand>(),
                draft_sample_ws_max_rows, SAMPLING_MULTISM_MAX_GROUPS};
    }

    DeviceBuf d_meta_packed;
    DeviceBuf d_logit_masks;
    DeviceBuf d_mask_offsets;
    StepSlot slots[2];
    cudaStream_t copy_stream = nullptr;
    uint32_t next_slot = 0;
    size_t last_count = 0;
    uint64_t last_step_gpu_us = 0;
    PerfuseCudaDraftStats last_step_drafts{};
    std::unordered_map<uint64_t, uint64_t> sample_steps;
    uint64_t unseeded_step = 0;
    uint64_t random_seed = (static_cast<uint64_t>(std::random_device{}()) << 32) | std::random_device{}();
    StopTokenSet stop_eos{};
    bool stop_eos_configured = false;
    bool finalized = false;

    StopTokenSet effective_stop_eos(const qwen4::Engine& q4) const {
        if (stop_eos_configured) return stop_eos;
        StopTokenSet s{};
        if (q4.has_ple) {
            s.ids[0] = q4.cfg.ple_eos_token_id;
            s.count = 1u;
        }
        return s;
    }

    ~Qwen3CudaState() {
        images.clear();
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
        // Drain and destroy the media stream before freeing pinned host vision weights.
        vision_worker.reset();
        encoder.reset();
#endif
        if (stream) cudaStreamSynchronize(stream);
        if (copy_stream) {
            cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
        }
        if (qwen4 && qwen4->ple_stream) cudaStreamSynchronize(qwen4->ple_stream);
        if (qwen4 && qwen4->tiered_prefetch.prefetch_stream) {
            cudaStreamSynchronize(qwen4->tiered_prefetch.prefetch_stream);
        }
        ckpt_pool.destroy();
        kv_pool.destroy();
        qwen4_dflash2_rounds.reset();
        qwen4_dflash2.reset();
        qwen4_mtp_rounds.reset();
        qwen4_mtp.reset();
        qwen4_grouped_prefill.destroy();
        qwen4.reset();
        embed_tokens.reset();
        embed_tokens_q.reset();
        embed_tokens_scales.reset();
        final_norm.reset();
        lm_head = {};
        layers.clear();
        raw_weights.clear();
        weight_arena.reset();
        decode_graphs.clear();
        gemm_cache.clear();
        fitq_store.clear_all();
        qwen4_offload.reset();
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (stream) cudaStreamDestroy(stream);
    }

    bool has_fitq_matrix(const std::string& key) const {
        return use_fitq && fitq_store.has_matrix(key);
    }

    DeviceBuf take_weight(const std::string& key, std::initializer_list<int64_t> expected_shape,
                          uint32_t expected_dtype = 0) {
        std::vector<int64_t> want(expected_shape);
        auto it = raw_weights.find(key);
        if (it != raw_weights.end()) {
            if (use_fitq && expected_dtype == 0 && fitq_store.has_matrix(key)) {
                throw std::runtime_error("ambiguous exact and FITQ weight: " + key);
            }
            if (it->second.shape != want) {
                throw std::runtime_error("unexpected shape for weight: " + key);
            }
            if (it->second.dtype != expected_dtype) throw std::runtime_error("unexpected dtype for weight: " + key);
            DeviceBuf buf = std::move(it->second.buf);
            raw_weights.erase(it);
            return buf;
        }
        if (use_fitq && expected_dtype == 0 && want.size() == 2 &&
            want[0] > 0 && want[0] <= INT_MAX && want[1] > 0 && want[1] <= INT_MAX &&
            fitq_store.has_matrix(key)) {
            const bool as_bf16 = key.rfind("model.visual.", 0) == 0;
            return fitq_store.materialize_matrix(
                *this, key, static_cast<int>(want[0]), static_cast<int>(want[1]), as_bf16);
        }
        throw std::runtime_error("missing required weight: " + key);
    }

    void load_qwen4_embed_tokens(int64_t V, int64_t H) {
        const std::string key = "model.embed_tokens.weight";
        const bool has_exact = raw_weights.count(key) != 0;
        const bool has_int8row = use_fitq &&
            (raw_weights.count(key + ".q") != 0 || raw_weights.count(key + ".scales") != 0);
        if (has_exact && has_int8row) {
            throw std::runtime_error("ambiguous exact and FITQ weight: " + key);
        }
        if (has_int8row) {
            if (fitq_store.has_matrix(key)) {
                throw std::runtime_error("ambiguous FITQ int8row and matrix embedding: " + key);
            }
            embed_tokens.reset();
            embed_tokens_q = take_weight(key + ".q", {V, H}, 5u);
            embed_tokens_scales = take_weight(key + ".scales", {V}, 1u);
            return;
        }
        embed_tokens_q.reset();
        embed_tokens_scales.reset();
        embed_tokens = take_weight(key, {V, H});
    }

    bool take_offloaded_vision_weight(const std::string& key, int64_t out, int64_t in,
                                      const void*& host_ptr, size_t& bytes) {
        if (!qwen4_offload || !qwen4_offload->take_vision_weight(key, out, in, host_ptr, bytes)) {
            return false;
        }
        (void)take_weight(key, {out, in});
        return true;
    }

    DeviceBuf take_scale(const std::string& key, int size) {
        // Newer checkpoints store half scales, including the per-output scale.
        // Older ones only store the signs, packed least-significant bit first.
        if (raw_weights.count(key + "h")) return take_weight(key + "h", {size}, use_glm5 ? 1u : 0u);
        auto signs = take_weight(key, {size / 16}, 6);
        DeviceBuf result;
        result.ensure(size * sizeof(__half));
        exl3::unpack_signs<<<(size+255)/256, 256, 0, stream>>>(signs.as<uint16_t>(), result.as<__half>(), size);
        check_cuda(cudaGetLastError(), "unpack EXL3 signs");
        return result;
    }

    exl3::Matrix load_exl3(const Projection& part, int inputs) {
        if (use_fitq) {
            return fitq_store.load_matrix(*this, part, inputs);
        }
        const auto& name = part.name;
        auto it = raw_weights.find(name + ".trellis");
        if (it == raw_weights.end() || it->second.shape.size() != 3 ||
            (inputs % 128) || (part.outputs % 128)) {
            throw std::runtime_error("invalid or missing EXL3 projection: " + name);
        }
        int64_t words = it->second.shape[2];
        int book = 0;
        for (int code : {1, 2}) {
            const char* suffix = code == 1 ? ".mcg" : ".mul1";
            auto tag = raw_weights.find(name + suffix);
            if (tag == raw_weights.end()) continue;
            if (book || tag->second.dtype != 8 || !tag->second.shape.empty() ||
                tag->second.marker != (code == 1 ? 0xcbac1fedu : 0x83dcd12du)) {
                throw std::runtime_error("invalid EXL3 codebook marker: " + name + suffix);
            }
            book = code;
            raw_weights.erase(tag);
        }
        if (words < 16 || words > 128 || words % 8 || (words % 16 && (book != 2 || words > 56))) {
            throw std::runtime_error("unsupported EXL3 bitrate: " + name);
        }
        exl3::Matrix m;
        m.outputs = int(part.outputs);
        m.rate2 = int(words / 8);
        m.codebook = book;
        m.trellis = take_weight(name + ".trellis", {inputs/16, part.outputs/16, words}, 6);
        m.suh = take_scale(name + ".su", inputs);
        m.svh = take_scale(name + ".sv", m.outputs);
        return m;
    }

    static Linear projection(int64_t inputs, std::initializer_list<Projection> group) {
        int64_t outputs = 0;
        for (const auto& part : group) outputs += part.outputs;
        if (outputs > INT_MAX) throw std::runtime_error("projection group too large");
        Linear result;
        result.inputs = static_cast<int>(inputs);
        result.outputs = static_cast<int>(outputs);
        return result;
    }

    Linear load_dense(int64_t inputs, std::initializer_list<Projection> group,
                      const __nv_bfloat16* tied = nullptr) {
        Linear result = projection(inputs, group);
        int outputs = result.outputs;
        if (tied) {
            result.dense = tied;
        } else if (group.size() == 1) {
            result.weight = take_weight(group.begin()->name + ".weight", {outputs, inputs});
        } else {
            std::vector<DeviceBuf> sources;
            for (const auto& part : group) {
                sources.push_back(take_weight(part.name + ".weight", {part.outputs, inputs}));
            }
            result.weight.ensure(static_cast<size_t>(outputs) * inputs * sizeof(__nv_bfloat16));
            auto* dst = result.weight.as<uint8_t>();
            for (const auto& src : sources) {
                check_cuda(cudaMemcpyAsync(dst, src.ptr, src.bytes, cudaMemcpyDeviceToDevice, stream),
                           "pack projections");
                dst += src.bytes;
            }
        }
        if (!tied) result.dense = result.weight.as<__nv_bfloat16>();
        return result;
    }

    Linear load_linear(int64_t inputs, std::initializer_list<Projection> group,
                       const __nv_bfloat16* tied = nullptr) {
        if (use_fitq) {
            if (group.size() == 1 && group.begin()->name == "lm_head" &&
                !fitq_store.has_matrix("lm_head.weight")) {
                for (const auto& entry : raw_weights) {
                    if (entry.first.rfind("lm_head.weight.", 0) == 0) {
                        throw std::runtime_error("incomplete FITQ output head: missing descriptor for lm_head.weight");
                    }
                }
                return load_dense(inputs, group, tied);
            }
            Linear result = projection(inputs, group);
            for (const auto& part : group) result.quantized.push_back(load_exl3(part, result.inputs));
            return result;
        }
        if (use_exl3 && (group.size() != 1 || group.begin()->name != "lm_head" ||
                         raw_weights.count("lm_head.trellis"))) {
            Linear result = projection(inputs, group);
            for (const auto& part : group) result.quantized.push_back(load_exl3(part, result.inputs));
            exl3::combine(stream, result.quantized, result.inputs, result.outputs);
            return result;
        }
        Linear result = load_dense(inputs, group, tied);
        if (!adapters.pending.empty() && group.begin()->name != "lm_head") {
            int offset = 0;
            for (const auto& part : group) {
                adapters.bind(result.adapters, part.name, inputs, part.outputs, offset);
                offset += part.outputs;
            }
        }
        if (cfg.use_fp8) {
            result.fp8 = quantize_to_fp8(result.dense, result.outputs, result.inputs);
            result.weight.reset();
            result.dense = nullptr;
        }
        return result;
    }

    void glm_linear(const Linear& w, const __half* x, __half* y, int rows) {
        if (w.weight.ptr) return glm_dense(w.weight.as<__half>(), x, y, rows, w.inputs, w.outputs);
        int offset = 0;
        for (const auto& m : w.quantized) {
            exl3::project(stream, m, rows, w.inputs, w.outputs, x, y + offset, exl_scratch, false);
            offset += m.outputs;
        }
        check_cuda(cudaGetLastError(), "GLM EXL3 projection");
    }

    void glm_dense(const __half* w, const __half* x, __half* y, int rows, int inputs, int outputs) {
        if (!glm5::try_dense_gemv(stream, w, x, y, rows, inputs, outputs))
            run_cublas_gemm(rows, outputs, inputs, x, w, y, false);
    }

    void apply_lora(const Linear& op, int rows, const DeviceBuf& input, DeviceBuf& output,
                    cudaGraphNode_t fork = nullptr) {
        if (op.adapters.empty()) return;
        GraphEntry::capture_sibling(stream, fork, [&] {
            adapters.shrink(stream, op.adapters, rows, op.inputs, input.as<__nv_bfloat16>(), fork != nullptr);
        });
        adapters.expand_into(stream, op.adapters, rows, op.outputs, output);
    }

    void project(const Linear& op, int rows, const DeviceBuf& input, DeviceBuf& output,
                 bool residual = false, bool allow_gemv = true) {
        if (!op.quantized.empty()) {
            int offset = 0;
            for (const auto& part : op.quantized) {
                auto run = [&](auto* dst) {
                    exl3::project(stream, part, rows, op.inputs, op.outputs, input.as<__half>(),
                                  dst + offset, exl_scratch, residual);
                };
                if (residual) run(output.as<float>());
                else run(output.as<__half>());
                offset += part.outputs;
            }
            check_cuda(cudaGetLastError(), use_fitq ? "FITQ projection" : "EXL3 projection");
            return;
        }
        auto* x = input.as<__nv_bfloat16>();
        auto* y = output.as<__nv_bfloat16>();
        if (use_exl3 || use_fitq) {
            // Optional unquantized/tied FP16 output head.
            run_cublas_gemm(rows, op.outputs, op.inputs, x, op.dense, y, false);
            return;
        }
        if (op.dense) {
            run_gemm(rows, op.outputs, op.inputs, x, op.dense, y, residual, allow_gemv);
        } else if (stable_rows() && ((op.outputs | op.inputs) & 15) == 0) {
            return project_fp8_rows(op, rows, x, y, residual);
        } else {
            run_fp8_linear(rows, op.outputs, op.inputs, x, op.fp8, y, residual);
        }
        apply_lora(op, rows, input, output);
    }

    const GemmPlan& get_or_create_plan(int M, int N, int K, bool accumulate, GemmKey::Kind kind = GemmKey::Dense) {
        return dense_plan(gemm_cache, lt_handle, WORKSPACE_BYTES, (use_exl3 || use_fitq) ? CUDA_R_16F : CUDA_R_16BF,
                          {M, N, K, accumulate, kind});
    }

    void run_cublas_gemm(
        int M, int N, int K,
        const void* X,
        const void* W,
        void* Y,
        bool accumulate, GemmKey::Kind kind = GemmKey::Dense
    ) {
        const GemmPlan& plan = get_or_create_plan(M, N, K, accumulate, kind);
#if defined(__HIP_PLATFORM_AMD__)
        if (plan.kernel == GemmPlan::RepeatTile) {
            // A single tile always uses the original, unbatched plan.
            for (int row = 0; row < M; row += stable_tile_rows) {
                auto* x = static_cast<const __nv_bfloat16*>(X) + size_t(row) * K;
                auto* y = static_cast<__nv_bfloat16*>(Y) + size_t(row) * N;
                run_cublas_gemm(stable_tile_rows, N, K, x, W, y, accumulate, kind);
            }
            return;
        }
#endif
        if (plan.kernel == GemmPlan::ResidualBf16) {
            bf16_small::residual<<<dim3(N/16, M/16), 32, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(X), static_cast<const __nv_bfloat16*>(W),
                static_cast<__nv_bfloat16*>(Y), N, K);
            check_cuda(cudaGetLastError(), "BF16 residual projection");
            return;
        }
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        check_cublas(cublasLtMatmul(
            lt_handle,
            plan.op_desc,
            &alpha,
            W, plan.a_desc,
            X, plan.b_desc,
            &beta,
            Y, plan.c_desc,
            Y, plan.c_desc,
            &plan.algo,
            cublas_workspace.ptr,
            WORKSPACE_BYTES,
            stream
        ), "cublasLtMatmul");
    }

    void run_gemm(
        int M, int N, int K,
        const __nv_bfloat16* X,
        const __nv_bfloat16* W,
        __nv_bfloat16* Y,
        bool accumulate,
        bool allow_gemv = true
    ) {
        // Custom vectorized uint4 BF16 GEMV saturates GDDR6X bandwidth for small M (1..4).
        if (allow_gemv && M >= 1 && M <= 4 && (K & 7) == 0) {
            int blocks = (N + 3) >> 2;
            if (!accumulate) {
                switch (M) {
                    case 1: gemv_bf16_vec8_kernel<1, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 2: gemv_bf16_vec8_kernel<2, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 3: gemv_bf16_vec8_kernel<3, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 4: gemv_bf16_vec8_kernel<4, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                }
            } else {
                switch (M) {
                    case 1: gemv_bf16_vec8_kernel<1, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 2: gemv_bf16_vec8_kernel<2, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 3: gemv_bf16_vec8_kernel<3, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 4: gemv_bf16_vec8_kernel<4, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                }
            }
            check_cuda(cudaGetLastError(), "gemv_bf16_vec8_kernel");
            return;
        }
        run_cublas_gemm(M, N, K, X, W, Y, accumulate);
    }

    // Cached SM 8.9 native FP8 cuBLASLt plan (W[N,K] E4M3 x X[M_pad,K] E4M3 -> Y[M_pad,N] BF16).
    GemmPlan& get_or_create_fp8_plan(
        int M_pad, int N, int K, bool accumulate,
        const uint8_t* tune_X = nullptr,
        const Fp8Matrix* tune_W = nullptr,
        __nv_bfloat16* tune_Y = nullptr
    ) {
        GemmKey key{M_pad, N, K, accumulate, GemmKey::Fp8};
        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) {
            return it->second;
        }
        GemmPlan plan;
        cublasLtMatmulPreference_t pref = nullptr;
        try {
            check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "Fp8MatmulDescCreate");
            cublasOperation_t trans_a = CUBLAS_OP_T;
            cublasOperation_t trans_b = CUBLAS_OP_N;
            const float* scale_b_ptr = d_act_scale.as<float>();
            const float* init_scale_a = tune_W ? tune_W->scale.as<float>() : scale_b_ptr;
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "Fp8TransA");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "Fp8TransB");
#if !defined(__HIP_PLATFORM_AMD__)
            int8_t fast_accum = stable_rows() ? 0 : 1;
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)), "Fp8FastAccum");
#endif
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &init_scale_a, sizeof(init_scale_a)), "Fp8ScaleA");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)), "Fp8ScaleB");

            check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K), "Fp8LayoutA");
            check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M_pad, K), "Fp8LayoutB");
            check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M_pad, N), "Fp8LayoutC");

            size_t ws = WORKSPACE_BYTES;
            check_cublas(cublasLtMatmulPreferenceCreate(&pref), "Fp8PrefCreate");
            check_cublas(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)
            ), "Fp8PrefWorkspace");

#if !defined(__HIP_PLATFORM_AMD__)
            if (stable_rows()) {
                // Keep the reduction order independent of the other LoRA requests.
                const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
                check_cublas(cublasLtMatmulPreferenceSetAttribute(pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)), "Fp8PrefReduction");
            }
#endif
            constexpr int MAX_HEURS = 16;
            cublasLtMatmulHeuristicResult_t heurs[MAX_HEURS]{};
            int returned = 0;
            check_cublas(cublasLtMatmulAlgoGetHeuristic(
                lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                pref, MAX_HEURS, heurs, &returned
            ), "Fp8GetHeuristic");
            cublasLtMatmulPreferenceDestroy(pref);
            pref = nullptr;
            if (returned == 0) {
                throw std::runtime_error("cublasLt found no heuristic algorithm for SM 8.9 FP8 GEMM");
            }

            plan.algo = heurs[0].algo;
#if !defined(__HIP_PLATFORM_AMD__)
            if (stable_rows()) tune_stable_gemm(lt_handle, plan, ws, key);
#endif
            if (!stable_rows() && returned > 1 && tune_X != nullptr && tune_W != nullptr && tune_Y != nullptr) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                    const float alpha = 1.0f;
                    const float beta = accumulate ? 1.0f : 0.0f;
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    float best_ms = 1e30f;
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
                        cublasStatus_t st = cublasLtMatmul(
                            lt_handle, plan.op_desc, &alpha,
                            tune_W->data.ptr, plan.a_desc, tune_X, plan.b_desc, &beta,
                            tune_Y, plan.c_desc, tune_Y, plan.c_desc,
                            &heurs[i].algo, cublas_workspace.ptr, WORKSPACE_BYTES, stream
                        );
                        if (st != CUBLAS_STATUS_SUCCESS) continue;
                        cudaStreamSynchronize(stream);
                        cudaEventRecord(e0, stream);
                        for (int it_n = 0; it_n < 5; ++it_n) {
                            cublasLtMatmul(
                                lt_handle, plan.op_desc, &alpha,
                                tune_W->data.ptr, plan.a_desc, tune_X, plan.b_desc, &beta,
                                tune_Y, plan.c_desc, tune_Y, plan.c_desc,
                                &heurs[i].algo, cublas_workspace.ptr, WORKSPACE_BYTES, stream
                            );
                        }
                        cudaEventRecord(e1, stream);
                        cudaEventSynchronize(e1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, e0, e1);
                        if (ms < best_ms) {
                            best_ms = ms;
                            plan.algo = heurs[i].algo;
                        }
                    }
                    cudaEventDestroy(e0);
                    cudaEventDestroy(e1);
                }
            }
        } catch (...) {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            throw;
        }
        return gemm_cache.emplace(key, std::move(plan)).first->second;
    }

    Fp8Matrix quantize_to_fp8(const __nv_bfloat16* src, int N, int K) {
        Fp8Matrix out;
        size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
        out.data.ensure(total);
        out.scale.ensure(sizeof(float));
        d_amax_scratch.ensure(1024 * sizeof(float));

        int reduce_blocks = static_cast<int>(std::min<size_t>(1024, (total + 2047) / 2048));
        if (reduce_blocks < 1) reduce_blocks = 1;
        reduce_absmax_bf16_kernel<<<reduce_blocks, 256, 0, stream>>>(src, d_amax_scratch.as<float>(), total);
        check_cuda(cudaGetLastError(), "reduce_absmax_bf16_kernel");
        finalize_fp8_scale_kernel<<<1, 256, 0, stream>>>(d_amax_scratch.as<float>(), out.scale.as<float>(), reduce_blocks);
        check_cuda(cudaGetLastError(), "finalize_fp8_scale_kernel");

        int q_blocks = static_cast<int>(std::min<size_t>(4096, (total + 255) / 256));
        if (q_blocks < 1) q_blocks = 1;
        quantize_bf16_to_fp8_pad_kernel<<<q_blocks, 256, 0, stream>>>(src, out.scale.as<float>(), out.data.as<uint8_t>(), total, total);
        check_cuda(cudaGetLastError(), "quantize_bf16_to_fp8_pad_kernel");
        return out;
    }

    void quantize_act_bf16_to_fp8(const __nv_bfloat16* src, int M, int M_pad, int K) {
        size_t active_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
        size_t padded_elems = static_cast<size_t>(M_pad) * static_cast<size_t>(K);
        if (padded_elems <= 131072 && (active_elems & 7) == 0 && (padded_elems & 7) == 0) {
            quantize_act_fp8_1blk_kernel<<<1, 512, 0, stream>>>(
                src, act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(),
                static_cast<int>(active_elems), static_cast<int>(padded_elems));
            check_cuda(cudaGetLastError(), "quantize_act_fp8_1blk_kernel");
            return;
        }
        int reduce_blocks = static_cast<int>(std::min<size_t>(1024, (active_elems + 2047) / 2048));
        if (reduce_blocks < 1) reduce_blocks = 1;
        reduce_absmax_bf16_kernel<<<reduce_blocks, 256, 0, stream>>>(src, d_amax_scratch.as<float>(), active_elems);
        check_cuda(cudaGetLastError(), "reduce_absmax_bf16_kernel(act)");
        finalize_fp8_scale_kernel<<<1, 256, 0, stream>>>(d_amax_scratch.as<float>(), d_act_scale.as<float>(), reduce_blocks);
        check_cuda(cudaGetLastError(), "finalize_fp8_scale_kernel(act)");
        int q_blocks = static_cast<int>(std::min<size_t>(4096, (padded_elems + 255) / 256));
        if (q_blocks < 1) q_blocks = 1;
        quantize_bf16_to_fp8_pad_kernel<<<q_blocks, 256, 0, stream>>>(
            src, d_act_scale.as<float>(), act_fp8_buf.as<uint8_t>(), active_elems, padded_elems);
        check_cuda(cudaGetLastError(), "quantize_bf16_to_fp8_pad_kernel(act)");
    }

    // Runs FP8 GEMM using already-quantized `act_fp8_buf` and `d_act_scale`.
    void run_fp8_prequant(
        int M_pad, int N, int K,
        const Fp8Matrix& W,
        __nv_bfloat16* Y,
        bool accumulate
    ) {
        GemmPlan& plan = get_or_create_fp8_plan(M_pad, N, K, accumulate);
#ifdef PERFUSE_SM89
        if (plan.kernel == GemmPlan::SmallFp8) {
            fp8_small::launch(stream, act_fp8_buf.as<uint8_t>(), W.data.as<uint8_t>(),
                              W.scale.as<float>(), Y, N, K);
            check_cuda(cudaGetLastError(), "small FP8 projection");
            return;
        }
#endif
        const float* scale_a_ptr = W.scale.as<float>();
        const float* scale_b_ptr = d_act_scale.as<float>();
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr)), "SetFp8ScaleA");
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)), "SetFp8ScaleB");
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        check_cublas(cublasLtMatmul(
            lt_handle,
            plan.op_desc,
            &alpha,
            W.data.ptr, plan.a_desc,
            act_fp8_buf.ptr, plan.b_desc,
            &beta,
            Y, plan.c_desc,
            Y, plan.c_desc,
            &plan.algo,
            cublas_workspace.ptr,
            WORKSPACE_BYTES,
            stream
        ), "cublasLtMatmul(fp8)");
    }

    void project_fp8_rows(const Linear& op, int M, const __nv_bfloat16* X, __nv_bfloat16* Y, bool accumulate) {
        const int N = op.outputs, K = op.inputs;
        // Use the same FP8 path for singleton decode and mixed prefill. cuBLASLt
        // on SM89 uses a scalar activation scale, so apply row scales afterwards.
        const auto& group = op.adapters;
        // Shrink and the base projection read the same input and write disjoint buffers.
        auto fork = group.empty() ? nullptr : GraphEntry::capture_tail(stream);
        const int padded = (M + 15) & ~15;
        auto* scales = fp8_row_scales.as<float>();
        quantize_act_fp8_1blk_kernel<<<padded, 256, 0, stream>>>(
            X, act_fp8_buf.as<uint8_t>(), scales, K, K, M);
        check_cuda(cudaGetLastError(), "quantize FP8 rows");
        // The residual projections (O and down) no longer need the normalized input.
        auto* raw = accumulate ? normed_buf.as<__nv_bfloat16>() : Y;
        run_fp8_prequant(padded, N, K, op.fp8, raw, false);
        if (!group.empty()) {
            GraphEntry::capture_sibling(stream, fork, [&] {
                adapters.shrink(stream, group, M, K, X, fork != nullptr);
            });
            adapters.restore_expand(stream, group, M, N, raw, scales, Y, accumulate);
            return;
        }
        restore_fp8_rows<<<dim3(M, (N + 1023) / 1024), 128, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(raw), scales, reinterpret_cast<Bf16x8*>(Y), N / 8, accumulate);
        check_cuda(cudaGetLastError(), "restore FP8 rows");
    }

    void run_fp8_linear(
        int M, int N, int K,
        const __nv_bfloat16* X,
        const Fp8Matrix& W,
        __nv_bfloat16* Y,
        bool accumulate
    ) {
        if (M >= 1 && M <= 2 && (K & 15) == 0) {
            int blocks = (N + 3) >> 2;
            if (!accumulate) {
                if (M == 1) gemv_fp8_vec16_kernel<1, false><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
                else        gemv_fp8_vec16_kernel<2, false><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
            } else {
                if (M == 1) gemv_fp8_vec16_kernel<1, true><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
                else        gemv_fp8_vec16_kernel<2, true><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
            }
            check_cuda(cudaGetLastError(), "gemv_fp8_vec16_kernel");
            return;
        }

        if ((N & 15) == 0 && (K & 15) == 0) {
            int M_pad = (M + 15) & ~15;
            quantize_act_bf16_to_fp8(X, M, M_pad, K);
            run_fp8_prequant(M_pad, N, K, W, Y, accumulate);
            return;
        }

        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        int blocks = static_cast<int>((total + 3) / 4);
        if (!accumulate) {
            fp8_w8a16_generic_gemm_kernel<false><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, M, N, K);
        } else {
            fp8_w8a16_generic_gemm_kernel<true><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, M, N, K);
        }
        check_cuda(cudaGetLastError(), "fp8_w8a16_generic_gemm_kernel");
    }

    void launch_rmsnorm(
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        __nv_bfloat16* out,
        int rows
    ) {
        const int H = static_cast<int>(cfg.hidden_size);
        if (H == 1024) {
            rmsnorm_h1024_kernel<<<rows, 32, 0, stream>>>(x, w, out, rows, cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "rmsnorm_h1024_kernel");
        } else {
            rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, w, out, rows, H, cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "rmsnorm_kernel");
        }
    }

    void ensure_scratchpads(size_t T, size_t NS, size_t num_seqs, size_t bt_elems) {
        const size_t H = cfg.hidden_size;
        const size_t I = cfg.intermediate_size;
        const size_t Q_DIM = static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim;
        const size_t KV_DIM = static_cast<size_t>(cfg.num_key_value_heads) * cfg.head_dim;
        const size_t QKV_DIM = Q_DIM + 2 * KV_DIM;
        const size_t V = cfg.vocab_size;

        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        const size_t NS_pad = (std::max<size_t>(NS, 1) + 15) & ~static_cast<size_t>(15);
        const size_t max_act_k = std::max(H, std::max(Q_DIM, I));

        bool moved = false;
        if (adapters.max_rank) {
            moved |= adapters.ids.ensure(T_pad * sizeof(uint32_t));
            moved |= adapters.low.ensure(T_pad * adapters.max_rank * sizeof(float));
        }
        if (eagle) moved |= eagle->features.ensure(T_pad*3*H*sizeof(__nv_bfloat16));
        if (use_exl3 && !use_glm5) {
            size_t rows = std::min<size_t>(T_pad, exl3::chunk_rows);
            size_t samples = lm_head.quantized.empty() ? 0 : std::min<size_t>(NS_pad, exl3::chunk_rows);
            size_t projection = std::max(rows*exl_outputs, samples*V);
            size_t input = std::max(rows*exl_inputs, samples*H);
            moved |= exl_scratch.ensure(stream, input, projection);
        }
        if (!use_glm5) {
            moved |= hidden_buf.ensure(T_pad * H * (use_exl3 ? sizeof(float) : sizeof(__nv_bfloat16)));
            moved |= normed_buf.ensure(T_pad * H * sizeof(__nv_bfloat16));
            moved |= qkv_buf.ensure(T_pad * QKV_DIM * sizeof(__nv_bfloat16));
            moved |= q_buf.ensure(T_pad * Q_DIM * sizeof(__nv_bfloat16));
            moved |= attn_out_buf.ensure(T_pad * Q_DIM * sizeof(__nv_bfloat16));
            moved |= gate_up_buf.ensure(T_pad * (2 * I) * sizeof(__nv_bfloat16));
            moved |= mlp_act_buf.ensure(T_pad * I * sizeof(__nv_bfloat16));
        }
        if (cfg.use_fp8 != 0) {
            moved |= act_fp8_buf.ensure(std::max<size_t>(T_pad, NS_pad) * max_act_k);
            if (stable_rows())
                moved |= fp8_row_scales.ensure(std::max(T_pad, NS_pad) * sizeof(float));
            moved |= d_act_scale.ensure(sizeof(float));
            moved |= d_amax_scratch.ensure(1024 * sizeof(float));
            moved |= d_amax_slots.ensure(static_cast<size_t>(cfg.num_hidden_layers) * 2 * sizeof(uint32_t));
        }
        moved |= sample_hidden_buf.ensure(NS_pad * H * sizeof(__nv_bfloat16));
        moved |= logits_buf.ensure(NS_pad * V * sizeof(__nv_bfloat16));
        if (NS * sizeof(uint32_t) > out_tokens_dev.bytes) {
            DeviceBuf larger;
            larger.ensure(NS * sizeof(uint32_t));
            if (last_count) {
                check_cuda(cudaMemcpyAsync(larger.ptr, out_tokens_dev.ptr, last_count * sizeof(uint32_t),
                                           cudaMemcpyDeviceToDevice, stream), "grow token relay");
            }
            out_tokens_dev = std::move(larger);
            moved = true;
        }
        moved |= d_meta_packed.ensure(StepMetadata::bytes(T, NS, num_seqs, bt_elems));

        if (moved && !decode_graphs.empty()) {
            decode_graphs.clear();
        }
    }

    template<class Scalar>
    void launch_attention(int l, const StepMetadata& meta, int T, int num_seqs, int max_blocks_stride,
                          const ushort2* image_grid_ptr, int partitions,
                          const attention::TreePath* paths = nullptr, bool prefill = false) {
        const auto& lw = layers[l];
        const int NH = cfg.num_attention_heads, NKV = cfg.num_key_value_heads, D = cfg.head_dim;
        const size_t tiles64 = (size_t(T) + size_t(num_seqs)*63) / 64;
        auto scatter = [&](auto k, auto v) {
            constexpr bool Int4 = std::is_same_v<decltype(k), dense_kv::Plane>;
            fused_qkv_norm_rope_cache_kernel<Scalar, true, Int4><<<dim3(T, NH + NKV), 32, 0, stream>>>(
                qkv_buf.as<Scalar>(), q_buf.as<Scalar>(),
                lw.q_norm.as<Scalar>(), lw.k_norm.as<Scalar>(),
                cos_cache.as<Scalar>(), sin_cache.as<Scalar>(), meta.positions, meta.slots,
                k, v, NH, NKV, D, static_cast<int>(block_size), cfg.rms_norm_eps, image_grid_ptr);
            check_cuda(cudaGetLastError(), "fused_qkv_norm_rope_cache_kernel");
        };

        // Prefill, suffix replay and verification use identical softmax tiles for
        // cacheable rows. KV encoding only changes how the tile is loaded.
        auto tiled = [&](auto k, auto v) {
            constexpr bool Int4 = std::is_same_v<decltype(k), dense_kv::Plane>;
            auto run = [&](auto* queries, int tiles) {
                using Index = std::remove_cv_t<std::remove_pointer_t<decltype(queries)>>;
                attention::paged_prefill<Scalar, 64, 1, Int4, Index><<<dim3(tiles, NH), 128, 0, stream>>>(
                    q_buf.as<Scalar>(), k, v, queries, meta.contexts, meta.tables,
                    attn_out_buf.as<Scalar>(), num_seqs, NKV, max_blocks_stride);
            };
            if (paths) run(paths, T);
            else run(meta.starts, tiles64);
        };

        if (dense_int4) {
            auto k = dense_plane(l, true), v = dense_plane(l, false);
            scatter(k, v);
            if (!dense_tiered.empty()) {
                // Tree candidates use private slots and the real batch's prefix tables.
                const auto* starts = paths ? StepMetadata(d_meta_packed.ptr, num_seqs, num_seqs, num_seqs).starts
                                           : meta.starts;
                tiered_cache::launch_promote_kv(stream, dense_tiered[l].view(), dense_promote,
                    starts, meta.contexts, meta.tables, nullptr, nullptr,
                    T, num_seqs, max_blocks_stride, NKV, block_size, 0, 0, false);
            }
            tiled(k, v);
            check_cuda(cudaGetLastError(), "INT4 paged attention");
            return;
        }
        scatter(k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>());
        dim3 attn_grid(T, NH);
        if (stable_rows() && fixed_attention_layout(cfg, block_size)) {
            tiled(k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>());
        } else if (paths && partitions > 1) {
            auto* partials = attn_partials.as<attention::Partial>();
            int width = T / num_seqs, ratio = NH / NKV;
            int group = width <= 4 && ratio%4 == 0 ? 4 : width <= 8 && ratio%2 == 0 ? 2 : 1;
            auto kernel = group == 4 ? attention::verify<4, Scalar> :
                          group == 2 ? attention::verify<2, Scalar> : attention::verify<1, Scalar>;
            kernel<<<dim3(NH/group, partitions, num_seqs), 32, 0, stream>>>(
                q_buf.as<Scalar>(), k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>(),
                meta.contexts, meta.tables, partials, NKV, paths, width, max_blocks_stride);
            attention::merge<Scalar, true><<<dim3(NH, T), 128, 0, stream>>>(
                partials, meta.contexts, attn_out_buf.as<Scalar>(), partitions, width);
        } else if (paths) {
            paged_attention_d128_kernel<Scalar, false, true><<<attn_grid, 128, 0, stream>>>(
                q_buf.as<Scalar>(), k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>(),
                meta.starts, meta.contexts, meta.tables, attn_out_buf.as<Scalar>(),
                num_seqs, NH, NKV, 16, max_blocks_stride, nullptr, paths);
        } else if (partitions > 1) {
            auto* partials = attn_partials.as<attention::Partial>();
            paged_attention_d128_kernel<Scalar, true><<<dim3(T, NH, partitions), 128, 0, stream>>>(
                q_buf.as<Scalar>(), k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>(),
                meta.starts, meta.contexts, meta.tables, attn_out_buf.as<Scalar>(),
                num_seqs, NH, NKV, block_size, max_blocks_stride, partials);
            attention::merge<<<dim3(NH, T), 128, 0, stream>>>(
                partials, meta.contexts, attn_out_buf.as<Scalar>(), partitions);
        } else if (D == 128 && block_size == 16 &&
                   ((prefill && max_blocks_stride <= 8) || (T >= 32 && T / num_seqs >= 4))) {
            // A single warp is cheaper for short prompts.
            int tiles = int(tiles64);
            int group = 1, threads = 128;
            auto kernel = attention::paged_prefill<Scalar, 64>;
            if (max_blocks_stride <= 8) {
                tiles = int((size_t(T) + size_t(num_seqs)*15) / 16);
                threads = 32;
                kernel = attention::prefill<Scalar>;
            } else if (size_t(tiles)*NH < 128) {
                tiles = int((size_t(T) + size_t(num_seqs)*15) / 16);
                group = (NH/NKV)%2 == 0 && tiles*NH >= 128 ? 2 : 1;
                kernel = group == 2 ? attention::paged_prefill<Scalar, 16, 2> : attention::paged_prefill<Scalar, 16>;
            }
            kernel<<<dim3(tiles, NH/group), threads, 0, stream>>>(
                q_buf.as<Scalar>(), k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>(),
                meta.starts, meta.contexts, meta.tables, attn_out_buf.as<Scalar>(),
                num_seqs, NKV, max_blocks_stride);
        } else if (D == 128) {
            paged_attention_d128_kernel<<<attn_grid, 128, 0, stream>>>(
                q_buf.as<Scalar>(), k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>(),
                meta.starts, meta.contexts, meta.tables,
                attn_out_buf.as<Scalar>(), num_seqs, NH, NKV, static_cast<int>(block_size), max_blocks_stride);
        } else {
            paged_attention_generic_kernel<<<attn_grid, 128, 0, stream>>>(
                q_buf.as<Scalar>(), k_cache[l].as<Scalar>(), v_cache[l].as<Scalar>(),
                meta.starts, meta.contexts, meta.tables,
                attn_out_buf.as<Scalar>(), num_seqs, NH, NKV, D, static_cast<int>(block_size), max_blocks_stride);
        }
        check_cuda(cudaGetLastError(), "paged_attention_kernel");
    }

    template<class Scalar>
    void sample_logits(const StepMetadata& meta, int rows) {
        sample_logits_kernel<<<rows, 256, 0, stream>>>(
            logits_buf.as<Scalar>(), meta.sampling, out_tokens_dev.as<uint32_t>(), rows, cfg.vocab_size);
        check_cuda(cudaGetLastError(), "sample_logits_kernel");
    }

    // Pure decode uses a fixed metadata layout.
    void launch_decode_forward(int B, int partitions, bool skip_sample) {
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int NH = static_cast<int>(cfg.num_attention_heads);
        const int NKV = static_cast<int>(cfg.num_key_value_heads);
        const int D = static_cast<int>(cfg.head_dim);
        const int Q_DIM = NH * D;
        const int KV_DIM = NKV * D;
        const int QKV_DIM = Q_DIM + 2 * KV_DIM;
        const int V = static_cast<int>(cfg.vocab_size);
        const int gqa_ratio = NH / NKV;

        StepMetadata meta(d_meta_packed.ptr, B, B, B);
        const uint32_t* p_token_ids = meta.tokens;
        const uint32_t* p_positions = meta.positions;
        const int32_t* p_slot_mapping = meta.slots;
        const uint32_t* p_context_lens = meta.contexts;
        const int32_t* p_block_tables = meta.tables;

        const bool use_fused_gqa_d128 = !dense_int4 && partitions == 1 && (D == 128) && (gqa_ratio == 1 || gqa_ratio == 2 || gqa_ratio == 4);
        const bool fp8 = (cfg.use_fp8 != 0);
        const int B_pad = (B + 15) & ~15;
        // Use vectorized GEMV for small batches and cuBLASLt for larger projections.
        const bool use_gemv_decode = (!fp8) && (B >= 1 && B <= 4) && ((H & 7) == 0) && ((I & 7) == 0) && ((Q_DIM & 7) == 0);

        const bool use_fp8_cublas = fp8 && (B >= 3 && B <= GRAPH_MAX_BATCH)
            && ((H & 15) == 0) && ((I & 15) == 0) && ((Q_DIM & 15) == 0) && ((QKV_DIM & 15) == 0) && ((V & 15) == 0);
        const bool use_fp8_fused_norm = use_fp8_cublas && (H == 1024);
        const bool use_fp8_fast_amax = use_fp8_cublas && ((Q_DIM & 7) == 0) && ((I & 7) == 0);
        const bool use_fp8_gemv_mlp = fp8 && (B >= 1 && B <= 2) && ((H & 15) == 0);
        uint32_t* amax_base = use_fp8_fast_amax ? d_amax_slots.as<uint32_t>() : nullptr;
        int num_amax_slots = use_fp8_fast_amax ? static_cast<int>(cfg.num_hidden_layers * 2) : 0;

        embedding_lookup_kernel<<<B, 256, 0, stream>>>(
            embed_tokens.as<__nv_bfloat16>(), p_token_ids, hidden_buf.as<__nv_bfloat16>(), B, H, amax_base, num_amax_slots,
            out_tokens_dev.as<uint32_t>()
        );
        check_cuda(cudaGetLastError(), "embedding_lookup_kernel");

        // Layer 0 input layernorm (when fused, writes directly to act_fp8_buf + d_act_scale!).
        if (use_fp8_fused_norm) {
            rmsnorm_quant_fp8_h1024_kernel<<<1, B * 32, 0, stream>>>(
                hidden_buf.as<__nv_bfloat16>(), layers[0].input_layernorm.as<__nv_bfloat16>(),
                act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(), B, B_pad, cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "rmsnorm_quant_fp8_h1024_kernel(l0)");
        } else {
            launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), layers[0].input_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), B);
        }

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const CudaLayerWeights& lw = layers[l];

            // 1. Fused QKV Projection
            if (use_fp8_fused_norm) {
                run_fp8_prequant(B_pad, QKV_DIM, H, lw.qkv.fp8, qkv_buf.as<__nv_bfloat16>(), false);
            } else if (fp8) {
                run_fp8_linear(B, QKV_DIM, H, normed_buf.as<__nv_bfloat16>(), lw.qkv.fp8, qkv_buf.as<__nv_bfloat16>(), false);
            } else {
                run_gemm(B, QKV_DIM, H, normed_buf.as<__nv_bfloat16>(), lw.qkv.dense, qkv_buf.as<__nv_bfloat16>(), false);
            }

            // 2. Fused QK-Norm + RoPE + KV-Scatter + GQA PagedAttention
            uint32_t* attn_amax_ptr = (use_fp8_fast_amax && use_fused_gqa_d128) ? (amax_base + l) : nullptr;
            if (use_fused_gqa_d128) {
                const bool small_b = (B <= 16);
                const bool bs16 = (block_size == 16);
                auto kernel = small_b
                    ? (gqa_ratio == 2
                        ? (bs16 ? fused_rope_gqa_decode_d128_kernel<16, 2, 4>
                                : fused_rope_gqa_decode_d128_kernel<16, 2, 0>)
                        : (gqa_ratio == 1 ? fused_rope_gqa_decode_d128_kernel<16, 1, 0>
                                          : fused_rope_gqa_decode_d128_kernel<16, 4, 0>))
                    : (gqa_ratio == 2
                        ? (bs16 ? fused_rope_gqa_decode_d128_kernel<8, 2, 4>
                                : fused_rope_gqa_decode_d128_kernel<8, 2, 0>)
                        : (gqa_ratio == 1 ? fused_rope_gqa_decode_d128_kernel<8, 1, 0>
                                          : fused_rope_gqa_decode_d128_kernel<8, 4, 0>));
                kernel<<<dim3(B, NKV), small_b ? 256 : 128, 0, stream>>>(
                    qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                    cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                    p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                    k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                    attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size),
                    graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                check_cuda(cudaGetLastError(), "fused_rope_gqa_decode_d128_kernel");
            } else {
                launch_attention<__nv_bfloat16>(l, meta, B, B, graph_max_blocks, nullptr, partitions);
            }

            // 3. O-proj + Residual Add + Post-Attention RMSNorm
            if (fp8) {
                if (attn_amax_ptr != nullptr) {
                    int active_v = (B * Q_DIM) >> 3;
                    int padded_v = (B_pad * Q_DIM) >> 3;
                    quantize_from_amax_fp8_kernel<<<(padded_v + 255) / 256, 256, 0, stream>>>(
                        attn_out_buf.as<__nv_bfloat16>(), attn_amax_ptr, act_fp8_buf.as<uint8_t>(),
                        d_act_scale.as<float>(), active_v, padded_v);
                    check_cuda(cudaGetLastError(), "quantize_from_amax_fp8_kernel(attn)");
                    run_fp8_prequant(B_pad, H, Q_DIM, lw.o.fp8, hidden_buf.as<__nv_bfloat16>(), true);
                } else {
                    run_fp8_linear(B, H, Q_DIM, attn_out_buf.as<__nv_bfloat16>(), lw.o.fp8, hidden_buf.as<__nv_bfloat16>(), true);
                }
                if (use_fp8_fused_norm) {
                    rmsnorm_quant_fp8_h1024_kernel<<<1, B * 32, 0, stream>>>(
                        hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(),
                        act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(), B, B_pad, cfg.rms_norm_eps);
                    check_cuda(cudaGetLastError(), "rmsnorm_quant_fp8_h1024_kernel(post_attn)");
                } else {
                    launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), B);
                }
            } else {
                run_gemm(B, H, Q_DIM, attn_out_buf.as<__nv_bfloat16>(), lw.o.dense, hidden_buf.as<__nv_bfloat16>(), true);
                launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), B);
            }

            // 4. Gate+Up GEMM + SiLU*Up
            if (use_fp8_gemv_mlp) {
                int blocks = (I + 3) >> 2;
                if (B == 1) fused_gate_up_silu_fp8_vec16_kernel<1><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up.fp8.data.as<uint8_t>(), lw.gate_up.fp8.scale.as<float>(), mlp_act_buf.as<__nv_bfloat16>(), I, H);
                else        fused_gate_up_silu_fp8_vec16_kernel<2><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up.fp8.data.as<uint8_t>(), lw.gate_up.fp8.scale.as<float>(), mlp_act_buf.as<__nv_bfloat16>(), I, H);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_fp8_vec16_kernel");
            } else if (fp8) {
                if (use_fp8_fused_norm) {
                    run_fp8_prequant(B_pad, 2 * I, H, lw.gate_up.fp8, gate_up_buf.as<__nv_bfloat16>(), false);
                } else {
                    run_fp8_linear(B, 2 * I, H, normed_buf.as<__nv_bfloat16>(), lw.gate_up.fp8, gate_up_buf.as<__nv_bfloat16>(), false);
                }
                uint32_t* silu_amax_ptr = use_fp8_fast_amax ? (amax_base + cfg.num_hidden_layers + l) : nullptr;
                int silu_work = ((I & 7) == 0) ? (I >> 3) : I;
                dim3 silu_grid(B, (silu_work + 255) / 256);
                fused_gate_up_silu_kernel<<<silu_grid, 256, 0, stream>>>(
                    gate_up_buf.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), B, I, silu_amax_ptr);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_kernel(fp8)");
                if (silu_amax_ptr != nullptr) {
                    int active_v = (B * I) >> 3;
                    int padded_v = (B_pad * I) >> 3;
                    quantize_from_amax_fp8_kernel<<<(padded_v + 255) / 256, 256, 0, stream>>>(
                        mlp_act_buf.as<__nv_bfloat16>(), silu_amax_ptr, act_fp8_buf.as<uint8_t>(),
                        d_act_scale.as<float>(), active_v, padded_v);
                    check_cuda(cudaGetLastError(), "quantize_from_amax_fp8_kernel(mlp)");
                }
            } else if (use_gemv_decode) {
                int blocks = (I + 3) >> 2;
                switch (B) {
                    case 1: fused_gate_up_silu_gemv_kernel<1><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up.dense, mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                    case 2: fused_gate_up_silu_gemv_kernel<2><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up.dense, mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                    case 3: fused_gate_up_silu_gemv_kernel<3><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up.dense, mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                    case 4: fused_gate_up_silu_gemv_kernel<4><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up.dense, mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                }
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_gemv_kernel");
            } else {
                run_gemm(B, 2 * I, H, normed_buf.as<__nv_bfloat16>(), lw.gate_up.dense, gate_up_buf.as<__nv_bfloat16>(), false);
                int silu_work = ((I & 7) == 0) ? (I >> 3) : I;
                dim3 silu_grid(B, (silu_work + 255) / 256);
                fused_gate_up_silu_kernel<<<silu_grid, 256, 0, stream>>>(gate_up_buf.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), B, I);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_kernel");
            }

            // 5. Down-proj + Residual Add + Next Layer Input RMSNorm (or Final Norm on last layer!)
            const __nv_bfloat16* next_norm_w = (l + 1 < cfg.num_hidden_layers)
                ? layers[l + 1].input_layernorm.as<__nv_bfloat16>()
                : final_norm.as<__nv_bfloat16>();
            __nv_bfloat16* next_norm_out = (l + 1 < cfg.num_hidden_layers)
                ? normed_buf.as<__nv_bfloat16>()
                : sample_hidden_buf.as<__nv_bfloat16>();

            if (fp8) {
                if (use_fp8_fast_amax) {
                    run_fp8_prequant(B_pad, H, I, lw.down.fp8, hidden_buf.as<__nv_bfloat16>(), true);
                } else {
                    run_fp8_linear(B, H, I, mlp_act_buf.as<__nv_bfloat16>(), lw.down.fp8, hidden_buf.as<__nv_bfloat16>(), true);
                }
                if (use_fp8_fused_norm) {
                    rmsnorm_quant_fp8_h1024_kernel<<<1, B * 32, 0, stream>>>(
                        hidden_buf.as<__nv_bfloat16>(), next_norm_w,
                        act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(), B, B_pad, cfg.rms_norm_eps);
                    check_cuda(cudaGetLastError(), "rmsnorm_quant_fp8_h1024_kernel(next_in)");
                } else {
                    launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), next_norm_w, next_norm_out, B);
                }
            } else {
                run_gemm(B, H, I, mlp_act_buf.as<__nv_bfloat16>(), lw.down.dense, hidden_buf.as<__nv_bfloat16>(), true);
                launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), next_norm_w, next_norm_out, B);
            }
            if (eagle_rounds) {
                eagle->save<__nv_bfloat16>(stream, hidden_buf.as<__nv_bfloat16>(), B, H, l+1, cfg.num_hidden_layers);
            }
        }

        // 6. LM head
        if (use_fp8_fused_norm) {
            run_fp8_prequant(B_pad, V, H, lm_head.fp8, logits_buf.as<__nv_bfloat16>(), false);
        } else if (fp8) {
            run_fp8_linear(B, V, H, sample_hidden_buf.as<__nv_bfloat16>(), lm_head.fp8, logits_buf.as<__nv_bfloat16>(), false);
        } else {
            run_cublas_gemm(B, V, H, sample_hidden_buf.as<__nv_bfloat16>(), lm_head.dense, logits_buf.as<__nv_bfloat16>(), false);
        }

        if (!skip_sample) sample_logits<__nv_bfloat16>(meta, B);
    }

    enum class Pass { Normal, Prime, Tree, Chain };

    // Prefill, chunked prefill, and mixed batches.
    template<class Scalar>
    void launch_general_forward(int T, int num_seqs, int max_blocks_stride, int NS,
                                const vision::Batch& media, int partitions = 1, Pass pass = Pass::Normal,
                                bool skip_sample = false, bool prefill = false) {
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int V = static_cast<int>(cfg.vocab_size);

        const bool private_kv = pass == Pass::Tree || pass == Pass::Chain;
        StepMetadata meta(private_kv ? draft->metadata.ptr : d_meta_packed.ptr, T, NS, num_seqs);
        if (pass == Pass::Tree) {
            StepMetadata real(d_meta_packed.ptr, num_seqs, num_seqs, num_seqs);
            meta.contexts = real.contexts;
            meta.tables = real.tables;
        }
        constexpr bool quantized = std::is_same_v<Scalar, __half>;
        using Residual = std::conditional_t<quantized, float, Scalar>;
        auto* hidden = hidden_buf.as<Residual>();
        if constexpr (quantized) {
            exl3::embed<<<T, 256, 0, stream>>>(embed_tokens.as<Scalar>(), meta.tokens, hidden, H,
                                               out_tokens_dev.as<uint32_t>());
        } else {
            embedding_lookup_kernel<<<T, 256, 0, stream>>>(embed_tokens.as<Scalar>(), meta.tokens, hidden,
                T, H, nullptr, 0, out_tokens_dev.as<uint32_t>());
        }
        check_cuda(cudaGetLastError(), "embedding lookup");

        const int norm_threads = std::min(H/4, 1024);
        auto normalize = [&](const DeviceBuf& weight) {
            if constexpr (quantized) {
                exl3::normalize<<<T, norm_threads, 0, stream>>>(
                    hidden, weight.as<Scalar>(), normed_buf.as<Scalar>(), H, cfg.rms_norm_eps);
            } else {
                launch_rmsnorm(hidden, weight.as<Scalar>(), normed_buf.as<Scalar>(), T);
            }
        };
        auto project_layer = [&](const Linear& op, const DeviceBuf& input, DeviceBuf& output, bool residual = false) {
            if (prefill || stable_bf16()) {
                auto fork = op.adapters.empty() ? nullptr : GraphEntry::capture_tail(stream);
                // A single row lets cuBLASLt pick GEMV. Scratch rows are padded to 16.
                run_cublas_gemm(std::max(T, stable_bf16() ? 16 : 2), op.outputs, op.inputs, input.ptr, op.dense,
                                output.ptr, residual, stable_rows() ? GemmKey::Stable : GemmKey::Prefill);
                apply_lora(op, T, input, output, fork);
            } else {
                project(op, T, input, output, residual);
            }
        };
        media.apply(stream, hidden, H, 0);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const CudaLayerWeights& lw = layers[l];

            normalize(lw.input_layernorm);

            project_layer(lw.qkv, normed_buf, qkv_buf);

            launch_attention<Scalar>(l, meta, T, num_seqs, max_blocks_stride, media.grid, partitions,
                                     pass == Pass::Tree ? draft->paths.as<attention::TreePath>() : nullptr, prefill);

            project_layer(lw.o, attn_out_buf, hidden_buf, true);

            normalize(lw.post_attention_layernorm);

            if (quantized && lw.gate_up.quantized.size() == 1) {
                exl3::project(stream, lw.down.quantized.front(), T, I, H, normed_buf.as<__half>(),
                              hidden_buf.as<float>(), exl_scratch,
                              true, &lw.gate_up.quantized.front());
                check_cuda(cudaGetLastError(), "EXL3 MLP");
            } else {
                project_layer(lw.gate_up, normed_buf, gate_up_buf);

                int silu_work = ((I & 7) == 0) ? (I >> 3) : I;
                dim3 silu_grid(T, (silu_work + 255) / 256);
                fused_gate_up_silu_kernel<<<silu_grid, 256, 0, stream>>>(
                    gate_up_buf.as<Scalar>(), mlp_act_buf.as<Scalar>(), T, I);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_kernel");

                project_layer(lw.down, mlp_act_buf, hidden_buf, true);
            }
            if (l < 3) media.apply(stream, hidden, H, l + 1);
            if (eagle && (pass != Pass::Normal || (eagle_rounds && NS))) {
                eagle->save<Scalar>(stream, hidden, T, H, l+1, cfg.num_hidden_layers);
            }
        }
        if (eagle_rounds && private_kv) eagle_rounds->save_private(*this, meta, T);

        if (NS <= 0) return;

        if constexpr (quantized) {
            exl3::normalize<<<NS, norm_threads, 0, stream>>>(
                hidden, final_norm.as<Scalar>(), sample_hidden_buf.as<Scalar>(), H, cfg.rms_norm_eps, meta.indices);
        } else {
            rmsnorm_kernel<<<NS, 256, 0, stream>>>(hidden,
                final_norm.as<Scalar>(), sample_hidden_buf.as<Scalar>(), NS, H, cfg.rms_norm_eps, meta.indices);
        }
        check_cuda(cudaGetLastError(), "gather final norm");

        if (stable_bf16()) {
            run_cublas_gemm(std::max(NS, 16), V, H, sample_hidden_buf.ptr, lm_head.dense,
                            logits_buf.ptr, false, GemmKey::Stable);
        } else {
            project(lm_head, NS, sample_hidden_buf, logits_buf, false, false);
        }

        if (!skip_sample) sample_logits<Scalar>(meta, NS);
    }

    // At most one warp of partitions per head across the batch. For short
    // contexts and larger batches there is already enough parallel work.
    int decode_partitions(int batch, int pages) const {
        if (dense_int4 || stable_rows() || cfg.head_dim != 128 || block_size != 16 || batch > 8 || pages <= (batch <= 4 ? 8 : 16)) return 1;
        return 32 / batch;
    }

    void launch_decode(int batch, int partitions, bool skip_sample = false) {
        if (use_exl3) {
            launch_general_forward<__half>(batch, batch, graph_max_blocks, batch, {nullptr, 0, images},
                                           partitions, Pass::Normal, skip_sample);
        } else if (stable_rows()) {
            // Keep LoRA updates before activation, including the packed gate/up projection.
            launch_general_forward<__nv_bfloat16>(batch, batch, graph_max_blocks, batch, {nullptr, 0, images},
                                                  partitions, Pass::Normal, skip_sample);
        } else {
            launch_decode_forward(batch, partitions, skip_sample);
        }
    }

    void launch_eagle_target(int rows, int batch, int stride, bool use_graph) {
        auto forward = [&] {
            launch_general_forward<__nv_bfloat16>(rows, batch, stride, rows, {nullptr, 0, images},
                                                 1, Pass::Normal, true);
        };
        if (!use_graph) return forward();

        // Decode owns four positive key ranges and the implicit trees use negative keys.
        // Share their invalidation on scratch growth, but bound the number of new shapes.
        constexpr int base = 4 * GRAPH_MAX_BATCH;
        const int key = base + rows * GRAPH_MAX_BATCH + batch;
        auto it = decode_graphs.find(key);
        if (it == decode_graphs.end()) {
            auto count = std::count_if(decode_graphs.begin(), decode_graphs.end(),
                                       [](const auto& item) { return item.first > base; });
            if (count >= GRAPH_MAX_BATCH) return forward();
            warm_projections(rows);
            auto entry = GraphEntry::capture(stream, forward, /*allow_oom=*/true);
            it = decode_graphs.emplace(key, std::move(entry)).first;
        }
        if (!it->second.exec) return forward();
        check_cuda(cudaGraphLaunch(it->second.exec, stream), "launch EAGLE3 target graph");
    }

    cudaGraphExec_t speculative_graph(int pages, int batch = 1) {
#if CUDART_VERSION >= 12080
        auto shape = eagle::shape_for(batch);
        int n = batch*shape.nodes;
        int partitions = decode_partitions(use_exl3 ? 1 : batch, pages);
        int splits = partitions == 1 ? 1 : pages <= 48 ? 8 : 16;
        // Share a fixed partials buffer across all verifier batch sizes.
        splits = std::min(splits, speculative::partials_per_head/n);
        if (!use_exl3) splits = partitions;
        int key = -(batch*32 + splits);
        auto it = decode_graphs.find(key);
        if (it != decode_graphs.end()) return it->second.exec;
        // Warm GEMM plans before capturing either branch.
        if (!eagle) warm_projections(1);
        else eagle->warm(*this, shape);
        warm_projections(n);
        constexpr int length = speculative::chain;
        if (batch == 1) warm_projections(length);
        StepMetadata chain(draft->metadata.ptr, length, length, 1);

        auto* tree = draft->tree.as<speculative::Tree>();
        auto* history = token_history.as<uint32_t>();
        auto* relay = out_tokens_dev.as<uint32_t>();
        StepMetadata real(d_meta_packed.ptr, batch, batch, batch);
        StepMetadata check(draft->metadata.ptr, n, n, batch);
        GraphEntry entry;
        const unsigned arms = batch > 1 ? 1 : 3;
        auto branch = speculative::capture_branch(stream, entry.graph, arms, [&](cudaGraphConditionalHandle handle) {
            speculative::route<<<1, 256, 0, stream>>>(handle, tree, real, check.tokens, chain.tokens,
                                                        relay, history, batch, bool(eagle));
        });
        if (!eagle) {
            speculative::capture(stream, branch.arms[0], [&] { launch_decode(1, partitions); });
        }
        // Single-sequence switch arms run the learned draft (or ordinary
        // decode), a short copy or a long copy. Queued tokens bypass all arms.
        auto record = [&](auto scalar, unsigned arm) {
            using T = decltype(scalar);
            bool extend = arm == 2;
            if (eagle) eagle->propose<T>(*this, tree, real, extend ? chain : check, shape, arm != 0);
            if (extend) {
                speculative::prepare_chain<<<2*cfg.num_hidden_layers, 256, 0, stream>>>(
                    real, chain, total_kv_slots, cfg.max_seq_len, draft->caches.as<dense_kv::Plane>(), cfg.num_key_value_heads);
                int stride = graph_max_blocks+speculative::chain_pages;
                launch_general_forward<T>(length, 1, stride, length, {nullptr, 0, images}, use_exl3 ? 1 : splits, Pass::Chain);
                speculative::accept_chain<<<1, length, 0, stream>>>(tree, chain, relay,
                    eagle ? eagle->batch_inputs.as<eagle::Inputs>()->lengths : nullptr, eagle ? eagle->scratch : 0);
                if (eagle) eagle->extend<T>(*this, chain);
            } else {
                speculative::prepare<<<batch, 32, 0, stream>>>(tree, real, check, total_kv_slots, cfg.max_seq_len,
                    draft->paths.as<attention::TreePath>(), shape.nodes);
                launch_general_forward<T>(n, batch, graph_max_blocks, n, {nullptr, 0, images}, splits, Pass::Tree);
                speculative::accept<<<batch, 1, 0, stream>>>(tree, check, relay, shape.nodes);
            }
        };
        for (unsigned i = eagle ? 0 : 1; i < arms; ++i) {
            speculative::capture(stream, branch.arms[i], [&] {
                if (use_exl3) record(__half{}, i);
                else record(__nv_bfloat16{}, i);
            });
        }
        speculative::capture(stream, entry.graph, [&] {
            speculative::commit<<<dim3(2*cfg.num_hidden_layers, batch), 128, 0, stream>>>(
                tree, draft->caches.as<dense_kv::Plane>(), real.slots, cfg.num_key_value_heads);
            speculative::advance<<<batch, 1, 0, stream>>>(tree, relay);
        }, &branch.node);
        check_cuda(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0), "instantiate speculative graph");
        return decode_graphs.emplace(key, std::move(entry)).first->second.exec;
#else
        throw std::runtime_error("speculative decoding requires CUDA 12.8 or later");
#endif
    }

    void warm_projections(int B) {
        const int H = static_cast<int>(cfg.hidden_size);
        const int V = static_cast<int>(cfg.vocab_size);

        if (cfg.use_fp8 == 0) {
            const auto kind = stable_bf16() ? GemmKey::Stable : GemmKey::Dense;
            const int rows = stable_bf16() ? std::max(16, B) : B;
            if (lm_head.dense) (void)get_or_create_plan(rows, V, H, false, kind);
            if (!use_exl3 && (rows > 4 || (H & 7) || (cfg.intermediate_size & 7) ||
                              ((cfg.num_attention_heads * cfg.head_dim) & 7))) {
                const auto& lw = layers.front();
                auto warm = [&](const Linear& op, bool residual) {
                    (void)get_or_create_plan(rows, op.outputs, op.inputs, residual, kind);
                };
                warm(lw.qkv, false);
                warm(lw.o, true);
                warm(lw.gate_up, false);
                warm(lw.down, true);
            }
        } else if ((B >= 3 || stable_rows()) && !layers.empty()) {
            const int B_pad = (B + 15) & ~15;
            const CudaLayerWeights& lw = layers[0];
            const uint8_t* tx = act_fp8_buf.as<uint8_t>();
            auto warm_fp8 = [&](const Linear& op, bool residual, __nv_bfloat16* ty) {
                if ((op.outputs & 15) == 0 && (op.inputs & 15) == 0) {
                    (void)get_or_create_fp8_plan(B_pad, op.outputs, op.inputs, residual && !stable_rows(), tx, &op.fp8, ty);
                }
            };
            // All B in 3..16 share M_pad=16; B in 17..32 share M_pad=32 -> auto-tunes ONLY twice total!
            warm_fp8(lw.qkv, false, qkv_buf.as<__nv_bfloat16>());
            warm_fp8(lw.o, true, hidden_buf.as<__nv_bfloat16>());
            warm_fp8(lw.gate_up, false, gate_up_buf.as<__nv_bfloat16>());
            warm_fp8(lw.down, true, hidden_buf.as<__nv_bfloat16>());
            warm_fp8(lm_head, false, logits_buf.as<__nv_bfloat16>());
        }
    }

    cudaGraphExec_t decode_graph(int B, int pages, bool skip_sample = false) {
        const int partitions = decode_partitions(B, pages);
        // Masks and penalties share a logits-only graph. Capture it on first use.
        const int key = B + GRAPH_MAX_BATCH * ((partitions > 1) + 2 * skip_sample);
        auto it = decode_graphs.find(key);
        if (it != decode_graphs.end()) return it->second.exec;
        warm_projections(B);

        auto entry = GraphEntry::capture(stream, [&] { launch_decode(B, partitions, skip_sample); });
        return decode_graphs.emplace(key, std::move(entry)).first->second.exec;
    }

    void finalize(uint32_t n_blocks, uint32_t blk_size) {
        if (!adapters.pending.empty() && (qwen4 || use_exl3 || (draft && !eagle)))
            throw std::runtime_error("LoRA requires a dense BF16 or FP8 model without ngram speculation");
        if (cfg.int8_prefill && (!qwen4 || !use_exl3)) {
            throw std::runtime_error("--int8-prefill requires a Qwen4 EXL3 model");
        }
        if (n_blocks == 0 || blk_size == 0) {
            throw std::runtime_error("num_kv_blocks and block_size must be > 0");
        }
        uint64_t total_slots_u64 = static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(blk_size);
        if (total_slots_u64 > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("num_kv_blocks * block_size exceeds INT32_MAX");
        }
        if (dense_int4 && blk_size != 16) {
            throw std::runtime_error("dense INT4 KV requires 16-token pages");
        }
        int private_pages = draft ? speculative::chain_pages : 0;
        if (eagle) private_pages = std::max(private_pages, eagle::batch_limit(use_exl3));
        if (draft && (blk_size != 16 || total_slots_u64 > INT_MAX - speculative::nodes*private_pages)) {
            throw std::runtime_error("speculative decoding requires 16-token pages and space for private KV pages");
        }
        num_kv_blocks = n_blocks;
        block_size = blk_size;
        total_kv_slots = static_cast<int64_t>(total_slots_u64);
        graph_max_blocks = static_cast<int>((cfg.max_seq_len + blk_size - 1) / blk_size);

        if (requested_gpu_kv_blocks > 0) {
            if (!int4_kv()) {
                throw std::runtime_error("gpu_kv_blocks requires INT4 KV cache");
            }
            if (requested_gpu_kv_blocks > n_blocks) {
                throw std::runtime_error("gpu_kv_blocks (" + std::to_string(requested_gpu_kv_blocks) +
                                         ") exceeds num_kv_blocks (" + std::to_string(n_blocks) + ")");
            }
        }

        uint32_t hot_blocks = requested_gpu_kv_blocks;
        if (!hot_blocks && int4_kv() && n_blocks > tiered_cache::AUTO_TIER_TRIGGER_BLOCKS)
            hot_blocks = tiered_cache::AUTO_GPU_KV_BLOCKS;
        if (hot_blocks == n_blocks) hot_blocks = 0;

        if (use_glm5) {
            if (dense_int4 || !use_exl3 || qwen4 || draft || cfg.int8_prefill)
                throw std::runtime_error("GLM requires EXL3, FP16 KV and native prefill");
            if (glm_rounds && glm_rounds->mtp) glm_rounds->mtp->load(*this);
            glm.load(*this);
            cublas_workspace.ensure(WORKSPACE_BYTES);
            for (auto& slot : slots) slot.init();
            penalty_state.finalize(cfg.vocab_size, glm5::max_sequences, stream);
            (void)ensure_sampling_workspace(glm5::max_sequences);
            init_state_pools();
            finalized = true;
            return;
        }
        if (qwen4) {
            qwen4->tiered_kv_blocks = hot_blocks;
            if (qwen4_offload) {
                qwen4_offload->finalize_and_verify();
            }
            bool has_vision = false;
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
            has_vision = bool(encoder);
#endif
            qwen4->finalize(*this, n_blocks, blk_size, has_vision, bool(qwen4_mtp));
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
            if (encoder) {
                init_vision();
            }
#endif
            if (qwen4_offload) {
                qwen4_offload->verify_vision_consumed();
            }
            if (qwen4_mtp) {
                qwen4_mtp->finalize(*this, *qwen4, n_blocks, blk_size);
            }
            penalty_state.finalize(static_cast<int>(cfg.vocab_size), std::max(4, qwen4->pool_capacity), stream);
            (void)ensure_sampling_workspace(32);
            (void)ensure_draft_sampling_workspace(8);
            if (qwen4_mtp_rounds) {
                qwen4_mtp_rounds->finalize(*this, *qwen4, *qwen4_mtp);
            }
            if (qwen4_dflash2) {
                // DFlash2 target_layer_ids are HF 0-based post-layer output indices.
                // Capture happens before layer l+1's attention stage (or at final_mixer when
                // l+1 == num_hidden_layers), matching SGLang Qwen3VLForConditionalGeneration.
                uint32_t capture_ids[PERFUSE_CUDA_DFLASH2_MAX_TARGET_LAYERS];
                const int n_taps = static_cast<int>(dflash2_raw_cfg.num_target_layers);
                for (int i = 0; i < n_taps; ++i) {
                    capture_ids[i] = dflash2_raw_cfg.target_layer_ids[i] + 1u;
                }
                qwen4->configure_dflash_taps(capture_ids, n_taps);
                qwen4_dflash2->finalize(stream, lt_handle);
                qwen4_dflash2->ensure_pool_capacity(qwen4->pool_capacity, stream);
                qwen4_dflash2_rounds->finalize(*this, *qwen4, *qwen4_dflash2);
            }
            init_state_pools();
            raw_weights.clear();
            fitq_store.clear_staging();
            finalized = true;
            return;
        }

        const int64_t V = cfg.vocab_size;
        const int64_t H = cfg.hidden_size;
        const int64_t I = cfg.intermediate_size;
        const int64_t Q_DIM = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;
        const int64_t KV_DIM = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;
        const int64_t D = cfg.head_dim;

        embed_tokens = take_weight("model.embed_tokens.weight", {V, H});
        final_norm = take_weight("model.norm.weight", {H});

        const bool packed_head = raw_weights.count("lm_head.trellis");
        if (use_exl3 && !packed_head) {
            for (const auto& entry : raw_weights) {
                if (entry.first.rfind("lm_head.", 0) == 0 && entry.first != "lm_head.weight") {
                    throw std::runtime_error("incomplete EXL3 output head: missing lm_head.trellis");
                }
            }
        }
        const bool tied = cfg.tie_word_embeddings && !raw_weights.count("lm_head.weight") && !packed_head;
        const bool fp8 = cfg.use_fp8 != 0;
        lm_head = load_linear(H, {{"lm_head", V}}, tied ? embed_tokens.as<__nv_bfloat16>() : nullptr);
        layers.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string p = "model.layers." + std::to_string(i) + ".";
            CudaLayerWeights& lw = layers[i];
            lw.input_layernorm = take_weight(p + "input_layernorm.weight", {H});
            lw.post_attention_layernorm = take_weight(p + "post_attention_layernorm.weight", {H});
            lw.q_norm = take_weight(p + "self_attn.q_norm.weight", {D});
            lw.k_norm = take_weight(p + "self_attn.k_norm.weight", {D});
            lw.qkv = load_linear(H, {{p + "self_attn.q_proj", Q_DIM},
                                     {p + "self_attn.k_proj", KV_DIM},
                                     {p + "self_attn.v_proj", KV_DIM}});
            lw.o = load_linear(Q_DIM, {{p + "self_attn.o_proj", H}});
            lw.gate_up = load_linear(H, {{p + "mlp.gate_proj", I}, {p + "mlp.up_proj", I}});
            lw.down = load_linear(I, {{p + "mlp.down_proj", H}});
            for (auto* op : {&lw.qkv, &lw.o, &lw.gate_up, &lw.down}) {
                for (const auto& part : op->quantized) {
                    exl_inputs = std::max(exl_inputs, size_t(op->inputs)*part.parts());
                    exl_outputs = std::max(exl_outputs, size_t(part.outputs));
                }
            }
        }
        check_cuda(cudaStreamSynchronize(stream), "finalize projection weights");
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
        if (encoder) {
            init_vision();
            image_grid.ensure(size_t(cfg.max_seq_len) * sizeof(ushort2));
        }
#endif
        for (const auto& entries : adapters.pending)
            if (!entries.empty()) throw std::runtime_error("unsupported LoRA target: " + entries.begin()->first);
        if (eagle) eagle->init(*this);
        if (eagle_rounds) eagle_rounds->init(cfg.hidden_size, private_pages * speculative::nodes, cfg.num_key_value_heads);
        raw_weights.clear();

        size_t half = cfg.head_dim / 2;
        size_t rope_elems = static_cast<size_t>(cfg.max_seq_len) * half;
        std::vector<double> inv_freq(half);
        for (size_t j = 0; j < half; ++j) {
            inv_freq[j] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), static_cast<double>(2 * j) / static_cast<double>(cfg.head_dim));
        }
        std::vector<uint16_t> host_cos(rope_elems), host_sin(rope_elems);
        auto encode = [&](float x) {
            return use_exl3
                ? static_cast<__half_raw>(__float2half(x)).x
                : static_cast<__nv_bfloat16_raw>(__float2bfloat16(x)).x;
        };
        for (uint32_t pos = 0; pos < cfg.max_seq_len; ++pos) {
            for (size_t j = 0; j < half; ++j) {
                float angle = static_cast<float>(static_cast<double>(pos) * inv_freq[j]);
                host_cos[static_cast<size_t>(pos) * half + j] = encode(std::cos(angle));
                host_sin[static_cast<size_t>(pos) * half + j] = encode(std::sin(angle));
            }
        }
        cos_cache.ensure(rope_elems * sizeof(__nv_bfloat16));
        sin_cache.ensure(rope_elems * sizeof(__nv_bfloat16));
        check_cuda(cudaMemcpy(cos_cache.ptr, host_cos.data(), rope_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload cos");
        check_cuda(cudaMemcpy(sin_cache.ptr, host_sin.data(), rope_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload sin");

        if (hot_blocks) {
            tiered_cache::check_host_pinned_budget(2 * dense_kv_page_bytes() * num_kv_blocks * cfg.num_hidden_layers);
            dense_tiered.resize(cfg.num_hidden_layers);
            for (auto& layer : dense_tiered)
                layer.init<dense_kv::Tile>(num_kv_blocks, hot_blocks, cfg.num_key_value_heads, block_size, stream);
            dense_promote.ensure(std::min<int>(hot_blocks, tiered_cache::PROMOTE_MAX_COLD_QUEUE));
        }
        const size_t layer_kv_bytes = ((hot_blocks ? 0 : num_kv_blocks) + private_pages) * dense_kv_page_bytes();
        k_cache.resize(cfg.num_hidden_layers);
        v_cache.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            k_cache[i].ensure(layer_kv_bytes);
            v_cache[i].ensure(layer_kv_bytes);
        }

        if (draft) {
            enable_token_history();
            std::vector<dense_kv::Plane> planes;
            for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                planes.push_back(dense_plane(l, true));
                planes.push_back(dense_plane(l, false));
            }
            draft->init(graph_max_blocks, planes);
        }
        cublas_workspace.ensure(WORKSPACE_BYTES);
        int samples = draft ? speculative::sample_rows : GRAPH_MAX_BATCH;
        if (eagle_rounds) samples = std::max(samples, eagle::max_round_rows);
        ensure_scratchpads(1024, samples, GRAPH_MAX_BATCH, static_cast<size_t>(GRAPH_MAX_BATCH) * graph_max_blocks);
        if (fp8) {
            float one = 1.0f;
            check_cuda(cudaMemcpy(d_act_scale.ptr, &one, sizeof(float), cudaMemcpyHostToDevice), "init act_scale");
            check_cuda(cudaMemsetAsync(act_fp8_buf.ptr, 0, act_fp8_buf.bytes, stream), "zero act_fp8");
        }
        for (auto& slot : slots) {
            slot.init();
            slot.metadata.ensure(d_meta_packed.bytes);
            slot.snapshot.ensure(out_tokens_dev.bytes);
            slot.tokens.ensure(out_tokens_dev.bytes);
        }

        // Pre-capture both short and split decode graphs where applicable.
        if (decode_partitions(1, graph_max_blocks) > 1) {
            attn_partials.ensure(size_t(draft ? speculative::partials_per_head : 32) * cfg.num_attention_heads * sizeof(attention::Partial));
        }
        check_cuda(cudaMemsetAsync(d_meta_packed.ptr, 0, d_meta_packed.bytes, stream), "zero meta_packed");
        check_cuda(cudaMemsetAsync(sample_hidden_buf.ptr, 0, sample_hidden_buf.bytes, stream), "zero sample_hidden");
        check_cuda(cudaStreamSynchronize(stream), "sync zero scratchpads");
        for (int b = 1; b <= GRAPH_MAX_BATCH; ++b) {
            decode_graph(b, 1);
            decode_graph(b, graph_max_blocks);
        }
        if (draft) {
            speculative_graph(1);
            if (graph_max_blocks > 48) speculative_graph(48);
            speculative_graph(graph_max_blocks);
        }
        penalty_state.finalize(static_cast<int>(cfg.vocab_size), 4, stream);
        (void)ensure_sampling_workspace(GRAPH_MAX_BATCH);
        init_state_pools();
        finalized = true;
    }

    uint32_t submit_step(
        const uint32_t* token_ids_ptr, size_t token_ids_len,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        const uint32_t* positions_ptr, size_t positions_len,
        const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const uint64_t* seq_ids_ptr, size_t seq_ids_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
        const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
        const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
        const PerfuseCudaVisionSlice* vision_ptr, size_t vision_len,
        const uint32_t* vocab_masks_ptr, size_t vocab_masks_len, uint32_t vocab_mask_words,
        const int32_t* mask_seq_offsets_ptr, size_t mask_seq_offsets_len, uint32_t has_prefill,
        const uint32_t* adapter_ids, size_t adapter_count, uint32_t embedding_dim
    ) {
        if (!finalized) throw std::runtime_error("model is not finalized");
        StepSlot& slot = slots[next_slot];
        if (slot.pending) throw std::runtime_error("step slot still pending");
        if ((glm_rounds && glm_rounds->pending) ||
            (eagle_rounds && eagle_rounds->pending) ||
            (qwen4_mtp_rounds && qwen4_mtp_rounds->pending) ||
            (qwen4_dflash2_rounds && qwen4_dflash2_rounds->pending)) {
            throw std::runtime_error("cannot call submit_step while a speculative round is pending");
        }
        if (!token_ids_len || token_ids_len > INT_MAX || sample_token_indices_len > INT_MAX ||
            max_blocks_per_seq > INT_MAX) throw std::runtime_error("invalid batch dimensions");
        if (prev_sample_slots_len && prev_sample_slots_len != token_ids_len) {
            throw std::runtime_error("prev_sample_slots length mismatch");
        }
        if (positions_len != token_ids_len || slot_mapping_len != token_ids_len) {
            throw std::runtime_error("positions/slot_mapping length mismatch");
        }
        if (query_starts_len < 2 || context_lens_len != query_starts_len - 1) {
            throw std::runtime_error("invalid query_starts or context_lens");
        }
        const size_t num_seqs = context_lens_len;
        if (embedding_dim && (embedding_dim > cfg.hidden_size || sample_token_indices_len || prev_sample_slots_len ||
            qwen4 || draft || use_exl3 || cfg.use_fp8 || !adapters.pending.empty()))
            throw std::runtime_error("pooling requires dense BF16 inputs without sampling");
        if (adapter_count && (!adapter_ids || adapter_count != num_seqs))
            throw std::runtime_error("adapter count must match sequence count");
        for (size_t i = 0; i < adapter_count; ++i)
            if (adapter_ids[i] > adapters.pending.size()) throw std::runtime_error("unknown LoRA adapter");
        if ((seq_ids_len && !seq_ids_ptr) || ((seq_ids_len || qwen4 || use_glm5) && seq_ids_len != num_seqs)) {
            throw std::runtime_error("seq_ids length mismatch");
        }
        if (use_glm5 && (num_seqs > glm5::max_sequences || vision_len))
            throw std::runtime_error("GLM supports up to four text sequences");
        if (qwen4 || use_glm5) {
            for (size_t s = 0; s < num_seqs; ++s) {
                for (size_t j = 0; j < s; ++j) {
                    if (seq_ids_ptr[s] == seq_ids_ptr[j]) {
                        throw std::runtime_error("submit_step has duplicate seq_id");
                    }
                }
            }
        }
        if (query_starts_ptr[0] != 0 || query_starts_ptr[num_seqs] != token_ids_len) {
            throw std::runtime_error("query_starts must begin at 0 and end at token_ids_len");
        }
        if (block_tables_len != num_seqs * static_cast<size_t>(max_blocks_per_seq)) {
            throw std::runtime_error("block_tables length mismatch");
        }
        if (sample_seq_ids_len != sample_token_indices_len ||
            sampling_len != sample_token_indices_len) {
            throw std::runtime_error("sampling arrays length mismatch");
        }
        const bool has_logit_mask = vocab_masks_len > 0 || mask_seq_offsets_len > 0 || vocab_mask_words > 0;
        if (has_logit_mask) {
            const uint32_t required_words = (cfg.vocab_size + 31u) / 32u;
            if (sample_token_indices_len == 0) {
                throw std::runtime_error("logit masks provided for a step with zero samples");
            }
            if (!vocab_masks_ptr || !mask_seq_offsets_ptr) {
                throw std::runtime_error("null logit mask pointer");
            }
            if (vocab_mask_words < required_words) {
                throw std::runtime_error("vocab_mask_words smaller than ceil(vocab_size / 32)");
            }
            if (mask_seq_offsets_len != sample_token_indices_len) {
                throw std::runtime_error("mask_seq_offsets length mismatch");
            }
            for (size_t s = 0; s < mask_seq_offsets_len; ++s) {
                const int32_t off = mask_seq_offsets_ptr[s];
                if (off < -1) {
                    throw std::runtime_error("mask_seq_offsets entry < -1");
                }
                if (off >= 0) {
                    if (static_cast<size_t>(off) + static_cast<size_t>(vocab_mask_words) > vocab_masks_len) {
                        throw std::runtime_error("mask_seq_offsets out of bounds for vocab_masks");
                    }
                    const uint32_t* row_mask = vocab_masks_ptr + static_cast<size_t>(off);
                    const uint32_t full_words = cfg.vocab_size >> 5;
                    const uint32_t tail_bits = cfg.vocab_size & 31u;
                    uint32_t any_valid = 0u;
                    for (uint32_t w = 0; w < full_words; ++w) {
                        any_valid |= row_mask[w];
                    }
                    if (tail_bits > 0u) {
                        any_valid |= (row_mask[full_words] & ((1u << tail_bits) - 1u));
                    }
                    if (any_valid == 0u) {
                        throw std::runtime_error("logit mask row has zero allowed tokens");
                    }
                }
            }
        }

        for (size_t i = 0; i < token_ids_len; ++i) {
            int32_t prev = prev_sample_slots_len ? prev_sample_slots_ptr[i] : -1;
            if (prev < -1 || (prev >= 0 && static_cast<size_t>(prev) >= last_count)) {
                throw std::runtime_error("prev_sample_slot out of range");
            }
            if (prev < 0 && token_ids_ptr[i] >= cfg.vocab_size) {
                throw std::runtime_error("token id out of range: " + std::to_string(token_ids_ptr[i]));
            }
            if (positions_ptr[i] >= cfg.max_seq_len) {
                throw std::runtime_error("position out of range: " + std::to_string(positions_ptr[i]));
            }
            if (slot_mapping_ptr[i] < 0 || static_cast<int64_t>(slot_mapping_ptr[i]) >= total_kv_slots) {
                throw std::runtime_error("kv slot out of range: " + std::to_string(slot_mapping_ptr[i]));
            }
        }
        vision::Batch media{vision_ptr, vision_len, images};
        if (vision_len) {
            if (!vision_ptr) throw std::runtime_error("null vision_ptr for non-empty vision slices");
            for (size_t i = 0; i < vision_len; ++i) {
                const auto& s = vision_ptr[i];
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
                // Direct native callers may consume a lease without polling.
                receive_image(s.id, true);
#endif
                auto& image = *images.at(s.id);
                if (!s.count || size_t(s.image_offset) + s.count > size_t(image.rows)*image.cols ||
                    size_t(s.batch_offset) + s.count > token_ids_len) {
                    throw std::runtime_error("invalid image slice");
                }
                const uint32_t span = std::max(image.rows, image.cols);
                for (uint32_t k = 0; k < s.count; ++k) {
                    if (size_t(positions_ptr[s.batch_offset + k]) + span > cfg.max_seq_len) {
                        throw std::runtime_error("image rotary position exceeds max_seq_len");
                    }
                }
            }
        }
        bool any_penalties = false;
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            validate_sampling_params(sampling_ptr[i]);
            if (sampling_ptr[i].presence_penalty != 0.0f ||
                sampling_ptr[i].frequency_penalty != 0.0f ||
                sampling_ptr[i].repetition_penalty != 1.0f) {
                any_penalties = true;
            }
        }
        const bool defer_sample = use_glm5 || has_logit_mask || any_penalties;
        const size_t T = token_ids_len, NS = sample_token_indices_len;
        // Layout describes the forward only. Logit processing selects a sampling
        // variant after layout validation, independently of the request protocol.
        const size_t graph_limit = qwen4 ? qwen4::Engine::MAX_DECODE_GRAPH_BATCH : GRAPH_MAX_BATCH;
        bool decode_layout = !use_glm5 && !vision_len && T == num_seqs && NS == num_seqs &&
                             num_seqs <= graph_limit && max_blocks_per_seq <= size_t(graph_max_blocks);

        std::vector<uint8_t> vision_seqs;
        uint32_t max_ctx_len = 0, max_q_len = 0;
        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            if (qe <= qs || qe > token_ids_len) {
                throw std::runtime_error("invalid query_starts range");
            }
            uint32_t ctx_len = context_lens_ptr[s];
            if (ctx_len < q_len || ctx_len > cfg.max_seq_len || ctx_len > total_kv_slots) {
                throw std::runtime_error("invalid context_len");
            }
            if (ctx_len > max_ctx_len) max_ctx_len = ctx_len;
            if (q_len > max_q_len) max_q_len = q_len;
            uint32_t needed_blocks = (ctx_len + block_size - 1) / block_size;
            if (needed_blocks > max_blocks_per_seq) {
                throw std::runtime_error("block table too small for context_len");
            }
            const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
            for (uint32_t b = 0; b < needed_blocks; ++b) {
                if (row[b] < 0 || static_cast<uint32_t>(row[b]) >= num_kv_blocks) {
                    throw std::runtime_error("invalid physical block id");
                }
            }
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
            if (qwen4 && encoder) {
                // Image rotary positions can repeat. A sequence resets at its physical origin.
                if (ctx_len != q_len && qwen4->seq_has_vision(seq_ids_ptr[s])) {
                    if (vision_seqs.empty()) vision_seqs.resize(num_seqs);
                    vision_seqs[s] = 1;
                }
                for (uint32_t t = qs; t < qe; ++t) {
                    uint32_t p = ctx_len - q_len + t - qs;
                    int32_t expected = row[p / block_size] * static_cast<int32_t>(block_size) +
                                       static_cast<int32_t>(p % block_size);
                    if (slot_mapping_ptr[t] != expected) {
                        throw std::runtime_error("slot_mapping does not match block_tables for QSA position cache");
                    }
                }
            }
#endif
            if (decode_layout) {
                uint32_t p = ctx_len - 1;
                int32_t slot = row[p / block_size] * int32_t(block_size) + int32_t(p % block_size);
                decode_layout = qs == s && qe == s + 1 && sample_token_indices_ptr[s] == s &&
                                slot_mapping_ptr[s] == slot;
            }
        }
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sample_token_indices_ptr[i] >= token_ids_len) {
                throw std::runtime_error("sample_token_index out of range");
            }
        }
        if ((qwen4 || embedding_dim) && vision_len) {
            if (qwen4) vision_seqs.resize(num_seqs);
            for (size_t i = 0; i < vision_len; ++i) {
                const auto& v = vision_ptr[i];
                auto end = std::upper_bound(query_starts_ptr + 1, query_starts_ptr + query_starts_len, v.batch_offset);
                if (size_t(v.batch_offset) + v.count > *end) {
                    throw std::runtime_error("vision slice crosses sequence boundary");
                }
                if (qwen4) vision_seqs[end - query_starts_ptr - 1] = 1;
            }
        }
        if (qwen4_mtp_rounds) {
            qwen4_mtp_rounds->validate_submit_step(
                *qwen4, *qwen4_mtp,
                positions_ptr, query_starts_ptr, context_lens_ptr,
                seq_ids_ptr, num_seqs, vision_seqs);
        }
        if (qwen4_dflash2_rounds) {
            qwen4_dflash2_rounds->validate_submit_step(
                *qwen4,
                positions_ptr, query_starts_ptr, context_lens_ptr,
                seq_ids_ptr, num_seqs, vision_seqs);
        }

        const size_t stride = decode_layout
            ? static_cast<size_t>(graph_max_blocks) : max_blocks_per_seq;
        const size_t blocks = (num_seqs - 1) * stride + max_blocks_per_seq;
        const size_t ensure_blocks = qwen4 && decode_layout ? num_seqs * stride : blocks;
        const size_t bytes = StepMetadata::bytes(T, NS, num_seqs, blocks);
        uint32_t grouped_micro_chunk = 0;
        const bool use_grouped_prefill = qwen4 && !qwen4_mtp && !qwen4_dflash2 &&
            qwen4_grouped_prefill.can_use(
                *qwen4, qwen4_offload.get(), T, num_seqs, vision_len,
                prev_sample_slots_ptr, prev_sample_slots_len, grouped_micro_chunk);

        // Reject invalid batches before recovery can clear the preceding step's exports.
        glm5::Segment segments[glm5::max_sequences]{};
        if (use_glm5) {
            for (size_t s = 0; s < num_seqs; ++s) {
                const int start = query_starts_ptr[s];
                const int rows = query_starts_ptr[s + 1] - start;
                const int pos = context_lens_ptr[s] - rows;
                const int index = penalty_state.get_or_alloc_standalone_slot(seq_ids_ptr[s], stream);
                if (index >= glm5::max_sequences || (pos && glm.length[index] != pos))
                    throw std::runtime_error("GLM requires contiguous sequence state");
                for (int j = 0; j < rows; ++j)
                    if (positions_ptr[start + j] != uint32_t(pos + j))
                        throw std::runtime_error("invalid GLM token position");
                segments[s] = {index, pos, start, rows};
            }
        }
        bool q4_state_mutated = false;
        try {
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
        update_text_priority();
#endif
        if (vision_len) {
            image_grid.ensure(token_ids_len * sizeof(ushort2));
            media.grid = image_grid.as<ushort2>();
            check_cuda(cudaMemsetAsync(media.grid, 0, token_ids_len * sizeof(ushort2), stream), "clear image offsets");
        }
        if (qwen4) {
            const size_t scratch_T = use_grouped_prefill ? static_cast<size_t>(grouped_micro_chunk) : T;
            qwen4->ensure_scratchpads(*this, scratch_T, NS, num_seqs, ensure_blocks, nullptr, T);
            if (qwen4_mtp) {
                const size_t hidden_bytes = T * qwen4->cfg.hc_count * cfg.hidden_size * sizeof(__half);
                if (qwen4->mtp_target_hidden.ensure(hidden_bytes)) qwen4->invalidate_decode();
                if (qwen4_mtp_rounds) qwen4_mtp->ensure_step_scratch(T, num_seqs);
            }
        } else {
            ensure_scratchpads(T, NS, num_seqs, blocks);
        }
        const size_t id_capacity = eagle ? std::max<size_t>(T, speculative::sample_rows) : T;
        slot.metadata.ensure(bytes + (adapters.max_rank ? id_capacity * sizeof(uint32_t) : 0));
        slot.pooling = embedding_dim != 0;
        slot.count = slot.pooling ? num_seqs * embedding_dim : NS;
        size_t result_bytes = slot.count * (slot.pooling ? sizeof(float) : sizeof(uint32_t));
        slot.snapshot.ensure(result_bytes);
        slot.tokens.ensure(result_bytes);
        StepMetadata meta(slot.metadata.ptr, T, NS, num_seqs);
        for (size_t i = 0; i < NS; ++i) {
            const auto& p = sampling_ptr[i];
            uint64_t id = sample_seq_ids_ptr[i];
            uint64_t step = 0;
            if (p.temperature > 0) step = p.seed ? sample_steps[id]++ : unseeded_step++;
            meta.sampling[i] = {p.seed ? p.seed : random_seed, step, p.temperature, p.top_p, p.top_k,
                                p.presence_penalty, p.frequency_penalty, p.repetition_penalty};
        }
        for (size_t i = 0; i < T; ++i) {
            int32_t prev = prev_sample_slots_len ? prev_sample_slots_ptr[i] : -1;
            meta.tokens[i] = prev < 0 ? token_ids_ptr[i] : static_cast<uint32_t>(~prev);
        }
        std::memcpy(meta.positions, positions_ptr, T * sizeof(uint32_t));
        std::memcpy(meta.slots, slot_mapping_ptr, T * sizeof(int32_t));
        std::memcpy(meta.contexts, context_lens_ptr, num_seqs * sizeof(uint32_t));
        std::memcpy(meta.starts, query_starts_ptr, (num_seqs + 1) * sizeof(uint32_t));
        if (NS) std::memcpy(meta.indices, sample_token_indices_ptr, NS * sizeof(uint32_t));
        for (size_t s = 0; s < num_seqs; ++s) {
            std::memcpy(meta.tables + s * stride, block_tables_ptr + s * max_blocks_per_seq,
                        max_blocks_per_seq * sizeof(int32_t));
        }
        // A cached BF16 prompt can have a single row left. Preserve the prefill
        // projection when its reduction differs from the decode projection.
        const bool bf16_prefill = !use_exl3 && !cfg.use_fp8 && has_prefill;
        const bool dense_graph = !qwen4 && decode_layout && (!bf16_prefill || stable_bf16());
        size_t limit = eagle ? eagle::batch_limit(use_exl3) : 1;
        bool can_prime = draft && num_seqs == NS && NS <= limit;
        bool eligible = !defer_sample && can_prime;
        bool speculate = eligible && draft->active == int(NS) && dense_graph && !has_prefill && prev_sample_slots_len;
        for (size_t i = 0; can_prime && i < NS; ++i) {
            can_prime = sample_token_indices_ptr[i] == query_starts_ptr[i+1]-1;
            eligible &= can_prime && sampling_ptr[i].temperature == 0;
            if (speculate) {
                const auto& prev = draft->owners[i];
                speculate = prev_sample_slots_ptr[i] == int(i) && sample_seq_ids_ptr[i] == prev.id &&
                            prev.adapter == (adapter_count ? adapter_ids[i] : 0u) &&
                            context_lens_ptr[i] == prev.context+1 && positions_ptr[i] == prev.position+1;
            }
        }
        speculate &= eligible;
        slot.verified = speculate && eagle_rounds;
        if (slot.verified) {
            result_bytes = 3 * NS * sizeof(uint32_t);
            slot.snapshot.ensure(result_bytes);
            slot.tokens.ensure(result_bytes);
        }
        bool prime = eagle && (eligible || (eagle_rounds && can_prime)) && !speculate;
        if (prime && T > NS && prev_sample_slots_len) {
            // Prompt KV projection reads the shifted, explicit token IDs.
            for (size_t i = 1; i < T; ++i) if (prev_sample_slots_ptr[i] >= 0) prime = false;
        }
        auto graph = speculate ? speculative_graph(max_blocks_per_seq, NS) :
                     dense_graph && (!prime || eagle_rounds) ? decode_graph(T, max_blocks_per_seq, defer_sample) : nullptr;
        const uint32_t bslot = next_slot & 1u;
        const uint32_t* step_prev_tokens = slots[next_slot ^ 1].snapshot.as<uint32_t>();
        const uint8_t* step_skip_mask_dev = nullptr;
        check_cuda(cudaEventRecord(slot.started, stream), "record step start");
        check_cuda(cudaMemcpyAsync(d_meta_packed.ptr, slot.metadata.ptr, bytes, cudaMemcpyHostToDevice, stream), "upload step");
        if (adapters.max_rank) {
            auto* ids = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(slot.metadata.ptr) + bytes);
            // A single request can switch from its tree to a full copy chain inside the graph.
            const size_t adapter_rows = !speculate ? T : NS == 1 ? speculative::chain :
                NS * eagle::shape_for(static_cast<int>(NS)).nodes;
            if (speculate) {
                const size_t width = adapter_rows / num_seqs;
                for (size_t i = 0; i < num_seqs; ++i)
                    std::fill(ids + i * width, ids + (i + 1) * width, adapter_count ? adapter_ids[i] : 0u);
            } else {
                for (size_t i = 0; i < num_seqs; ++i)
                    std::fill(ids + query_starts_ptr[i], ids + query_starts_ptr[i+1], adapter_count ? adapter_ids[i] : 0u);
            }
            check_cuda(cudaMemcpyAsync(adapters.ids.ptr, ids, adapter_rows * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, stream), "upload LoRA row ids");
        }
        if (has_logit_mask) {
            const size_t mask_bytes = vocab_masks_len * sizeof(uint32_t);
            const size_t off_bytes = mask_seq_offsets_len * sizeof(int32_t);
            slot.logit_masks.ensure(mask_bytes);
            slot.mask_offsets.ensure(off_bytes);
            d_logit_masks.ensure(mask_bytes);
            d_mask_offsets.ensure(off_bytes);
            std::memcpy(slot.logit_masks.ptr, vocab_masks_ptr, mask_bytes);
            std::memcpy(slot.mask_offsets.ptr, mask_seq_offsets_ptr, off_bytes);
            check_cuda(cudaMemcpyAsync(d_logit_masks.ptr, slot.logit_masks.ptr, mask_bytes, cudaMemcpyHostToDevice, stream),
                       "upload logit masks");
            check_cuda(cudaMemcpyAsync(d_mask_offsets.ptr, slot.mask_offsets.ptr, off_bytes, cudaMemcpyHostToDevice, stream),
                       "upload mask offsets");
        }
        if (draft) {
            if (!speculate) {
                if (!eagle) {
                    check_cuda(cudaMemsetAsync(draft->tree.ptr, 0, sizeof(speculative::Tree), stream), "discard speculative tree");
                }
                speculative::remember<<<(T+255)/256, 256, 0, stream>>>(
                    StepMetadata(d_meta_packed.ptr, T, NS, num_seqs), T, out_tokens_dev.as<uint32_t>(),
                    token_history.as<uint32_t>());
                check_cuda(cudaGetLastError(), "record token history");
            }
            bool track = eagle ? prime || speculate : eligible;
            draft->active = track ? NS : 0;
            for (int i = 0; i < draft->active; ++i) {
                draft->owners[i] = {sample_seq_ids_ptr[i], context_lens_ptr[i], positions_ptr[sample_token_indices_ptr[i]],
                                    adapter_count ? adapter_ids[i] : 0u};
            }
        }
        auto prepare_step_penalties = [&]() {
            if (qwen4) {
                penalty_state.ensure_capacity(qwen4->pool_capacity, stream);
            }
            if (vision_len > 0 && vision_ptr) {
                penalty_state.h_skip_mask[bslot].ensure(T);
                penalty_state.d_skip_mask[bslot].ensure(T);
                auto* hm = penalty_state.h_skip_mask[bslot].as<uint8_t>();
                std::memset(hm, 0, T);
                for (size_t i = 0; i < vision_len; ++i) {
                    std::memset(hm + vision_ptr[i].batch_offset, 1, vision_ptr[i].count);
                }
                check_cuda(cudaMemcpyAsync(penalty_state.d_skip_mask[bslot].ptr, hm, T,
                                           cudaMemcpyHostToDevice, stream), "upload penalty skip mask");
                step_skip_mask_dev = penalty_state.d_skip_mask[bslot].as<uint8_t>();
            }
            StepMetadata dmeta(d_meta_packed.ptr, T, NS, num_seqs);
            const bool have_seq_ids = (seq_ids_ptr != nullptr && seq_ids_len == num_seqs);
            const bool fallback_sample_ids = (!have_seq_ids && sample_seq_ids_ptr != nullptr && NS == num_seqs);
            if (have_seq_ids || fallback_sample_ids) {
                for (size_t s = 0; s < num_seqs; ++s) {
                    const uint64_t sid = have_seq_ids ? seq_ids_ptr[s] : sample_seq_ids_ptr[s];
                    const int pslot = qwen4 ? qwen4->find_seq_slot(sid)
                                            : penalty_state.get_or_alloc_standalone_slot(sid, stream);
                    if (pslot < 0) continue;
                    const uint32_t qs = query_starts_ptr[s];
                    const uint32_t qe = query_starts_ptr[s + 1];
                    const uint32_t q_len = qe - qs;
                    const bool was_seeded = (penalty_state.seq_seeded.erase(sid) > 0);
                    if (context_lens_ptr[s] == q_len && !was_seeded) {
                        penalty_state.reset_slot_gpu(pslot, stream);
                    }
                    penalty_mark_prompt_kernel<<<(q_len + 255) / 256, 256, 0, stream>>>(
                        dmeta.tokens, qs, qe,
                        penalty_state.prompt_seen.as<uint32_t>() + static_cast<size_t>(pslot) * penalty_state.mask_words,
                        static_cast<int>(cfg.vocab_size), step_prev_tokens, step_skip_mask_dev);
                    check_cuda(cudaGetLastError(), "penalty_mark_prompt_kernel");
                }
            }
            if (NS > 0) {
                penalty_state.h_sample_slots[bslot].ensure(NS * sizeof(int32_t));
                penalty_state.d_sample_slots[bslot].ensure(NS * sizeof(int32_t));
                auto* hs = penalty_state.h_sample_slots[bslot].as<int32_t>();
                for (size_t i = 0; i < NS; ++i) {
                    const uint64_t sid = sample_seq_ids_ptr[i];
                    hs[i] = qwen4 ? qwen4->find_seq_slot(sid)
                                  : penalty_state.get_or_alloc_standalone_slot(sid, stream);
                }
                check_cuda(cudaMemcpyAsync(penalty_state.d_sample_slots[bslot].ptr, hs,
                                           NS * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                           "upload penalty sample slots");
            }
        };
        if (qwen4) {
            StepSlot& prev_slot = slots[next_slot ^ 1];
            q4_state_mutated = true;
            qwen4->prepare_step_host(next_slot, token_ids_ptr, prev_sample_slots_ptr, prev_sample_slots_len,
                                     prev_slot.tokens.as<uint32_t>(), prev_slot.copied,
                                     T, query_starts_ptr, context_lens_ptr,
                                     seq_ids_ptr, num_seqs, vision_seqs, stream);
            prepare_step_penalties();
            if (qwen4_mtp) {
                if (qwen4_mtp_rounds) {
                    qwen4_mtp_rounds->ensure_auto_prime_scratch(*qwen4, *qwen4_mtp, T, num_seqs, stream);
                }
                for (size_t s = 0; s < num_seqs; ++s) {
                    uint32_t q_len = query_starts_ptr[s + 1] - query_starts_ptr[s];
                    if (context_lens_ptr[s] == q_len) {
                        int slot_id = qwen4->find_seq_slot(seq_ids_ptr[s]);
                        qwen4_mtp->invalidate_seq(slot_id);
                        if (qwen4_mtp_rounds) qwen4_mtp_rounds->invalidate_seq(slot_id);
                    }
                }
            }
            if (qwen4_dflash2) {
                qwen4_dflash2->ensure_pool_capacity(qwen4->pool_capacity, stream);
                for (size_t s = 0; s < num_seqs; ++s) {
                    uint32_t q_len = query_starts_ptr[s + 1] - query_starts_ptr[s];
                    if (context_lens_ptr[s] == q_len) {
                        int slot_id = qwen4->find_seq_slot(seq_ids_ptr[s]);
                        qwen4_dflash2->reset_slot(slot_id, 0, stream);
                        if (qwen4_dflash2_rounds) qwen4_dflash2_rounds->invalidate_seq(slot_id);
                    }
                }
            }
            if (use_grouped_prefill) {
                qwen4::grouped_prefill::run_layer_grouped_prefill(
                    qwen4_grouped_prefill, *qwen4, *this, next_slot,
                    static_cast<int>(T), static_cast<int>(stride), static_cast<int>(NS),
                    context_lens_ptr[0], sample_token_indices_ptr, defer_sample);
            } else {
                qwen4->forward(*this, next_slot, static_cast<int>(T), static_cast<int>(num_seqs),
                               static_cast<int>(stride), static_cast<int>(NS), max_ctx_len, max_q_len, media,
                               decode_layout, defer_sample);
            }
            if (qwen4_mtp) qwen4->mtp_target_hidden_rows = static_cast<int>(T);
        } else if (use_glm5) {
            prepare_step_penalties();
            StepMetadata device(d_meta_packed.ptr, T, NS, num_seqs);
            for (size_t s = 0; s < num_seqs; ++s) {
                const auto& seg = segments[s];
                glm.length[seg.slot] = 0;
                if (glm_rounds) glm_rounds->remember(*this, device.tokens + seg.start, seg.rows,
                                                      seg.slot, seg.pos, out_tokens_dev.as<uint32_t>());
            }
            glm.forward(*this, device.tokens, T, segments, num_seqs, device.indices, NS, logits_buf.as<__half>());
            if (glm_rounds && glm_rounds->mtp) {
                for (size_t s = 0; s < num_seqs; ++s)
                    glm_rounds->mtp->prefill(*this, segments[s], glm_rounds->history.as<uint32_t>());
            }
        } else if (graph) {
            prepare_step_penalties();
            check_cuda(cudaGraphLaunch(graph, stream), "launch decode graph");
        } else {
            if (!embedding_dim) prepare_step_penalties();
            auto pass = prime ? Pass::Prime : Pass::Normal;
            if (use_exl3) launch_general_forward<__half>(T, num_seqs, stride, NS, media, 1, pass, defer_sample);
            else launch_general_forward<__nv_bfloat16>(T, num_seqs, stride, NS, media, 1, pass, defer_sample, bf16_prefill);
        }

        if (defer_sample && NS > 0) {
            StepMetadata real_meta(d_meta_packed.ptr, T, NS, num_seqs);
            const int V = static_cast<int>(cfg.vocab_size);
            const SamplingWorkspaceView sws = ensure_sampling_workspace(static_cast<int>(NS));
            auto run_deferred_sample = [&](auto tag) {
                using Scalar = decltype(tag);
                constexpr bool is_fp16 = std::is_same_v<Scalar, __half>;
                if (any_penalties) {
                    apply_penalties_kernel<Scalar><<<dim3((V + 1023) / 1024, NS), 256, 0, stream>>>(
                        logits_buf.as<Scalar>(), real_meta.sampling,
                        penalty_state.gen_counts.as<uint32_t>(),
                        penalty_state.prompt_seen.as<uint32_t>(),
                        penalty_state.d_sample_slots[bslot].as<int32_t>(),
                        nullptr, nullptr, nullptr, nullptr,
                        static_cast<int>(NS), V, V, penalty_state.mask_words,
                        false, 0, 1, 0);
                    check_cuda(cudaGetLastError(),
                               is_fp16 ? "apply_penalties_kernel(step fp16)" : "apply_penalties_kernel(step bf16)");
                }
                if (has_logit_mask) {
                    perfuse_logit_mask::apply_logit_mask_kernel<Scalar><<<static_cast<int>(NS), 256, 0, stream>>>(
                        logits_buf.as<Scalar>(), d_logit_masks.as<uint32_t>(),
                        d_mask_offsets.as<int32_t>(), static_cast<int>(NS), V);
                    check_cuda(cudaGetLastError(),
                               is_fp16 ? "apply_logit_mask_kernel(fp16)" : "apply_logit_mask_kernel(bf16)");
                }
                check_cuda(launch_sample_logits<Scalar>(
                    stream, logits_buf.as<Scalar>(), real_meta.sampling, out_tokens_dev.as<uint32_t>(),
                    static_cast<int>(NS), V, &sws),
                    is_fp16 ? "launch_sample_logits(deferred fp16)" : "launch_sample_logits(deferred bf16)");
            };
            if (qwen4 || use_exl3) run_deferred_sample(__half{});
            else run_deferred_sample(__nv_bfloat16{});
        }

        // Commit generated tokens into GPU-resident gen_counts (counted exactly once when sampled).
        if (NS > 0) {
            penalty_commit_samples_kernel<<<(NS + 255) / 256, 256, 0, stream>>>(
                out_tokens_dev.as<uint32_t>(),
                penalty_state.d_sample_slots[bslot].as<int32_t>(),
                penalty_state.gen_counts.as<uint32_t>(),
                static_cast<int>(NS), static_cast<int>(cfg.vocab_size));
            check_cuda(cudaGetLastError(), "penalty_commit_samples_kernel");
        }

        if (embedding_dim) {
            const int h = cfg.hidden_size;
            // Each query ends at starts[s+1]-1. Reuse the T-row prefill scratch
            // so pooled rows never need sampling slots or vocabulary logits.
            StepMetadata device(d_meta_packed.ptr, T, NS, num_seqs);
            auto* pooled = normed_buf.as<__nv_bfloat16>();
            rmsnorm_kernel<true><<<num_seqs, 256, 0, stream>>>(hidden_buf.as<__nv_bfloat16>(),
                final_norm.as<__nv_bfloat16>(), pooled, num_seqs, h, cfg.rms_norm_eps, device.starts + 1);
            check_cuda(cudaGetLastError(), "gather pooled final norm");
            pool_embedding<<<num_seqs, 32, 0, stream>>>(pooled,
                slot.snapshot.as<float>(), embedding_dim, h);
            check_cuda(cudaGetLastError(), "pool last token");
        }

        // The next embedding reads out_tokens_dev directly. Snapshot before its sampler overwrites it.
        if (NS) {
            check_cuda(cudaMemcpyAsync(slot.snapshot.ptr, out_tokens_dev.ptr, result_bytes,
                                       cudaMemcpyDeviceToDevice, stream), "snapshot samples");
        }
        if (qwen4_mtp_rounds) {
            qwen4_mtp_rounds->auto_prime_after_step(
                *this, *qwen4, *qwen4_mtp, next_slot,
                T, step_prev_tokens,
                query_starts_ptr, context_lens_ptr, num_seqs,
                stride, max_ctx_len, max_q_len,
                StepMetadata(d_meta_packed.ptr, T, NS, num_seqs),
                step_skip_mask_dev, media.count ? &media : nullptr);
        }
        if (qwen4_dflash2_rounds) {
            qwen4_dflash2_rounds->auto_prime_after_step(
                *this, *qwen4, *qwen4_dflash2,
                step_prev_tokens,
                query_starts_ptr, context_lens_ptr,
                seq_ids_ptr, num_seqs,
                StepMetadata(d_meta_packed.ptr, T, NS, num_seqs),
                step_skip_mask_dev);
        }
        check_cuda(cudaEventRecord(slot.computed, stream), "record compute");
        check_cuda(cudaStreamWaitEvent(copy_stream, slot.computed, 0), "wait for samples");
        if (result_bytes) {
            check_cuda(cudaMemcpyAsync(slot.tokens.ptr, slot.snapshot.ptr, result_bytes,
                                       cudaMemcpyDeviceToHost, copy_stream), "download samples");
        }
        check_cuda(cudaEventRecord(slot.copied, copy_stream), "record copy");
        if (prime) {
            StepMetadata real(d_meta_packed.ptr, T, NS, num_seqs);
            if (use_exl3) eagle->prefill<__half>(*this, real, T, media.grid, NS);
            else eagle->prefill<__nv_bfloat16>(*this, real, T, media.grid, NS);
        }
        if (eagle_rounds) {
            eagle_rounds->after_step(*this, bslot, T, NS, num_seqs, meta,
                                     adapter_count ? adapter_ids : nullptr, prime, speculate);
        }
        } catch (...) {
            if (draft) draft->active = 0;
            if (eagle_rounds) eagle_rounds->primed = 0;
            recover_after_submit_failure();
            // Sampling can overwrite the preceding ticket before priming fails.
            // Invalidate the relay if even its saved copy cannot be restored.
            if (last_count &&
                (cudaMemcpyAsync(out_tokens_dev.ptr, slots[next_slot ^ 1].snapshot.ptr,
                                 last_count * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                 cudaStreamSynchronize(stream) != cudaSuccess)) {
                last_count = 0;
            }
            if (q4_state_mutated && qwen4) {
                if (use_grouped_prefill) {
                    qwen4_grouped_prefill.on_step_collected(next_slot);
                    qwen4_grouped_prefill.release_transient_vram();
                }
                for (size_t s = 0; s < num_seqs; ++s) {
                    const uint64_t sid = seq_ids_ptr[s];
                    qwen4->set_committed_len(sid, 0u);
                    if (qwen4_mtp || qwen4_mtp_rounds || qwen4_dflash2_rounds) {
                        int slot_id = qwen4->find_seq_slot(sid);
                        if (qwen4_mtp) qwen4_mtp->invalidate_seq(slot_id);
                        if (qwen4_mtp_rounds) qwen4_mtp_rounds->invalidate_seq(slot_id);
                        if (qwen4_dflash2_rounds) qwen4_dflash2_rounds->invalidate_seq(slot_id);
                    }
                }
            }
            throw;
        }
        if (qwen4) {
            for (size_t s = 0; s < num_seqs; ++s) {
                qwen4->set_committed_len(seq_ids_ptr[s], context_lens_ptr[s]);
            }
        }
        if (use_glm5)
            for (size_t s = 0; s < num_seqs; ++s) glm.length[segments[s].slot] = context_lens_ptr[s];
        slot.pending = true;
        last_count = NS;
        uint32_t submitted = next_slot;
        next_slot ^= 1;
        return submitted;
    }

    void collect_step(uint32_t index, void* tokens, size_t count, bool embedding = false) {
        last_step_gpu_us = 0;
        if (index >= 2 || !slots[index].pending) throw std::runtime_error("invalid or idle step slot");
        StepSlot& slot = slots[index];
        slot.pending = false;
        cudaError_t sync_rc = cudaEventSynchronize(slot.copied);
        if (qwen4) qwen4_grouped_prefill.on_step_collected(index);
        if (sync_rc != cudaSuccess) {
            if (glm_rounds) glm_rounds->poisoned = true;
            if (eagle_rounds) eagle_rounds->poisoned = true;
            if (qwen4_mtp_rounds && qwen4_mtp) qwen4_mtp->poisoned = true;
            if (qwen4_dflash2_rounds) qwen4_dflash2_rounds->poisoned = true;
            check_cuda(sync_rc, "collect step");
        }
        if (slot.pooling != embedding || slot.count != count || (count && !tokens))
            throw std::runtime_error("collect_step output length mismatch");
        if (count) std::memcpy(tokens, slot.tokens.ptr, count * (embedding ? sizeof(float) : sizeof(uint32_t)));
        last_step_drafts = {};
        if (slot.verified) {
            const auto* drafts = slot.tokens.as<uint32_t>() + count;
            for (size_t i = 0; i < count; ++i) {
                if (!drafts[i]) continue;
                ++last_step_drafts.rounds;
                last_step_drafts.drafted += drafts[i];
                last_step_drafts.accepted += drafts[count + i];
                last_step_drafts.max_drafts = std::max(last_step_drafts.max_drafts, drafts[i]);
            }
        }
        float elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, slot.started, slot.computed), "measure step time");
        if (std::isfinite(elapsed_ms) && elapsed_ms > 0.0f) {
            uint64_t us = static_cast<uint64_t>(elapsed_ms * 1000.0f + 0.5f);
            last_step_gpu_us = us > 0 ? us : 1u;
        }
    }

    int32_t try_grouped_prefill(
        uint64_t seq_id,
        uint8_t seq_reset,
        const uint32_t* token_ids_ptr,
        size_t token_ids_len,
        uint32_t start_pos,
        const int32_t* slot_mapping_ptr,
        size_t slot_mapping_len,
        const int32_t* block_table_ptr,
        size_t block_table_len,
        uint32_t chunk_size,
        uint8_t do_sample,
        const PerfuseCudaSamplingParams* sampling_params,
        uint32_t* out_sampled_token
    ) {
        if (!finalized) throw std::runtime_error("model is not finalized");
        if (slots[0].pending || slots[1].pending ||
            (qwen4_mtp_rounds && qwen4_mtp_rounds->pending) ||
            (qwen4_dflash2_rounds && qwen4_dflash2_rounds->pending)) {
            throw std::runtime_error("cannot run grouped prefill while a step or speculative round is pending");
        }
        if (!token_ids_ptr || !slot_mapping_ptr || !block_table_ptr ||
            (do_sample != 0u && (!sampling_params || !out_sampled_token))) {
            throw std::runtime_error("null pointer passed to try_grouped_prefill");
        }
        if (token_ids_len == 0 || token_ids_len != slot_mapping_len || chunk_size == 0) {
            throw std::runtime_error("invalid token/slot/chunk length in try_grouped_prefill");
        }
        if (do_sample != 0u) {
            validate_sampling_params(*sampling_params);
        }

        const uint64_t end_ctx_64 = static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(token_ids_len);
        if (end_ctx_64 > static_cast<uint64_t>(cfg.max_seq_len) ||
            end_ctx_64 > static_cast<uint64_t>(total_kv_slots)) {
            throw std::runtime_error("grouped prefill exceeds max_seq_len or KV cache capacity");
        }
        if ((start_pos == 0u) != (seq_reset != 0u)) {
            throw std::runtime_error("grouped prefill seq_reset must match start_pos == 0");
        }
        const uint32_t end_ctx_len = static_cast<uint32_t>(end_ctx_64);
        const uint32_t needed_blocks = (end_ctx_len + block_size - 1u) / block_size;
        if (needed_blocks > block_table_len) {
            throw std::runtime_error("block_table too small for grouped prefill context_len");
        }
        for (uint32_t b = 0; b < needed_blocks; ++b) {
            if (block_table_ptr[b] < 0 || static_cast<uint32_t>(block_table_ptr[b]) >= num_kv_blocks) {
                throw std::runtime_error("invalid physical block id in grouped prefill");
            }
        }
        for (size_t i = 0; i < token_ids_len; ++i) {
            if (token_ids_ptr[i] >= cfg.vocab_size) {
                throw std::runtime_error("token id out of range in grouped prefill");
            }
            const uint32_t p = start_pos + static_cast<uint32_t>(i);
            const int32_t expected_slot =
                block_table_ptr[p / block_size] * static_cast<int32_t>(block_size) +
                static_cast<int32_t>(p % block_size);
            if (slot_mapping_ptr[i] != expected_slot) {
                throw std::runtime_error("slot_mapping does not match block_table in grouped prefill");
            }
        }

        // Eligibility checks (clean return 1 with zero mutated state).
        if (!qwen4 || !qwen4->tiered_kv_active() || !qwen4->qsa_active ||
            !qwen4->tiered_kv_pool.active() || qwen4->export_layer_mask != 0) {
            return 1;
        }
        if (start_pos > 0u) {
            const int existing_slot = qwen4->find_seq_slot(seq_id);
            if (existing_slot < 0 || qwen4->seq_has_vision(seq_id) ||
                qwen4->committed_len(seq_id) != start_pos) {
                return 1;
            }
            if (qwen4_mtp_rounds && qwen4_mtp_rounds->initialized) {
                if (static_cast<size_t>(existing_slot) >= qwen4_mtp_rounds->progress.size() ||
                    qwen4_mtp_rounds->progress[existing_slot].length != start_pos) {
                    return 1;
                }
            }
            if (qwen4_dflash2_rounds && qwen4_dflash2_rounds->initialized) {
                if (static_cast<size_t>(existing_slot) >= qwen4_dflash2_rounds->progress.size() ||
                    qwen4_dflash2_rounds->progress[existing_slot].length != start_pos) {
                    return 1;
                }
            }
        }

        const uint32_t slot_tokens = qwen4->tiered_slot_tokens(block_size);
        const int single_layer_gpu_slots = static_cast<int>(qwen4->tiered_kv_blocks * (block_size / slot_tokens));
        const uint32_t total_tokens = static_cast<uint32_t>(token_ids_len);
        // The failure path drains outstanding copies before staging goes out of scope.
        grouped_prefill::HostResidualStaging staging;
        DeviceBuf dflash_tail_aux;
        DeviceBuf d_block_table;
        struct LocalEvents {
            cudaEvent_t ev[2] = {nullptr, nullptr};
            bool pending[2] = {false, false};
            void init() {
                for (int i = 0; i < 2; ++i) {
                    check_cuda(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming), "create grouped meta event");
                }
            }
            void wait(int i) {
                if (pending[i] && ev[i]) {
                    check_cuda(cudaEventSynchronize(ev[i]), "wait grouped meta event");
                    pending[i] = false;
                }
            }
            ~LocalEvents() {
                for (int i = 0; i < 2; ++i) {
                    if (pending[i] && ev[i]) (void)cudaEventSynchronize(ev[i]);
                    if (ev[i]) cudaEventDestroy(ev[i]);
                }
            }
        } meta_ev;
        bool q4_state_mutated = false;
        int slot_id = -1;
        try {
        const auto plan = grouped_prefill::GroupedPrefillPlanner::plan(
            qwen4->topology,
            qwen4->tiered_kv_active(),
            qwen4->qsa_active,
            start_pos,
            total_tokens,
            chunk_size,
            single_layer_gpu_slots,
            static_cast<int>(slot_tokens));
        if (!plan.eligible) {
            return 1;
        }

        const size_t H = cfg.hidden_size;
        const size_t HC = qwen4->cfg.hc_count;
        const size_t HC_H = HC * H;
        if (!staging.try_init(token_ids_len, HC_H, chunk_size, plan.staging_mode)) {
            return 1;
        }

        // All eligibility & host RAM checks passed; allocate scratchpads and run grouped prefill.
        const size_t max_meta_bytes = StepMetadata::bytes(chunk_size, 1, 1, block_table_len);
        qwen4->ensure_scratchpads(*this, chunk_size, 1, 1, block_table_len);
        if (qwen4_mtp) {
            const size_t hidden_bytes = static_cast<size_t>(chunk_size) * HC_H * sizeof(__half);
            if (qwen4->mtp_target_hidden.ensure(hidden_bytes)) qwen4->invalidate_decode();
            if (qwen4_mtp_rounds) qwen4_mtp->ensure_step_scratch(chunk_size, 1);
        }
        slots[0].metadata.ensure(max_meta_bytes);
        slots[1].metadata.ensure(max_meta_bytes);
        slots[0].tokens.ensure(sizeof(uint32_t));
        slots[0].snapshot.ensure(sizeof(uint32_t));
        qwen4->h_seq_slots[0].ensure(sizeof(int32_t));
        qwen4->h_seq_slots[1].ensure(sizeof(int32_t));
        qwen4->h_seq_resets[0].ensure(sizeof(uint8_t));
        qwen4->h_seq_resets[1].ensure(sizeof(uint8_t));
        if (qwen4->has_ple) {
            const size_t max_ple_bytes = static_cast<size_t>(chunk_size) *
                static_cast<size_t>(qwen4->ngram.num_heads) *
                static_cast<size_t>(qwen4->ngram.row_words) * sizeof(uint16_t);
            qwen4->h_ple_packed[0].ensure(max_ple_bytes);
            qwen4->h_ple_packed[1].ensure(max_ple_bytes);
        }

        d_block_table.ensure(block_table_len * sizeof(int32_t));
        meta_ev.init();

        const bool use_dflash_tail = (qwen4_dflash2 != nullptr && qwen4->dflash_num_taps > 0);
        uint32_t dflash_keep_tail = 0u;
        uint32_t dflash_tail_start = total_tokens;
        if (use_dflash_tail) {
            dflash_keep_tail = std::min<uint32_t>(total_tokens, static_cast<uint32_t>(qwen4_dflash2->cfg.sliding_window));
            dflash_tail_start = total_tokens - dflash_keep_tail;
            const size_t aux_bytes = static_cast<size_t>(dflash_keep_tail) *
                static_cast<size_t>(qwen4->dflash_num_taps) * H * sizeof(__nv_bfloat16);
            dflash_tail_aux.ensure(aux_bytes);
        }

            check_cuda(cudaMemcpyAsync(d_block_table.ptr, block_table_ptr,
                                       block_table_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                       "upload grouped block_table");
            qwen4::SeqRecurrentSlot& rec = qwen4->get_or_alloc_seq(seq_id, stream);
            slot_id = rec.slot_idx;
            rec.has_vision = false;
            q4_state_mutated = true;

            *qwen4->h_seq_slots[0].as<int32_t>() = slot_id;
            *qwen4->h_seq_slots[1].as<int32_t>() = slot_id;
            check_cuda(cudaMemcpyAsync(qwen4->d_seq_slots.ptr, qwen4->h_seq_slots[0].ptr,
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                       "upload grouped seq_slot");

            penalty_state.ensure_capacity(qwen4->pool_capacity, stream);
            const bool was_seeded = (penalty_state.seq_seeded.erase(seq_id) > 0);
            if (start_pos == 0u && !was_seeded) {
                penalty_state.reset_slot_gpu(slot_id, stream);
            }
            if (qwen4_mtp) {
                if (qwen4_mtp_rounds) {
                    qwen4_mtp_rounds->ensure_auto_prime_scratch(*qwen4, *qwen4_mtp, chunk_size, 1, stream);
                }
                if (start_pos == 0u) {
                    qwen4_mtp->invalidate_seq(slot_id);
                    if (qwen4_mtp_rounds) qwen4_mtp_rounds->invalidate_seq(slot_id);
                }
            }
            if (qwen4_dflash2) {
                qwen4_dflash2->ensure_pool_capacity(qwen4->pool_capacity, stream);
                if (start_pos == 0u) {
                    qwen4_dflash2->reset_slot(slot_id, 0, stream);
                    if (qwen4_dflash2_rounds) qwen4_dflash2_rounds->invalidate_seq(slot_id);
                }
            }
            if (qwen4->tiered_prefetch.active() && seq_reset != 0u) {
                qwen4->tiered_prefetch.invalidate_slot(slot_id, stream);
            }

            const bool any_penalties = (do_sample != 0u) && (
                sampling_params->presence_penalty != 0.0f ||
                sampling_params->frequency_penalty != 0.0f ||
                sampling_params->repetition_penalty != 1.0f);

            grouped_prefill::GroupedKvSession kv_session;
            kv_session.init(qwen4->tiered_kv, qwen4->tiered_kv_pool, stream);

            auto copy_dflash_tap_overlap = [&](uint32_t off, uint32_t ct, int tap_slot) {
                if (!use_dflash_tail || tap_slot < 0) return;
                const uint32_t c_end = off + ct;
                if (c_end <= dflash_tail_start) return;
                const uint32_t ov_start = std::max(off, dflash_tail_start);
                const uint32_t ov_rows = c_end - ov_start;
                const size_t pitch = static_cast<size_t>(qwen4->dflash_num_taps) * H * sizeof(__nv_bfloat16);
                const size_t width = H * sizeof(__nv_bfloat16);
                const size_t col_off = static_cast<size_t>(tap_slot) * width;
                const uint8_t* src = qwen4->dflash_aux_hidden.as<uint8_t>() +
                    static_cast<size_t>(ov_start - off) * pitch + col_off;
                uint8_t* dst = dflash_tail_aux.as<uint8_t>() +
                    static_cast<size_t>(ov_start - dflash_tail_start) * pitch + col_off;
                check_cuda(cudaMemcpy2DAsync(dst, pitch, src, pitch, width, ov_rows,
                                             cudaMemcpyDeviceToDevice, stream),
                           "copy grouped dflash tail tap");
            };

            const size_t num_groups = plan.groups.size();
            for (size_t g = 0; g < num_groups; ++g) {
                const auto& grp = plan.groups[g];
                const bool is_first_group = (g == 0);
                const bool is_last_group = (g + 1 == num_groups);

                kv_session.bind_group(grp);
                const bool all_preclaimed = (plan.need_slots <= grp.group_gpu_slots);
                if (all_preclaimed) {
                    for (int j = 0; j < grp.kv_count; ++j) {
                        const int k = grp.kv_start + j;
                        grouped_prefill::launch_preclaim_all_and_copy_prefix(
                            stream,
                            qwen4->tiered_kv[static_cast<size_t>(k)].view(),
                            d_block_table.as<int32_t>(),
                            static_cast<int>(block_table_len),
                            plan.need_slots,
                            start_pos);
                    }
                }

                const bool group_has_ple = qwen4->has_ple &&
                    static_cast<uint32_t>(qwen4->cfg.ple_layer_idx) >= grp.l_start &&
                    static_cast<uint32_t>(qwen4->cfg.ple_layer_idx) < grp.l_end;
                bool ple_used[2] = {false, false};

                for (uint32_t chunk_idx = 0, off = 0; off < total_tokens; ++chunk_idx, off += chunk_size) {
                    const uint32_t ct = std::min<uint32_t>(chunk_size, total_tokens - off);
                    const uint32_t chunk_ctx_len = start_pos + off + ct;
                    const bool chunk_reset = (off == 0u && seq_reset != 0u);
                    const bool is_last_chunk = (off + ct == total_tokens);
                    const bool want_sample = (do_sample != 0u) && is_last_group && is_last_chunk;
                    const int NS = want_sample ? 1 : 0;
                    const uint32_t mslot = chunk_idx & 1u;

                    meta_ev.wait(static_cast<int>(mslot));
                    const size_t meta_bytes = StepMetadata::bytes(ct, static_cast<size_t>(NS), 1, block_table_len);
                    StepMetadata hmeta(slots[mslot].metadata.ptr, ct, static_cast<size_t>(NS), 1);
                    if (want_sample) {
                        uint64_t step_seed = 0;
                        if (sampling_params->temperature > 0.0f) {
                            step_seed = sampling_params->seed ? sample_steps[seq_id]++ : unseeded_step++;
                        }
                        hmeta.sampling[0] = {
                            sampling_params->seed ? sampling_params->seed : random_seed,
                            step_seed,
                            sampling_params->temperature,
                            sampling_params->top_p,
                            sampling_params->top_k,
                            sampling_params->presence_penalty,
                            sampling_params->frequency_penalty,
                            sampling_params->repetition_penalty
                        };
                        hmeta.indices[0] = ct - 1u;
                    }
                    std::memcpy(hmeta.tokens, token_ids_ptr + off, static_cast<size_t>(ct) * sizeof(uint32_t));
                    for (uint32_t i = 0; i < ct; ++i) {
                        hmeta.positions[i] = start_pos + off + i;
                    }
                    std::memcpy(hmeta.slots, slot_mapping_ptr + off, static_cast<size_t>(ct) * sizeof(int32_t));
                    hmeta.contexts[0] = chunk_ctx_len;
                    hmeta.starts[0] = 0u;
                    hmeta.starts[1] = ct;
                    std::memcpy(hmeta.tables, block_table_ptr, block_table_len * sizeof(int32_t));

                    check_cuda(cudaMemcpyAsync(d_meta_packed.ptr, slots[mslot].metadata.ptr, meta_bytes,
                                               cudaMemcpyHostToDevice, stream),
                               "upload grouped chunk metadata");
                    check_cuda(cudaEventRecord(meta_ev.ev[mslot], stream), "record grouped meta h2d");
                    meta_ev.pending[mslot] = true;

                    if (chunk_idx == 0u || (chunk_idx == 1u && seq_reset != 0u)) {
                        *qwen4->h_seq_resets[mslot].as<uint8_t>() = chunk_reset ? 1u : 0u;
                        check_cuda(cudaMemcpyAsync(qwen4->d_seq_resets.ptr, qwen4->h_seq_resets[mslot].ptr,
                                                   sizeof(uint8_t), cudaMemcpyHostToDevice, stream),
                                   "upload grouped seq_reset");
                    }

                    StepMetadata dmeta(d_meta_packed.ptr, ct, static_cast<size_t>(NS), 1);

                    if (is_first_group) {
                        penalty_mark_prompt_kernel<<<(ct + 255u) / 256u, 256, 0, stream>>>(
                            dmeta.tokens, 0u, ct,
                            penalty_state.prompt_seen.as<uint32_t>() +
                                static_cast<size_t>(slot_id) * penalty_state.mask_words,
                            static_cast<int>(cfg.vocab_size), nullptr, nullptr);
                        check_cuda(cudaGetLastError(), "penalty_mark_prompt_kernel(grouped)");
#if CUDART_VERSION >= 12080
                        if (qwen4_dflash2_rounds && qwen4_dflash2_rounds->wide_suffix &&
                            token_history.ptr) {
                            qwen4_ngram::record_step_history_kernel<<<(ct + 255u) / 256u, 256, 0, stream>>>(
                                dmeta.tokens, dmeta.slots, static_cast<int>(ct),
                                token_history.as<uint32_t>(), nullptr, nullptr);
                            check_cuda(cudaGetLastError(), "qwen4_ngram::record_step_history_kernel(grouped dflash2)");
                        }
#endif
                    }

                    if (group_has_ple) {
                        if (ple_used[mslot]) {
                            check_cuda(cudaEventSynchronize(qwen4->ple_ready[mslot]), "wait grouped ple_ready");
                        }
                        auto& hist = qwen4->ple_hist_pool[static_cast<size_t>(slot_id)];
                        if (chunk_reset) {
                            hist.assign(static_cast<size_t>(qwen4->cfg.ngram_size - 1u),
                                        static_cast<int64_t>(qwen4->cfg.ple_eos_token_id));
                        }
                        const size_t ple_bytes = static_cast<size_t>(ct) *
                            static_cast<size_t>(qwen4->ngram.num_heads) *
                            static_cast<size_t>(qwen4->ngram.row_words) * sizeof(uint16_t);
                        qwen4->ngram.hash_and_gather_seq(
                            token_ids_ptr + off,
                            static_cast<int>(ct),
                            hist,
                            qwen4->h_ple_packed[mslot].as<uint16_t>());
                        check_cuda(cudaMemcpyAsync(qwen4->d_ple_packed[mslot].ptr, qwen4->h_ple_packed[mslot].ptr,
                                                   ple_bytes, cudaMemcpyHostToDevice, stream),
                                   "upload grouped ple_packed");
                        check_cuda(cudaEventRecord(qwen4->ple_ready[mslot], stream), "record grouped ple_ready");
                        ple_used[mslot] = true;
                    }

                    if (is_first_group) {
                        qwen4::expand_streams_kernel<<<ct, 256, 0, stream>>>(
                            embed_tokens.as<__half>(), dmeta.tokens, nullptr,
                            qwen4->streams_buf.as<float>(), static_cast<int>(HC), static_cast<int>(H),
                            embed_tokens_q.as<uint8_t>(), embed_tokens_scales.as<__half>());
                        check_cuda(cudaGetLastError(), "expand_streams_kernel(grouped)");
                        if (qwen4->qsa_pos_cache.ptr) {
                            qwen4_kv::qsa_record_positions_kernel<<<(ct + 255u) / 256u, 256, 0, stream>>>(
                                qwen4->qsa_pos_cache.as<qwen4_kv::QsaRopePos>(),
                                dmeta.slots, dmeta.positions, nullptr,
                                static_cast<int>(ct), static_cast<int>(qwen4->cfg.indexer_compress_ratio));
                            check_cuda(cudaGetLastError(), "qsa_record_positions_kernel(grouped)");
                        }
                    } else {
                        staging.upload_chunk(stream, off, ct, qwen4->streams_buf.as<float>());
                    }

                    const bool use_qsa_sparse =
                        qwen4->qsa_active && (chunk_ctx_len > static_cast<uint32_t>(qwen4->qsa_sparse_threshold));
                    bool pending_apply = false;
                    size_t export_slot = 0;
                    qwen4->launch_layer_range(
                        *this, mslot, static_cast<int>(ct), 1, static_cast<int>(block_table_len),
                        use_qsa_sparse, ct, false,
                        grp.l_start, grp.l_end, pending_apply, export_slot,
                        dmeta, qwen4->d_seq_slots.as<int32_t>(), qwen4->d_seq_resets.as<uint8_t>(),
                        nullptr, nullptr,
                        /*allow_async_prefetch=*/false,
                        /*grouped_preclaimed=*/all_preclaimed,
                        /*grouped_preclaim_chunk=*/!all_preclaimed);

                    if (use_dflash_tail && (off + ct > dflash_tail_start)) {
                        for (uint32_t l = grp.l_start; l < grp.l_end && l < 64u; ++l) {
                            if (qwen4->dflash_tap_slot[l] >= 0) {
                                copy_dflash_tap_overlap(off, ct, qwen4->dflash_tap_slot[l]);
                            }
                        }
                    }

                    if (!is_last_group) {
                        staging.download_chunk(stream, off, ct, qwen4->streams_buf.as<float>(), chunk_idx);
                    } else {
                        if (use_dflash_tail && qwen4->dflash_final_tap_slot >= 0 && (off + ct > dflash_tail_start)) {
                            qwen4->run_hc_mix(*this, qwen4->final_mixer, qwen4->streams_buf.as<float>(),
                                              static_cast<int>(ct), qwen4->sublayer_in.as<__half>(), nullptr, false);
                            qwen4->capture_dflash_tap(stream, static_cast<int>(ct),
                                                      qwen4->dflash_final_tap_slot,
                                                      qwen4->sublayer_in.as<__half>());
                            copy_dflash_tap_overlap(off, ct, qwen4->dflash_final_tap_slot);
                        }
                        if (qwen4->capture_mtp_hidden) {
                            const size_t n_elems = static_cast<size_t>(ct) * HC_H;
                            qwen4::streams_f32_to_f16_kernel<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(
                                qwen4->streams_buf.as<float>(), qwen4->mtp_target_hidden.as<__half>(), n_elems);
                            check_cuda(cudaGetLastError(), "streams_f32_to_f16_kernel(grouped mtp)");
                            qwen4->mtp_target_hidden_rows = static_cast<int>(ct);
                        }
                        // Final collapse, LM head, and sampling MUST run before MTP auto_prime_after_step
                        // because MTP sync reuses qwen4->streams_buf as scratch!
                        if (want_sample) {
                            const int V = static_cast<int>(cfg.vocab_size);
                            const bool decode_math = (ct == 1u);
                            qwen4->launch_final_collapse_and_lm_head(*this, dmeta, 1, decode_math, false, false);
                            penalty_state.h_sample_slots[0].ensure(sizeof(int32_t));
                            penalty_state.d_sample_slots[0].ensure(sizeof(int32_t));
                            *penalty_state.h_sample_slots[0].as<int32_t>() = slot_id;
                            check_cuda(cudaMemcpyAsync(penalty_state.d_sample_slots[0].ptr,
                                                       penalty_state.h_sample_slots[0].ptr,
                                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                                       "upload grouped penalty sample slot");
                            if (any_penalties) {
                                apply_penalties_kernel<__half><<<dim3((V + 1023) / 1024, 1), 256, 0, stream>>>(
                                    logits_buf.as<__half>(), dmeta.sampling,
                                    penalty_state.gen_counts.as<uint32_t>(),
                                    penalty_state.prompt_seen.as<uint32_t>(),
                                    penalty_state.d_sample_slots[0].as<int32_t>(),
                                    nullptr, nullptr, nullptr, nullptr,
                                    1, V, V, penalty_state.mask_words,
                                    false, 0, 1, 0);
                                check_cuda(cudaGetLastError(), "apply_penalties_kernel(grouped)");
                            }
                            const SamplingWorkspaceView sws = ensure_sampling_workspace(1);
                            check_cuda(launch_sample_logits<__half>(
                                stream, logits_buf.as<__half>(), dmeta.sampling,
                                out_tokens_dev.as<uint32_t>(), 1, V, &sws),
                                "launch_sample_logits(grouped)");
                            penalty_commit_samples_kernel<<<1, 256, 0, stream>>>(
                                out_tokens_dev.as<uint32_t>(),
                                penalty_state.d_sample_slots[0].as<int32_t>(),
                                penalty_state.gen_counts.as<uint32_t>(),
                                1, V);
                            check_cuda(cudaGetLastError(), "penalty_commit_samples_kernel(grouped)");
                            check_cuda(cudaMemcpyAsync(slots[0].tokens.ptr, out_tokens_dev.ptr,
                                                       sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                                       "download grouped sampled token");
                        }
                        if (qwen4_mtp_rounds) {
                            const uint32_t chunk_qs[2] = {0u, ct};
                            const uint32_t chunk_ctx[1] = {chunk_ctx_len};
                            qwen4_mtp_rounds->auto_prime_after_step(
                                *this, *qwen4, *qwen4_mtp, mslot,
                                static_cast<size_t>(ct), nullptr,
                                chunk_qs, chunk_ctx, 1,
                                block_table_len, chunk_ctx_len, ct,
                                dmeta, nullptr, nullptr);
                        }
                    }
                }

                // Flush bounce buffers before the next group reads host_staging.
                staging.flush_all();
                if (group_has_ple) {
                    if (ple_used[0]) check_cuda(cudaEventSynchronize(qwen4->ple_ready[0]), "flush grouped ple_ready[0]");
                    if (ple_used[1]) check_cuda(cudaEventSynchronize(qwen4->ple_ready[1]), "flush grouped ple_ready[1]");
                }
            }

            if (use_dflash_tail && qwen4_dflash2_rounds) {
                if (qwen4_dflash2_rounds->progress.size() < static_cast<size_t>(qwen4->pool_capacity)) {
                    qwen4_dflash2_rounds->progress.resize(static_cast<size_t>(qwen4->pool_capacity));
                }
                qwen4_dflash2->materialize_ctx_kv_run(
                    lt_handle, stream,
                    dflash_tail_aux.as<__nv_bfloat16>(),
                    slot_id,
                    static_cast<int>(start_pos + dflash_tail_start),
                    static_cast<int>(dflash_keep_tail));
                qwen4_dflash2_rounds->progress[static_cast<size_t>(slot_id)] = {end_ctx_len, 0, 0};
                qwen4->dflash_aux_hidden_rows = 0;
            }

            // Restore normal KV pool slices and synchronize stream before returning sampled token.
            kv_session.restore_all();
            meta_ev.wait(0);
            meta_ev.wait(1);
            if (do_sample != 0u) {
                *out_sampled_token = *slots[0].tokens.as<uint32_t>();
            }
            last_count = 0;
            qwen4->set_committed_len(seq_id, end_ctx_len);
            return 0;
        } catch (...) {
            recover_after_submit_failure();
            last_count = 0;
            if (q4_state_mutated && qwen4) {
                qwen4->set_committed_len(seq_id, 0u);
                if (slot_id >= 0) {
                    if (qwen4_mtp) qwen4_mtp->invalidate_seq(slot_id);
                    if (qwen4_mtp_rounds) qwen4_mtp_rounds->invalidate_seq(slot_id);
                    if (qwen4_dflash2_rounds) qwen4_dflash2_rounds->invalidate_seq(slot_id);
                }
            }
            throw;
        }
    }

    void seed_penalty_state(
        uint64_t seq_id,
        const uint32_t* seen_tokens_ptr,
        size_t seen_tokens_len,
        const uint32_t* gen_tokens_ptr,
        size_t gen_tokens_len,
        uint8_t reset_first
    ) {
        if (!finalized) throw std::runtime_error("model is not finalized");
        if ((glm_rounds && glm_rounds->pending) || (eagle_rounds && eagle_rounds->pending))
            throw std::runtime_error("cannot seed penalties during a speculative round");
        if ((seen_tokens_len > 0 && !seen_tokens_ptr) || (gen_tokens_len > 0 && !gen_tokens_ptr)) {
            throw std::runtime_error("null token pointer in seed_penalty_state");
        }
        if (seen_tokens_len > static_cast<size_t>(INT_MAX) || gen_tokens_len > static_cast<size_t>(INT_MAX)) {
            throw std::runtime_error("seed_penalty_state token count out of range");
        }
        int slot = -1;
        if (qwen4) {
            slot = qwen4->find_seq_slot(seq_id);
            if (slot < 0) {
                slot = qwen4->get_or_alloc_seq(seq_id, stream).slot_idx;
            }
            penalty_state.ensure_capacity(qwen4->pool_capacity, stream);
        } else {
            slot = penalty_state.get_or_alloc_standalone_slot(seq_id, stream);
        }
        if (reset_first != 0u) {
            penalty_state.reset_slot_gpu(slot, stream);
        }
        const size_t total = seen_tokens_len + gen_tokens_len;
        if (total > 0) {
            if (penalty_state.seed_h2d_pending) {
                check_cuda(cudaEventSynchronize(penalty_state.seed_h2d_done), "sync seed_penalty staging");
                penalty_state.seed_h2d_pending = false;
            }
            const size_t bytes = total * sizeof(uint32_t);
            penalty_state.h_seed_tokens.ensure(bytes);
            penalty_state.d_seed_tokens.ensure(bytes);
            auto* h_buf = penalty_state.h_seed_tokens.as<uint32_t>();
            if (seen_tokens_len > 0) {
                std::memcpy(h_buf, seen_tokens_ptr, seen_tokens_len * sizeof(uint32_t));
            }
            if (gen_tokens_len > 0) {
                std::memcpy(h_buf + seen_tokens_len, gen_tokens_ptr, gen_tokens_len * sizeof(uint32_t));
            }
            check_cuda(cudaMemcpyAsync(penalty_state.d_seed_tokens.ptr, h_buf, bytes,
                                       cudaMemcpyHostToDevice, stream), "upload seed_penalty tokens");
            check_cuda(cudaEventRecord(penalty_state.seed_h2d_done, stream), "record seed_h2d_done");
            penalty_state.seed_h2d_pending = true;

            const uint32_t* d_buf = penalty_state.d_seed_tokens.as<uint32_t>();
            if (seen_tokens_len > 0) {
                penalty_mark_prompt_kernel<<<static_cast<unsigned>((seen_tokens_len + 255) / 256), 256, 0, stream>>>(
                    d_buf, 0u, static_cast<uint32_t>(seen_tokens_len),
                    penalty_state.prompt_seen.as<uint32_t>() + static_cast<size_t>(slot) * penalty_state.mask_words,
                    static_cast<int>(cfg.vocab_size), nullptr, nullptr);
                check_cuda(cudaGetLastError(), "penalty_mark_prompt_kernel(seed)");
            }
            if (gen_tokens_len > 0) {
                penalty_add_gen_tokens_kernel<<<static_cast<unsigned>((gen_tokens_len + 255) / 256), 256, 0, stream>>>(
                    d_buf + seen_tokens_len, static_cast<uint32_t>(gen_tokens_len),
                    penalty_state.gen_counts.as<uint32_t>() + static_cast<size_t>(slot) * penalty_state.vocab_size,
                    static_cast<int>(cfg.vocab_size));
                check_cuda(cudaGetLastError(), "penalty_add_gen_tokens_kernel(seed)");
            }
        }
        penalty_state.seq_seeded.insert(seq_id);
    }

    void enable_token_history() {
        const size_t bytes = static_cast<size_t>(total_kv_slots) * sizeof(uint32_t);
        token_history.ensure(bytes);
        check_cuda(cudaMemsetAsync(token_history.ptr, 0, bytes, stream), "zero paged token history");
    }

    // Revisit live buffers after pool growth; never retain device addresses in the checkpoint layout.
    template <typename Visit>
    void checkpoint_segments(Visit visit) {
        if (!qwen4) return;
        qwen4->checkpoint_segments(visit);
        if (qwen4_mtp) {
            qwen4_mtp->checkpoint_segments(qwen4->cfg.hc_count * cfg.hidden_size, visit);
            if (qwen4_mtp_rounds) qwen4_mtp_rounds->draft_head.checkpoint_segments(visit);
        }
        if (penalty_state.mask_words) visit(penalty_state.prompt_seen, penalty_state.mask_words * sizeof(uint32_t));
    }

    void init_state_pools() {
        KvLayout layout{num_kv_blocks, block_size};
        if (qwen4) {
            qwen4->append_planes(layout, k_cache, v_cache);
            if (qwen4_mtp) qwen4_mtp->append_planes(layout, *qwen4);
        } else if (!dense_tiered.empty()) {
            for (const auto& layer : dense_tiered) layout.add_tiered(layer, dense_kv_page_bytes());
        } else {
            layout.add_attention(k_cache, v_cache, dense_kv_page_bytes());
        }
        if (token_history.ptr) layout.add(token_history, block_size * sizeof(uint32_t));

        std::vector<std::pair<void*, uint32_t>> planes;
        for (const auto& sp : layout.planes) {
            planes.emplace_back(sp.base, sp.page_bytes);
            if (sp.gpu_resident) layout.gpu_bytes += static_cast<size_t>(sp.page_bytes) * num_kv_blocks;
        }
        if (!layout.tiered.empty()) {
            tiered_invalidator.init(layout.tiered);
            tiered_gpu_kv_total_bytes = layout.gpu_bytes;
            constexpr size_t MIB = 1024ULL * 1024ULL;
            std::fprintf(stderr,
                "perfuse: tiered_kv: virt_blocks=%u, gpu_hot_blocks=%u, slot_tokens=%u, tiered_kv_gpu_mib=%llu, tiered_kv_host_mib=%llu\n",
                num_kv_blocks, unsigned(layout.tiered.front().num_gpu_blocks()), unsigned(layout.tiered.front().slot_tokens),
                static_cast<unsigned long long>((layout.gpu_bytes + MIB - 1) / MIB),
                static_cast<unsigned long long>((layout.host_bytes + MIB - 1) / MIB));
        } else {
            tiered_invalidator.destroy();
        }
        kv_pool.init_geometry(planes, num_kv_blocks, block_size);
        state_io::CheckpointLayout checkpoint;
        checkpoint_segments([&](DeviceBuf&, size_t bytes) { checkpoint.append(bytes); });
        ckpt_pool.init(checkpoint, kv_pool.io_stream);
    }

    void state_pool_configure(uint64_t host_kv_tokens, uint32_t max_gpu_ckpts, uint32_t max_host_ckpts) {
        if (!finalized) throw std::runtime_error("model must be finalized before configuring state pool");
        kv_pool.configure_host_tokens(host_kv_tokens);
        ckpt_pool.configure_limits(max_gpu_ckpts, max_host_ckpts);
    }

    PerfuseCudaStatePoolInfo state_pool_info() const {
        if (!finalized) throw std::runtime_error("model must be finalized before querying state pool info");
        PerfuseCudaStatePoolInfo info{};
        info.kv_page_bytes_gpu = tiered_invalidator.active()
            ? ((tiered_gpu_kv_total_bytes + num_kv_blocks - 1) / num_kv_blocks)
            : kv_pool.gpu_page_bytes;
        info.kv_page_bytes_host = kv_pool.host_page_stride;
        info.checkpoint_bytes = ckpt_pool.layout.total_bytes;
        info.host_kv_capacity_pages = kv_pool.capacity_pages;
        info.host_kv_allocated_pages = kv_pool.allocated_pages;
        info.gpu_checkpoints_used = ckpt_pool.gpu_used;
        info.host_checkpoints_used = ckpt_pool.host_used;
        return info;
    }

    void transfer_checkpoint_payload(int slot, void* ckpt_gpu_buf, bool restore) {
        const auto& lay = ckpt_pool.layout;
        const bool with_mtp = (qwen4_mtp && qwen4_mtp->initialized);
        const int flat_dim = static_cast<int>(qwen4->cfg.hc_count * cfg.hidden_size);
        auto* head = (qwen4_mtp_rounds && qwen4_mtp_rounds->initialized && qwen4_mtp_rounds->draft_head.enabled)
            ? &qwen4_mtp_rounds->draft_head : nullptr;

        if (with_mtp) qwen4_mtp->ensure_carry_capacity(qwen4->pool_capacity, flat_dim, stream);
        if (head) head->ensure_capacity(qwen4->pool_capacity, stream);
        if (penalty_state.mask_words) {
            penalty_state.ensure_capacity(qwen4->pool_capacity, stream);
            if (restore) penalty_state.zero_gen_counts_slot_gpu(slot, stream);
        }

        auto* cursor = static_cast<uint8_t*>(ckpt_gpu_buf);
        auto* end = cursor + lay.total_bytes;
        checkpoint_segments([&](DeviceBuf& pool, size_t size) {
            if (!size || !pool.ptr || static_cast<size_t>(slot) >= pool.bytes / size ||
                state_io::CheckpointLayout::align16(size) > static_cast<size_t>(end - cursor))
                throw std::runtime_error("checkpoint segment does not cover the sequence slot");
            auto* live = pool.as<uint8_t>() + static_cast<size_t>(slot) * size;
            check_cuda(cudaMemcpyAsync(restore ? live : cursor, restore ? cursor : live,
                                       size, cudaMemcpyDeviceToDevice, stream),
                       restore ? "restore checkpoint state" : "save checkpoint state");
            const size_t aligned = state_io::CheckpointLayout::align16(size);
            if (!restore && aligned > size) {
                check_cuda(cudaMemsetAsync(cursor + size, 0, aligned - size, stream),
                           "zero checkpoint alignment padding");
            }
            cursor += aligned;
        });
        if (cursor != end)
            throw std::runtime_error("checkpoint payload size changed after finalization");
    }

    uint64_t checkpoint_save(
        uint64_t seq_id,
        uint32_t prefix_len,
        const uint32_t* tail_tokens_ptr,
        size_t tail_tokens_len
    ) {
        if (!finalized || !qwen4) {
            throw std::runtime_error("checkpoint_save requires a finalized Qwen4 model");
        }
        if ((qwen4_mtp_rounds && qwen4_mtp_rounds->pending) ||
            (qwen4_dflash2_rounds && qwen4_dflash2_rounds->pending)) {
            throw std::runtime_error("cannot save checkpoint while a speculative round is pending");
        }
        if ((qwen4_mtp && qwen4_mtp->poisoned) ||
            (qwen4_dflash2_rounds && qwen4_dflash2_rounds->poisoned)) {
            throw std::runtime_error("Qwen4 speculative engine is poisoned after a CUDA stream failure");
        }
        if (prefix_len == 0 || prefix_len > cfg.max_seq_len || static_cast<int64_t>(prefix_len) > total_kv_slots) {
            throw std::runtime_error("prefix_len out of range for checkpoint_save");
        }
        const int slot = qwen4->find_seq_slot(seq_id);
        if (slot < 0) {
            throw std::runtime_error("checkpoint_save unknown sequence id");
        }
        const bool seq_vision = qwen4->seq_has_vision(seq_id);
        // Validate prefix_len against authoritative committed sequence length.
        if (qwen4->committed_len(seq_id) != prefix_len) {
            throw std::runtime_error("checkpoint_save prefix_len does not match committed sequence length");
        }
        if (qwen4_mtp_rounds && qwen4_mtp_rounds->initialized) {
            if (static_cast<size_t>(slot) >= qwen4_mtp_rounds->progress.size() ||
                qwen4_mtp_rounds->progress[slot].length != prefix_len) {
                throw std::runtime_error("checkpoint_save prefix_len does not match MTP committed length");
            }
        }
        if (qwen4_dflash2_rounds && qwen4_dflash2_rounds->initialized) {
            if (static_cast<size_t>(slot) >= qwen4_dflash2_rounds->progress.size() ||
                qwen4_dflash2_rounds->progress[slot].length != prefix_len) {
                throw std::runtime_error("checkpoint_save prefix_len does not match DFlash2 committed length");
            }
        }

        // Capture authoritative PLE tail history from active sequence slot; if caller also
        // passed tail_tokens, strictly verify they match the authoritative history.
        std::vector<int64_t> ple_hist;
        if (qwen4->has_ple) {
            const size_t ple_ctx = static_cast<size_t>(qwen4->cfg.ngram_size - 1);
            if (ple_ctx > 0) {
                if (qwen4->ple_stream) {
                    check_cuda(cudaStreamSynchronize(qwen4->ple_stream), "sync ple for checkpoint_save");
                }
                ple_hist = qwen4->ple_hist_pool[slot];
                if (ple_hist.size() != ple_ctx) {
                    throw std::runtime_error("checkpoint_save sequence PLE history has unexpected length");
                }
                if (tail_tokens_ptr && tail_tokens_len > 0) {
                    if (tail_tokens_len < ple_ctx) {
                        throw std::runtime_error("checkpoint_save tail_tokens shorter than ngram_size - 1");
                    }
                    for (size_t i = 0; i < ple_ctx; ++i) {
                        const uint32_t tok = tail_tokens_ptr[tail_tokens_len - ple_ctx + i];
                        if (tok >= cfg.vocab_size) {
                            throw std::runtime_error("checkpoint_save tail token id out of range");
                        }
                        if (static_cast<int64_t>(tok) != ple_hist[i]) {
                            throw std::runtime_error("checkpoint_save tail_tokens do not match sequence PLE history");
                        }
                    }
                }
            }
        }

        state_io::CheckpointEntry entry;
        entry.prefix_len = prefix_len;
        entry.has_vision = seq_vision;
        entry.ple_hist = std::move(ple_hist);
        if (qwen4_mtp && qwen4_mtp->initialized &&
            static_cast<size_t>(slot) < qwen4_mtp->carry_valid.size()) {
            entry.carry_valid = (qwen4_mtp->carry_valid[slot] != 0);
        }
        if (qwen4_mtp_rounds && qwen4_mtp_rounds->initialized) {
            if (qwen4_mtp_rounds->draft_head.enabled &&
                static_cast<size_t>(slot) < qwen4_mtp_rounds->draft_head.seq_ready.size()) {
                entry.draft_head_ready = (qwen4_mtp_rounds->draft_head.seq_ready[slot] != 0);
            }
            if (static_cast<size_t>(slot) < qwen4_mtp_rounds->progress.size()) {
                const auto& pr = qwen4_mtp_rounds->progress[slot];
                entry.mtp_progress_len = pr.length;
                entry.mtp_progress_anchor = pr.anchor;
#if CUDART_VERSION >= 12080
                entry.mtp_progress_period = token_history.ptr ? pr.period : 0u;
#else
                entry.mtp_progress_period = 0u;
#endif
            }
        }
        if (qwen4_dflash2_rounds && qwen4_dflash2_rounds->initialized) {
            if (static_cast<size_t>(slot) < qwen4_dflash2_rounds->progress.size()) {
                const auto& pr = qwen4_dflash2_rounds->progress[slot];
                entry.mtp_progress_len = pr.length;
                entry.mtp_progress_anchor = pr.anchor;
#if CUDART_VERSION >= 12080
                entry.mtp_progress_period = token_history.ptr ? pr.period : 0u;
#else
                entry.mtp_progress_period = 0u;
#endif
            }
        }

        return ckpt_pool.save_gpu_entry(stream, std::move(entry), [&](state_io::CheckpointEntry& e) {
            transfer_checkpoint_payload(slot, e.gpu_buf, false);
        });
    }

    void checkpoint_restore(
        uint64_t ckpt_id,
        uint64_t seq_id,
        uint32_t prefix_len,
        const uint32_t* tail_tokens_ptr,
        size_t tail_tokens_len
    ) {
        if (!finalized || !qwen4) {
            throw std::runtime_error("checkpoint_restore requires a finalized Qwen4 model");
        }
        if (slots[0].pending || slots[1].pending ||
            (qwen4_mtp_rounds && qwen4_mtp_rounds->pending) ||
            (qwen4_dflash2_rounds && qwen4_dflash2_rounds->pending)) {
            throw std::runtime_error("cannot restore checkpoint while a step or speculative round is pending");
        }
        if ((qwen4_mtp && qwen4_mtp->poisoned) ||
            (qwen4_dflash2_rounds && qwen4_dflash2_rounds->poisoned)) {
            throw std::runtime_error("Qwen4 speculative engine is poisoned after a CUDA stream failure");
        }
        auto it = ckpt_pool.entries.find(ckpt_id);
        if (it == ckpt_pool.entries.end()) {
            throw std::runtime_error("checkpoint_restore unknown checkpoint id");
        }
        state_io::CheckpointEntry& entry = it->second;
        if (entry.state != state_io::CheckpointEntry::State::OnGpu || !entry.gpu_buf) {
            throw std::runtime_error("checkpoint_restore requires checkpoint to be resident on GPU L1");
        }
        if (entry.prefix_len != prefix_len || entry.layout_hash != ckpt_pool.layout.layout_hash) {
            throw std::runtime_error("checkpoint_restore prefix_len or layout mismatch");
        }
        if (qwen4->find_seq_slot(seq_id) >= 0) {
            throw std::runtime_error("cannot restore checkpoint into an active sequence");
        }

        // Validate caller-provided tail_tokens against stored authoritative PLE history
        // so mismatched request tails can never silently corrupt restored PLE state.
        std::vector<int64_t> replay_ple_hist = entry.ple_hist;
        if (qwen4->has_ple) {
            const size_t ple_ctx = static_cast<size_t>(qwen4->cfg.ngram_size - 1);
            if (ple_ctx > 0) {
                if (replay_ple_hist.size() != ple_ctx) {
                    throw std::runtime_error("checkpoint_restore stored PLE history has invalid length");
                }
                if (tail_tokens_ptr && tail_tokens_len > 0) {
                    if (tail_tokens_len < ple_ctx) {
                        throw std::runtime_error("checkpoint_restore tail_tokens shorter than ngram_size - 1");
                    }
                    for (size_t i = 0; i < ple_ctx; ++i) {
                        const uint32_t tok = tail_tokens_ptr[tail_tokens_len - ple_ctx + i];
                        if (tok >= cfg.vocab_size) {
                            throw std::runtime_error("checkpoint_restore tail token id out of range");
                        }
                        if (static_cast<int64_t>(tok) != replay_ple_hist[i]) {
                            throw std::runtime_error("checkpoint_restore tail_tokens mismatch stored checkpoint PLE history");
                        }
                    }
                }
            }
        }

        if (qwen4->ple_stream) {
            check_cuda(cudaStreamSynchronize(qwen4->ple_stream), "sync ple before checkpoint_restore");
        }

        qwen4::SeqRecurrentSlot& rec = qwen4->get_or_alloc_seq(seq_id, stream);
        rec.has_vision = entry.has_vision;
        const int slot = rec.slot_idx;

        try {
            transfer_checkpoint_payload(slot, entry.gpu_buf, true);
            // Track async GPU read completion before this checkpoint can be offloaded or freed.
            entry.record_restore_use(stream);
            if (qwen4->has_ple) qwen4->ple_hist_pool[slot] = std::move(replay_ple_hist);
            if (qwen4_mtp && qwen4_mtp->initialized) {
                qwen4_mtp->carry_valid[slot] = entry.carry_valid ? 1 : 0;
            }
            if (qwen4_mtp_rounds && qwen4_mtp_rounds->initialized) {
                if (qwen4_mtp_rounds->draft_head.enabled) {
                    if (static_cast<size_t>(slot) < qwen4_mtp_rounds->draft_head.seq_ready.size()) {
                        qwen4_mtp_rounds->draft_head.seq_ready[slot] = entry.draft_head_ready ? 1 : 0;
                    }
                }
                if (qwen4_mtp_rounds->progress.size() < static_cast<size_t>(qwen4->pool_capacity)) {
                    qwen4_mtp_rounds->progress.resize(static_cast<size_t>(qwen4->pool_capacity));
                }
                qwen4_mtp_rounds->progress[slot] = {
                    entry.mtp_progress_len ? entry.mtp_progress_len : prefix_len,
                    entry.mtp_progress_anchor,
#if CUDART_VERSION >= 12080
                    token_history.ptr ? entry.mtp_progress_period : 0u
#else
                    0u
#endif
                };
            }
            if (qwen4_dflash2 && qwen4_dflash2->finalized) {
                qwen4_dflash2->ensure_pool_capacity(qwen4->pool_capacity, stream);
                qwen4_dflash2->reset_slot(slot, static_cast<int32_t>(prefix_len), stream);
            }
            if (qwen4_dflash2_rounds && qwen4_dflash2_rounds->initialized) {
                if (qwen4_dflash2_rounds->progress.size() < static_cast<size_t>(qwen4->pool_capacity)) {
                    qwen4_dflash2_rounds->progress.resize(static_cast<size_t>(qwen4->pool_capacity));
                }
                qwen4_dflash2_rounds->progress[slot] = {
                    entry.mtp_progress_len ? entry.mtp_progress_len : prefix_len,
                    entry.mtp_progress_anchor,
#if CUDART_VERSION >= 12080
                    token_history.ptr ? entry.mtp_progress_period : 0u
#else
                    0u
#endif
                };
            }
            rec.committed_len = prefix_len;
        } catch (...) {
            if (stream) cudaStreamSynchronize(stream);
            if (qwen4_mtp_rounds) qwen4_mtp_rounds->invalidate_seq(slot);
            if (qwen4_mtp) qwen4_mtp->invalidate_seq(slot);
            if (qwen4_dflash2_rounds) qwen4_dflash2_rounds->invalidate_seq(slot);
            qwen4->release_seq(seq_id);
            throw;
        }
    }

    // Shared GPU recovery after a failed step or speculative submission: independently syncs
    // all active streams without short-circuiting, clears exported hidden row counts, and
    // poisons speculative engines if any stream sync fails.
    void recover_after_submit_failure() noexcept {
        bool sync_ok = true;
        if (stream && cudaStreamSynchronize(stream) != cudaSuccess) sync_ok = false;
        if (copy_stream && cudaStreamSynchronize(copy_stream) != cudaSuccess) sync_ok = false;
        if (qwen4) {
            if (qwen4->ple_stream && cudaStreamSynchronize(qwen4->ple_stream) != cudaSuccess) {
                sync_ok = false;
            }
            if (qwen4->moe_prefetch.prefetch_stream &&
                cudaStreamSynchronize(qwen4->moe_prefetch.prefetch_stream) != cudaSuccess) {
                sync_ok = false;
            }
            if (qwen4->tiered_prefetch.prefetch_stream &&
                cudaStreamSynchronize(qwen4->tiered_prefetch.prefetch_stream) != cudaSuccess) {
                sync_ok = false;
            }
            qwen4->invalidate_decode();
            qwen4->mtp_target_hidden_rows = 0;
            qwen4->exported_layer_hidden_rows = 0;
            qwen4->dflash_aux_hidden_rows = 0;
        }
        // Scratch growth can fail after replacing some captured pointers.
        decode_graphs.clear();
        if (!sync_ok && qwen4_mtp) {
            qwen4_mtp->poisoned = true;
        }
        if (!sync_ok && eagle_rounds) eagle_rounds->poisoned = true;
        if (!sync_ok && qwen4_dflash2_rounds) {
            qwen4_dflash2_rounds->poisoned = true;
        }
    }
};

bool validate_config(const PerfuseCudaModelConfig* cfg) {
    if (!cfg) { set_error("null model config"); return false; }
    if (cfg->vocab_size == 0 || cfg->vocab_size > INT_MAX || cfg->hidden_size == 0 || cfg->intermediate_size == 0 ||
        cfg->num_hidden_layers == 0 || cfg->num_attention_heads == 0 ||
        cfg->num_key_value_heads == 0 || cfg->head_dim == 0 || cfg->max_seq_len == 0) {
        set_error("model config dimensions must be > 0");
        return false;
    }
    if (cfg->num_attention_heads % cfg->num_key_value_heads != 0) {
        set_error("num_attention_heads must be divisible by num_key_value_heads");
        return false;
    }
    if ((cfg->head_dim & 1U) != 0 || cfg->head_dim > 512) {
        set_error("head_dim must be even and <= 512");
        return false;
    }
    if (cfg->rms_norm_eps <= 0.0f || cfg->rope_theta <= 0.0f) {
        set_error("rms_norm_eps and rope_theta must be > 0");
        return false;
    }
    return true;
}

// In-place 16-bit weight conversion, bit-exact with host float round-trip across all 65,536 values.
template <bool Bf16ToFp16>
__global__ void convert_16bit_weight_inplace_kernel(uint16_t* data, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        if constexpr (Bf16ToFp16) {
            const __half h = __float2half_rn(__bfloat162float(__ushort_as_bfloat16(data[i])));
            data[i] = __half_as_ushort(h);
        } else {
            const __nv_bfloat16 b = __float2bfloat16_rn(__half2float(__ushort_as_half(data[i])));
            data[i] = __bfloat16_as_ushort(b);
        }
    }
}

} // namespace

#include "xasr_native.cuh"

extern "C" {

uint64_t perfuse_cuda_last_error(uint8_t* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return g_last_error.size();
    size_t n = std::min(g_last_error.size(), out_cap);
    std::memcpy(out_buf, g_last_error.data(), n);
    return n;
}

int32_t perfuse_cuda_asr_create(uint64_t* out) {
    return ffi_call([&] {
        if (!out) throw std::invalid_argument("missing ASR handle output");
        *out = reinterpret_cast<uintptr_t>(new cohere::Engine());
        return 0;
    });
}

int32_t perfuse_cuda_asr_load(uint64_t handle, const uint8_t* name, size_t len, uint32_t type,
                              const uint64_t* dims, size_t rank, const uint8_t* data, size_t bytes) {
    return ffi_call([&] {
        auto& asr = cohere::engine(handle);
        if (asr.stream || !name || !len) throw std::invalid_argument("invalid ASR weight upload");
        asr.weights.upload(std::string(reinterpret_cast<const char*>(name), len), type, dims, rank, data, bytes);
        return 0;
    });
}

int32_t perfuse_cuda_asr_finalize(uint64_t handle, const uint32_t* prompt, size_t len, uint32_t eos) {
    return ffi_call([&] {
        cohere::engine(handle).finalize(prompt, len, eos);
        return 0;
    });
}

int32_t perfuse_cuda_asr_submit(uint64_t handle, const uint8_t* audio, size_t bytes) {
    return ffi_call([&] {
        auto& asr = cohere::engine(handle);
        asr.submit(audio, bytes, asr.default_prompt, cohere::Engine::prompt_len);
        return 0;
    });
}

int32_t perfuse_cuda_asr_submit_prompt(uint64_t handle, const uint8_t* audio, size_t bytes,
                                       const uint32_t* prompt, size_t len) {
    return ffi_call([&] {
        cohere::engine(handle).submit(audio, bytes, prompt, len);
        return 0;
    });
}

int32_t perfuse_cuda_asr_poll(uint64_t handle, uint32_t* tokens, size_t capacity, uint32_t* count) {
    return ffi_call([&] { return cohere::engine(handle).poll(tokens, capacity, count); });
}

int32_t perfuse_cuda_asr_cancel(uint64_t handle) {
    return ffi_call([&] {
        auto& asr = cohere::engine(handle);
        if (asr.busy) {
#if CUDART_VERSION >= 12040
            asr.decoder.cancel(asr.stream);
#else
            check_cuda(cudaStreamSynchronize(asr.stream), "drain ASR submission");
#endif
            asr.busy = false;
        }
        return 0;
    });
}

void perfuse_cuda_asr_destroy(uint64_t handle) {
    delete reinterpret_cast<cohere::Engine*>(static_cast<uintptr_t>(handle));
}

// Compile-time capabilities only. Do not initialize the GPU for metadata queries.
uint32_t perfuse_cuda_build_features(void) {
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t flags = 1; // ROCm
#else
    uint32_t flags = 2; // CUDA with online FP8
#endif
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    flags |= 4;
#endif
    return flags;
}

int32_t perfuse_cuda_fp8_prefix_stable(const PerfuseCudaModelConfig* cfg, uint32_t block_size) {
    return cfg && fixed_attention_layout(*cfg, block_size) &&
           ((cfg->hidden_size | cfg->intermediate_size | cfg->vocab_size) & 15) == 0;
}

int32_t perfuse_cuda_create(const PerfuseCudaModelConfig* cfg, uint64_t* out_handle) {
    return ffi_call([&]() -> int32_t {
        if (!out_handle) { set_error("out_handle is null"); return -1; }
        if (!validate_config(cfg)) return -1;
        int dev_count = 0;
        check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
        if (dev_count <= 0) {
            throw std::runtime_error("no CUDA device available");
        }
        if (cfg->use_fp8 != 0) {
#if defined(__HIP_PLATFORM_AMD__)
            throw std::runtime_error("--fp8 online FP8 GEMM is not supported on ROCm/HIP");
#else
            int dev = 0, major = 0, minor = 0;
            check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
            check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
            check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "cc minor");
            if (major < 8 || (major == 8 && minor < 9)) {
                throw std::runtime_error("--fp8 requires an NVIDIA SM 8.9+ GPU (got SM " + std::to_string(major) + "." + std::to_string(minor) + ")");
            }
#endif
        }
        auto state = std::make_unique<Qwen3CudaState>();
        state->cfg = *cfg;
        check_cuda(cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
#if defined(__HIP_PLATFORM_AMD__)
        state->gemm_cache.owner_stream = state->stream;
#endif
        check_cuda(cudaStreamCreateWithFlags(&state->copy_stream, cudaStreamNonBlocking), "create copy stream");
        check_cublas(cublasLtCreate(&state->lt_handle), "cublasLtCreate");
        *out_handle = reinterpret_cast<uint64_t>(state.release());
        return 0;
    });
}

int32_t perfuse_cuda_configure_draft(uint64_t handle, uint32_t vocab_size) {
    return ffi_call([&]() -> int32_t {
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (!state || state->finalized || state->draft || state->qwen4_dflash2 || !state->raw_weights.empty()) {
            throw std::runtime_error("configure speculation once before loading weights");
        }
        if (state->use_glm5) {
            if ((vocab_size && vocab_size != state->cfg.vocab_size) || state->glm_rounds)
                throw std::runtime_error("invalid GLM draft configuration");
            state->glm_rounds = std::make_unique<glm5::Rounds>();
            if (vocab_size) state->glm_rounds->mtp = std::make_unique<glm5::Mtp>();
            return 0;
        }
        if (state->qwen4 || CUDART_VERSION < 12080 || state->cfg.head_dim != 128 ||
            state->cfg.max_seq_len > INT_MAX - (speculative::max_batch+1)*eagle::candidates) {
            throw std::runtime_error("speculation requires CUDA 12.8+ and 128-wide heads");
        }
        if (!vocab_size) {
            if (state->cfg.use_fp8 || !state->adapters.pending.empty()) {
                throw std::runtime_error("ngram speculation requires BF16 or EXL3 without LoRA");
            }
        } else {
            if (state->use_exl3 && !state->adapters.pending.empty()) {
                throw std::runtime_error("LoRA requires a dense BF16 or FP8 model");
            }
            const auto& c = state->cfg;
            if (vocab_size > c.vocab_size || vocab_size < eagle::beam || vocab_size > 65535 ||
                c.hidden_size % 256 || c.hidden_size > 8192 || c.intermediate_size % 8 ||
                c.intermediate_size < 3*c.hidden_size || c.num_hidden_layers < 10) {
                throw std::runtime_error("unsupported EAGLE3 target dimensions");
            }
            state->eagle = std::make_unique<eagle::Model>(vocab_size);
        }
        state->draft = std::make_unique<speculative::Decoder>();
        return 0;
    });
}

int32_t perfuse_cuda_configure_eagle_rounds(uint64_t handle, uint32_t* max_sequences) {
    return ffi_call([&]() -> int32_t {
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (!state || !max_sequences || !state->eagle || state->use_exl3 || state->finalized || state->eagle_rounds) {
            throw std::runtime_error("configure EAGLE3 rounds once on a dense EAGLE3 model before finalize");
        }
        state->eagle_rounds = std::make_unique<eagle::Rounds>();
        *max_sequences = speculative::max_batch;
        return 0;
    });
}

int32_t perfuse_cuda_configure_exl3(uint64_t handle) {
    clear_error();
    auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
    if (!state || state->cfg.use_fp8 || state->finalized ||
        state->use_fitq || state->eagle_rounds || !state->raw_weights.empty()) {
        set_error("EXL3 requires an empty model without --fp8, FITQ or managed EAGLE3 rounds");
        return -1;
    }
    state->use_exl3 = true;
    return 0;
}

int32_t perfuse_cuda_configure_glm5(uint64_t handle) {
    return ffi_call([&]() -> int32_t {
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (!state || !state->use_exl3 || state->use_glm5 || state->qwen4 || state->draft ||
            state->finalized || !state->raw_weights.empty())
            throw std::runtime_error("configure GLM once before loading EXL3 weights");
        const auto& c = state->cfg;
        if (c.hidden_size != glm5::width || c.num_hidden_layers != glm5::layer_count ||
            c.vocab_size != glm5::vocab || c.num_attention_heads != 64 || c.head_dim != 256)
            throw std::runtime_error("unsupported GLM-5.3 Flash dimensions");
        state->use_glm5 = true;
        return 0;
    });
}

int32_t perfuse_cuda_configure_qwen4(uint64_t handle, const PerfuseCudaQwen4Config* config,
                                     const uint8_t* model_dir_ptr, size_t model_dir_len) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !config) { set_error("invalid Qwen4 configuration"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (state->qwen4 || state->use_glm5 || state->draft || state->dense_int4 || state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("Qwen4 must be configured once on an empty model without a draft");
        }
        if (state->cfg.use_fp8) {
            throw std::runtime_error("--fp8 is not supported with Qwen4 EXL3");
        }
        if (config->rotary_dim == 0 || config->rotary_dim > state->cfg.head_dim || (config->rotary_dim & 1U) != 0) {
            throw std::runtime_error("Qwen4 rotary_dim must be an even integer in 2..head_dim");
        }
        auto eng = std::make_unique<qwen4::Engine>();
        eng->cfg = *config;
        if (model_dir_ptr && model_dir_len > 0) {
            eng->model_dir.assign(reinterpret_cast<const char*>(model_dir_ptr), model_dir_len);
        }
        state->qwen4 = std::move(eng);
        return 0;
    });
}

int32_t perfuse_cuda_configure_fitq(uint64_t handle) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) {
            throw std::runtime_error("FITQ must be configured after Qwen4");
        }
        if (state->finalized || !state->raw_weights.empty() ||
            state->use_exl3 || state->use_fitq || state->qwen4_offload) {
            throw std::runtime_error("FITQ requires an empty unfinalized Qwen4 model without EXL3 or offload");
        }
        if (state->cfg.use_fp8) {
            throw std::runtime_error("--fp8 is not supported with FITQ");
        }
        if (state->cfg.int8_prefill) {
            throw std::runtime_error("--int8-prefill is not supported with FITQ");
        }
        state->use_fitq = true;
        return 0;
    });
}

int32_t perfuse_cuda_fitq_matrix(
    uint64_t handle,
    const uint8_t* name, size_t name_len,
    const uint8_t* sign, size_t sign_len,
    uint32_t inputs, uint32_t outputs,
    uint32_t words, uint32_t rot_in, uint32_t rot_out,
    float unit
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        if (!name || name_len == 0) { set_error("empty FITQ matrix name"); return -1; }
        if (sign_len > 0 && !sign) { set_error("null FITQ sign pointer"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->use_fitq || state->finalized) {
            throw std::runtime_error("FITQ matrix registration requires an unfinalized FITQ model");
        }
        std::string mat_name(reinterpret_cast<const char*>(name), name_len);
        std::string sign_name = sign_len > 0
            ? std::string(reinterpret_cast<const char*>(sign), sign_len)
            : std::string();
        state->fitq_store.register_matrix(
            mat_name, sign_name, inputs, outputs, words, rot_in, rot_out, unit);
        return 0;
    });
}

int32_t perfuse_cuda_fitq_table(uint64_t handle, const uint8_t* path, size_t path_len) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        if (!path || path_len == 0) { set_error("empty FITQ table path"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->use_fitq || !state->qwen4 || state->finalized) {
            throw std::runtime_error("FITQ table registration requires an unfinalized Qwen4 FITQ model");
        }
        std::string file_path(reinterpret_cast<const char*>(path), path_len);
        if (file_path.find('\0') != std::string::npos) {
            throw std::runtime_error("FITQ table path contains NUL byte");
        }
        state->qwen4->ngram.add_fitq_file(file_path);
        return 0;
    });
}

int32_t perfuse_cuda_plan_qwen4_offload(
    uint64_t handle, uint32_t offload_mib, uint32_t max_batched_tokens,
    const uint64_t* expert_bytes_ptr, size_t expert_bytes_len,
    const uint32_t* expert_order_ptr, size_t expert_order_len) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("Qwen4 offload must be configured before loading weights");
        }
        if (offload_mib == 0) return 0;
        if (!state->qwen4 || !state->use_exl3) {
            throw std::runtime_error("--offload-mib is only supported for Qwen4 EXL3 models");
        }
        if (state->qwen4_offload) {
            throw std::runtime_error("Qwen4 offload is already configured");
        }
        auto pool = std::make_unique<qwen4::OffloadPool>();
        const PerfuseCudaVisionConfig* vision_cfg = nullptr;
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
        if (state->encoder) vision_cfg = &state->encoder->cfg;
#endif
        if (!pool->init(state->cfg, state->qwen4->cfg, offload_mib, max_batched_tokens,
                        expert_bytes_ptr, expert_bytes_len, expert_order_ptr, expert_order_len, vision_cfg)) {
            return 1;
        }
        state->qwen4_offload = std::move(pool);
        return 0;
    });
}

int32_t perfuse_cuda_plan_qwen4_embed_offload(uint64_t handle) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("Qwen4 offload must be configured before loading weights");
        }
        if (!state->qwen4 || !state->use_exl3) {
            throw std::runtime_error("--offload-mib is only supported for Qwen4 EXL3 models");
        }
        if (state->qwen4_offload) {
            throw std::runtime_error("Qwen4 offload is already configured");
        }
        auto pool = std::make_unique<qwen4::OffloadPool>();
        pool->init(state->cfg, state->qwen4->cfg, 0, 0, nullptr, 0, nullptr, 0, nullptr, /*embed_only=*/true);
        state->qwen4_offload = std::move(pool);
        return 0;
    });
}

int32_t perfuse_cuda_supports_grouped_prefill(uint64_t handle) {
    if (!handle) return 0;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    if (!state->finalized || !state->qwen4 || !state->qwen4_offload) return 0;
    if (state->qwen4_mtp || state->qwen4_dflash2) return 0;
    if (state->qwen4_offload->layers.empty() || !state->qwen4_offload->expert_staging.ptr) return 0;
    if (state->qwen4_grouped_prefill.config.force_mode < 0) return 0;
    if (state->qwen4_grouped_prefill.config.force_mode > 0) return 1;
    const uint64_t total_experts =
        static_cast<uint64_t>(state->cfg.num_hidden_layers) *
        static_cast<uint64_t>(state->qwen4->cfg.num_experts);
    return qwen4::grouped_prefill::should_auto_enable(
        state->cfg.int8_prefill != 0,
        state->qwen4_offload->placement.experts,
        total_experts) ? 1 : 0;
}

int32_t perfuse_cuda_configure_qwen4_mtp(uint64_t handle) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (!state->qwen4 || state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("Qwen4 MTP must be configured after Qwen4 and before weights");
        }
        if (state->qwen4_dflash2) {
            throw std::runtime_error("Qwen4 MTP cannot be combined with DFlash2");
        }
        if (!state->qwen4_mtp) {
            state->qwen4_mtp = std::make_unique<qwen4_mtp::Engine>();
        }
        return 0;
    });
}

int32_t perfuse_cuda_configure_qwen4_mtp_rounds(uint64_t handle) {
    return perfuse_cuda_configure_qwen4_mtp_options(handle, UINT32_MAX, 32768, UINT32_MAX);
}

int32_t perfuse_cuda_configure_qwen4_mtp_options(uint64_t handle, uint32_t ngram_size,
                                               uint32_t ngram_window, uint32_t vocab_blocks) {
    return perfuse_cuda_configure_qwen4_mtp_policy(handle, ngram_size, ngram_window, vocab_blocks, 0);
}

int32_t perfuse_cuda_configure_qwen4_mtp_policy(uint64_t handle, uint32_t ngram_size,
                                              uint32_t ngram_window, uint32_t vocab_blocks,
                                              uint32_t wide_suffix) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (!state->qwen4 || state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("Qwen4 MTP rounds must be configured after Qwen4 and before weights");
        }
        if (state->qwen4_dflash2) {
            throw std::runtime_error("Qwen4 MTP rounds cannot be combined with DFlash2");
        }
        if (ngram_size != UINT32_MAX && ngram_size > PERFUSE_CUDA_MTP_MAX_SUFFIX) {
            throw std::runtime_error("--ngram-size must be in 0..128");
        }
        if (!ngram_window || ngram_window > INT32_MAX) {
            throw std::runtime_error("--ngram-window must be a positive 32-bit signed integer");
        }
#if CUDART_VERSION < 12080
        if (ngram_size != UINT32_MAX && ngram_size != 0) {
            throw std::runtime_error("Qwen4 MTP n-gram lookup requires CUDA Toolkit 12.8 or newer");
        }
#endif
        if (vocab_blocks != UINT32_MAX && vocab_blocks > 0 &&
            (vocab_blocks >= state->cfg.vocab_size / 128 || vocab_blocks >= qwen4_mtp::HEAD_MAX_BLOCKS)) {
            throw std::runtime_error("--mtp-vocab-blocks must select fewer than all 128-token vocabulary blocks; use 0 for full vocabulary");
        }
        if (!state->qwen4_mtp) {
            state->qwen4_mtp = std::make_unique<qwen4_mtp::Engine>();
        }
        if (!state->qwen4_mtp_rounds) {
            state->qwen4_mtp_rounds = std::make_unique<qwen4_mtp::RoundsEngine>();
        }
        auto& rounds = *state->qwen4_mtp_rounds;
#if CUDART_VERSION >= 12080
        rounds.ngram_size = ngram_size == UINT32_MAX ? 24 : static_cast<int>(ngram_size);
        rounds.ngram_window = static_cast<int>(ngram_window);
        rounds.wide_suffix = wide_suffix != 0;
#else
        (void)wide_suffix;
#endif
        rounds.require_subset_head = vocab_blocks != UINT32_MAX && vocab_blocks != 0;
        rounds.draft_head.active_blocks = vocab_blocks == UINT32_MAX
            ? qwen4_mtp::HEAD_ACTIVE_BLOCKS : static_cast<int>(vocab_blocks);
        return 0;
    });
}

int32_t perfuse_cuda_configure_dflash2(
    uint64_t handle,
    const PerfuseCudaDFlash2Config* config,
    uint32_t ngram_size,
    uint32_t ngram_window,
    uint32_t wide_suffix
) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !config) { set_error("invalid DFlash2 configuration"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) {
            throw std::runtime_error("DFlash2 requires a Qwen4 target model");
        }
        if (state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("DFlash2 must be configured before loading weights and finalize");
        }
        if (state->qwen4_mtp || state->qwen4_mtp_rounds || state->draft || state->eagle) {
            throw std::runtime_error("DFlash2 is mutually exclusive with MTP and EAGLE3/ngram speculation");
        }
        if (state->qwen4_dflash2 || state->qwen4_dflash2_rounds) {
            throw std::runtime_error("DFlash2 is already configured");
        }
        if (ngram_size != UINT32_MAX && ngram_size > PERFUSE_CUDA_MTP_MAX_SUFFIX) {
            throw std::runtime_error("--ngram-size must be in 0..128");
        }
        if (!ngram_window || ngram_window > INT32_MAX) {
            throw std::runtime_error("--ngram-window must be a positive 32-bit signed integer");
        }
#if CUDART_VERSION < 12080
        if (ngram_size != UINT32_MAX && ngram_size != 0) {
            throw std::runtime_error("DFlash2 n-gram suffix lookup requires CUDA Toolkit 12.8 or newer");
        }
#endif
        if (config->hidden_size != state->cfg.hidden_size) {
            throw std::runtime_error("DFlash2 hidden_size does not match target model");
        }
        if (config->vocab_size != state->cfg.vocab_size) {
            throw std::runtime_error("DFlash2 vocab_size does not match target model");
        }
        if (config->block_size < 2u || config->block_size - 1u > qwen4_spec::MAX_SPEC_DRAFTS) {
            throw std::runtime_error("DFlash2 block_size must be in 2..33");
        }
        if (config->num_target_layers == 0u ||
            config->num_target_layers > PERFUSE_CUDA_DFLASH2_MAX_TARGET_LAYERS) {
            throw std::runtime_error("DFlash2 num_target_layers must be in 1..8");
        }
        uint64_t seen_taps = 0;
        for (uint32_t i = 0; i < config->num_target_layers; ++i) {
            const uint32_t lid = config->target_layer_ids[i];
            if (lid >= state->cfg.num_hidden_layers || lid >= 64u) {
                throw std::runtime_error("DFlash2 target_layer_ids entry out of range");
            }
            if (((seen_taps >> lid) & 1ULL) != 0) {
                throw std::runtime_error("DFlash2 target_layer_ids contains duplicate layer id");
            }
            seen_taps |= (1ULL << lid);
        }
        if (!std::isfinite(config->rope_theta) || !(config->rope_theta > 0.0f) ||
            !std::isfinite(config->rms_norm_eps) || !(config->rms_norm_eps > 0.0f) ||
            !std::isfinite(config->output_multiplier) || !(config->output_multiplier > 0.0f) ||
            !std::isfinite(config->final_logit_softcapping) || config->final_logit_softcapping < 0.0f) {
            throw std::runtime_error("DFlash2 float hyperparameters are invalid");
        }
        qwen4_dflash2::DFlash2Config df_cfg{};
        df_cfg.hidden_size = static_cast<int>(config->hidden_size);
        df_cfg.intermediate_size = static_cast<int>(config->intermediate_size);
        df_cfg.num_hidden_layers = static_cast<int>(config->num_hidden_layers);
        df_cfg.vocab_size = static_cast<int>(config->vocab_size);
        df_cfg.num_attention_heads = static_cast<int>(config->num_attention_heads);
        df_cfg.num_key_value_heads = static_cast<int>(config->num_key_value_heads);
        df_cfg.head_dim = static_cast<int>(config->head_dim);
        df_cfg.sliding_window = static_cast<int>(config->sliding_window);
        df_cfg.block_size = static_cast<int>(config->block_size);
        df_cfg.mask_token_id = static_cast<int>(config->mask_token_id);
        df_cfg.num_context_features = static_cast<int>(config->num_target_layers);
        df_cfg.conv_kernel_size = static_cast<int>(config->conv_kernel_size);
        df_cfg.conv_group_size = static_cast<int>(config->conv_group_size);
        df_cfg.selector_rank = static_cast<int>(config->selector_rank);
        df_cfg.selector_top_k = static_cast<int>(config->selector_top_k);
        df_cfg.rope_theta = config->rope_theta;
        df_cfg.rms_norm_eps = config->rms_norm_eps;
        df_cfg.output_multiplier = config->output_multiplier;
        df_cfg.final_logit_softcapping = config->final_logit_softcapping;
        df_cfg.max_batch = 16;

        auto eng = std::make_unique<qwen4_dflash2::DFlash2Engine>();
        eng->init(df_cfg);

        auto rounds = std::make_unique<qwen4_dflash2::RoundsEngine>();
        rounds->use_block_verification = (config->use_block_verification != 0u);
#if CUDART_VERSION >= 12080
        rounds->ngram_size = (ngram_size == UINT32_MAX) ? 24 : static_cast<int>(ngram_size);
        rounds->ngram_window = static_cast<int>(ngram_window);
        rounds->wide_suffix = (wide_suffix != 0u);
#else
        (void)wide_suffix;
#endif

        state->dflash2_raw_cfg = *config;
        state->qwen4_dflash2 = std::move(eng);
        state->qwen4_dflash2_rounds = std::move(rounds);
        return 0;
    });
}

int32_t perfuse_cuda_load_dflash2_weight(
    uint64_t handle,
    const uint8_t* name_ptr, size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr, size_t shape_len,
    const uint8_t* data_ptr, size_t data_len
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        if (!name_ptr || name_len == 0) { set_error("empty DFlash2 weight name"); return -1; }
        if (shape_len > 0 && !shape_ptr) { set_error("null shape_ptr"); return -1; }
        if (data_len > 0 && !data_ptr) { set_error("null data_ptr"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (state->finalized) {
            throw std::runtime_error("cannot load DFlash2 weights after finalize");
        }
        if (!state->qwen4_dflash2) {
            throw std::runtime_error("DFlash2 is not configured");
        }
        std::string name(reinterpret_cast<const char*>(name_ptr), name_len);
        std::vector<int64_t> shape(shape_len);
        for (size_t i = 0; i < shape_len; ++i) {
            if (shape_ptr[i] < 0) {
                throw std::runtime_error("negative dimension in DFlash2 weight: " + name);
            }
            shape[i] = shape_ptr[i];
        }
        state->qwen4_dflash2->load_weight(name, dtype_code, shape, data_ptr, data_len);
        return 0;
    });
}

int32_t perfuse_cuda_configure_kv_cache_dtype(uint64_t handle, uint32_t kv_cache_dtype) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (state->finalized || !state->raw_weights.empty()) {
            throw std::runtime_error("kv_cache_dtype must be configured before loading weights");
        }
        if (kv_cache_dtype == PERFUSE_CUDA_KV_CACHE_FP16) {
            if (state->qwen4) state->qwen4->use_int4_kv = false;
            else state->dense_int4 = false;
            return 0;
        }
        if (kv_cache_dtype != PERFUSE_CUDA_KV_CACHE_INT4) {
            throw std::runtime_error("unsupported kv_cache_dtype: " + std::to_string(kv_cache_dtype));
        }
        if (!state->qwen4) {
            if (state->cfg.head_dim != 128)
                throw std::runtime_error("INT4 KV requires head_dim == 128 for dense models or 256 for Qwen4");
            state->dense_int4 = true;
            return 0;
        }
        if (state->cfg.head_dim != qwen4_kv::HEAD_DIM) {
            throw std::runtime_error("Qwen4 INT4 KV cache requires head_dim == 256 (got " +
                                     std::to_string(state->cfg.head_dim) + ")");
        }
        state->qwen4->use_int4_kv = true;
        return 0;
    });
}

int32_t perfuse_cuda_configure_gpu_kv_blocks(uint64_t handle, uint32_t gpu_kv_blocks) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (state->finalized) {
            throw std::runtime_error("gpu_kv_blocks must be configured before finalize");
        }
        if (gpu_kv_blocks == 0u) {
            state->requested_gpu_kv_blocks = 0u;
            return 0;
        }
        if (!state->int4_kv()) {
            throw std::runtime_error("gpu_kv_blocks requires INT4 KV cache");
        }
        if (gpu_kv_blocks < tiered_cache::MIN_GPU_KV_BLOCKS) {
            throw std::runtime_error("gpu_kv_blocks must be >= " +
                                     std::to_string(tiered_cache::MIN_GPU_KV_BLOCKS) +
                                     " (got " + std::to_string(gpu_kv_blocks) + ")");
        }
        state->requested_gpu_kv_blocks = gpu_kv_blocks;
        return 0;
    });
}

int32_t perfuse_cuda_configure_eos_tokens(uint64_t handle, const uint32_t* eos_ids_ptr, size_t eos_ids_len) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (eos_ids_len > 0 && !eos_ids_ptr) {
            throw std::runtime_error("eos_ids_ptr is null with non-zero length");
        }
        StopTokenSet s{};
        for (size_t i = 0; i < eos_ids_len; ++i) {
            uint32_t tok = eos_ids_ptr[i];
            if (!s.contains(tok)) {
                if (s.count >= StopTokenSet::MAX_EOS) {
                    throw std::runtime_error("too many EOS tokens (max " + std::to_string(StopTokenSet::MAX_EOS) + ")");
                }
                s.ids[s.count++] = tok;
            }
        }
        state->stop_eos = s;
        state->stop_eos_configured = true;
        if (state->qwen4_mtp_rounds) {
            if (state->qwen4_mtp_rounds->pending && state->stream) {
                cudaStreamSynchronize(state->stream);
            }
            state->qwen4_mtp_rounds->invalidate_graphs();
        }
        if (state->qwen4_dflash2_rounds) {
            if (state->qwen4_dflash2_rounds->pending && state->stream) {
                cudaStreamSynchronize(state->stream);
            }
            state->qwen4_dflash2_rounds->invalidate_graphs();
        }
        return 0;
    });
}

int32_t perfuse_cuda_configure_vision(uint64_t handle, const PerfuseCudaVisionConfig* config) {
    if (!handle || !config) { set_error("invalid vision configuration"); return -1; }
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    try {
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (state->finalized || !state->raw_weights.empty()) throw std::runtime_error("vision must be configured before weights");
        if (state->qwen4_offload) throw std::runtime_error("vision must be configured before Qwen4 offload");
        if (state->encoder) throw std::runtime_error("vision is already configured");
        state->encoder = std::make_unique<vision::Encoder>();
        state->encoder->cfg = *config;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
#endif
    return 0;
}

int32_t perfuse_cuda_supports_images(uint64_t handle) {
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    return handle && reinterpret_cast<Qwen3CudaState*>(handle)->encoder;
#else
    return 0;
#endif
}

uint64_t perfuse_cuda_vision_workspace_growth(uint64_t handle, uint32_t tokens) {
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
    if (state && state->finalized && state->encoder && tokens <= 16384) {
        return state->encoder->workspace_growth(static_cast<int>(tokens * 4));
    }
#endif
    return 0;
}

int32_t perfuse_cuda_can_encode_image(uint64_t handle) {
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
    try {
        if (!state || !state->finalized || !state->encoder) throw std::runtime_error("no vision encoder");
        return state->vision_worker->available();
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
#else
    set_error("CUDA backend built without nvJPEG");
    return -1;
#endif
}

int32_t perfuse_cuda_encode_image(uint64_t handle, const uint8_t* data, size_t len,
                                  uint32_t rows, uint32_t cols, uint32_t adapter_id, uint64_t* out_id) {
    clear_error();
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
    try {
        if (!state || !state->finalized || !state->encoder || !out_id) throw std::runtime_error("no vision encoder");
        if (adapter_id > state->adapters.pending.size()) throw std::runtime_error("unknown vision adapter");
        state->vision_worker->submit(state->next_image, data, len, rows, cols, adapter_id);
        *out_id = state->next_image++;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
#else
    set_error("CUDA backend built without nvJPEG");
    return -1;
#endif
}

static int32_t receive_image(uint64_t handle, uint64_t id, bool wait) {
    if (!handle) { set_error("invalid model handle"); return -1; }
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    try {
        return reinterpret_cast<Qwen3CudaState*>(handle)->receive_image(id, wait);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
#else
    set_error("CUDA backend built without nvJPEG");
    return -1;
#endif
}

int32_t perfuse_cuda_image_ready(uint64_t handle, uint64_t id) {
    return receive_image(handle, id, false);
}

int32_t perfuse_cuda_wait_image(uint64_t handle, uint64_t id) {
    return receive_image(handle, id, true) == 1 ? 0 : -1;
}

void perfuse_cuda_release_image(uint64_t handle, uint64_t id) {
    if (!handle) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    if (state->vision_worker) state->vision_worker->release(id);
#endif
    state->images.erase(id);
}

int32_t perfuse_cuda_load_lora(uint64_t handle, uint32_t id, const uint8_t* name, size_t name_len,
                               const uint8_t* data, size_t bytes,
                               uint32_t rows, uint32_t cols, uint32_t dtype, float scale) {
    return ffi_call([&] {
        auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
        if (!state || state->finalized) throw std::runtime_error("invalid LoRA load state");
        if (state->draft && !state->eagle)
            throw std::runtime_error("LoRA is not supported with ngram speculation");
        state->adapters.load(id, std::string(reinterpret_cast<const char*>(name), name_len),
            data, bytes, rows, cols, dtype, scale);
        return 0;
    });
}

int32_t perfuse_cuda_load_weight(
    uint64_t handle,
    const uint8_t* name_ptr, size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr, size_t shape_len,
    const uint8_t* data_ptr, size_t data_len
) {
    return ffi_call([&]() -> int32_t {
        if (handle == 0) { set_error("invalid model handle"); return -1; }
        if (!name_ptr || name_len == 0) { set_error("empty weight name"); return -1; }
        if (shape_len > 0 && !shape_ptr) { set_error("null shape_ptr"); return -1; }
        if (data_len > 0 && !data_ptr) { set_error("null data_ptr"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (state->finalized) {
            throw std::runtime_error("cannot load weights after finalize");
        }
        std::string name(reinterpret_cast<const char*>(name_ptr), name_len);
        const bool visual = name.rfind("model.visual.", 0) == 0;
        const bool fitq_visual_sign = state->use_fitq && name.rfind("VISION.", 0) == 0;
        if ((visual || fitq_visual_sign) && !perfuse_cuda_supports_images(handle)) return 0;
        if (state->qwen4 && !state->qwen4_mtp &&
            (name.rfind("mtp.", 0) == 0 || (state->use_fitq && name.rfind("MTP.", 0) == 0))) {
            return 0;
        }
        const bool exl = state->use_exl3 && !visual;
        const bool text_fp16 = (state->use_exl3 || state->use_fitq) && !visual;

        uint64_t numel = 1;
        std::vector<int64_t> shape(shape_len);
        for (size_t i = 0; i < shape_len; ++i) {
            if (shape_ptr[i] < 0) {
                throw std::runtime_error("negative dimension in weight: " + name);
            }
            shape[i] = shape_ptr[i];
            uint64_t d = static_cast<uint64_t>(shape_ptr[i]);
            if (d != 0 && numel > (UINT64_MAX / d)) {
                throw std::runtime_error("shape overflow in weight: " + name);
            }
            numel *= d;
        }

        if (state->eagle && name == "draft.d2t") {
            if (dtype_code != 11 || shape_len != 1 || shape[0] != state->eagle->vocab ||
                data_len != size_t(state->eagle->vocab)*sizeof(int64_t)) {
                throw std::runtime_error("unexpected EAGLE3 vocabulary map shape or dtype");
            }
            state->eagle->load_mapping(data_ptr, state->cfg.vocab_size);
            return 0;
        }
        size_t elem_bytes = 0;
        const bool raw_fitq = state->use_fitq && fitq_load::classify_raw_part(name, dtype_code, elem_bytes);
        if (!raw_fitq) {
            if (dtype_code == 0 || dtype_code == 1) elem_bytes = 2; // BF16 or F16
            else if (dtype_code == 2) elem_bytes = 4;               // F32
            else if (exl && dtype_code == 6) elem_bytes = 2;        // packed I16
            else if (exl && dtype_code == 8) elem_bytes = 4;        // codebook tag
            else throw std::runtime_error("unsupported weight dtype_code: " + std::to_string(dtype_code));
        }

        if (numel > (UINT64_MAX / elem_bytes)) {
            throw std::runtime_error("byte size overflow in weight: " + name);
        }
        uint64_t expected_bytes = numel * elem_bytes;
        if (expected_bytes != data_len) {
            throw std::runtime_error("weight byte length mismatch for: " + name);
        }
        if (state->raw_weights.count(name)) {
            throw std::runtime_error("duplicate weight: " + name);
        }

        LoadedWeight lw;
        if (state->use_glm5 && dtype_code == 6 && name.find(".mlp.experts.") != std::string::npos) {
            lw.dtype = dtype_code;
            lw.buf = state->glm5_experts.upload(name, data_ptr, data_len);
        } else if (state->glm_rounds && state->glm_rounds->mtp && state->glm_rounds->mtp->fp8 &&
                   dtype_code == 0 && (name.rfind("model.layers.45.mlp.experts.", 0) == 0 ||
                                       name.rfind("model.layers.45.mlp.shared_experts.", 0) == 0)) {
            lw.dtype = dtype_code;
            lw.buf = state->glm_rounds->mtp->upload_fp8(data_ptr, shape, state->stream);
        } else if (state->glm_rounds && state->glm_rounds->mtp && dtype_code == 0 &&
                   name.rfind("model.layers.45.mlp.experts.", 0) == 0) {
            lw.dtype = dtype_code;
            lw.buf = state->glm5_experts.upload(name, data_ptr, data_len, true);
        } else if (raw_fitq || (state->use_glm5 && dtype_code != 8)) {
            lw.dtype = dtype_code;
            if (state->use_glm5 && state->weight_arena.can_alloc(data_len)) {
                lw.buf = state->weight_arena.try_alloc(data_len);
            }
            if (!lw.buf.ptr) lw.buf.ensure(data_len);
            if (data_len > 0) {
                check_cuda(cudaMemcpy(lw.buf.ptr, data_ptr, data_len, cudaMemcpyHostToDevice), "upload raw weight");
            }
        } else if (dtype_code == 8) {
            if (shape_len) throw std::runtime_error("expected scalar codebook marker: " + name);
            lw.dtype = 8;
            std::memcpy(&lw.marker, data_ptr, sizeof(lw.marker));
        } else if (state->qwen4_offload &&
                   state->qwen4_offload->try_load_weight(name, dtype_code, shape, data_ptr, data_len, lw)) {
            // Loaded directly into mapped pinned host memory; no VRAM allocation needed.
        } else {
            size_t bytes = size_t(numel) * 2;
            const bool arena_eligible =
                !state->use_fitq && state->qwen4 != nullptr &&
                !state->qwen4_offload &&
                !(dtype_code == 6 && shape_len != 3) &&
                state->weight_arena.can_alloc(bytes);
            if (arena_eligible) {
                lw.buf = state->weight_arena.try_alloc(bytes);
            }
            if (!lw.buf.ptr && bytes > 0) {
                lw.buf.ensure(bytes);
            }
            const uint32_t native_dtype = text_fp16 ? 1 : 0;
            constexpr uint64_t GPU_CONVERT_MIN_ELEMS = 16384;
            if (dtype_code == 6 || dtype_code == native_dtype) {
                lw.dtype = dtype_code == 6 ? 6 : 0;
                if (bytes > 0) check_cuda(cudaMemcpy(lw.buf.ptr, data_ptr, bytes, cudaMemcpyHostToDevice), "upload weight");
            } else if (dtype_code != 2 && numel >= GPU_CONVERT_MIN_ELEMS) {
                check_cuda(cudaMemcpy(lw.buf.ptr, data_ptr, bytes, cudaMemcpyHostToDevice), "upload weight");
                const int blocks = static_cast<int>(std::min<uint64_t>((numel + 255) / 256, 4096));
                if (text_fp16) {
                    convert_16bit_weight_inplace_kernel<true><<<blocks, 256, 0, 0>>>(
                        lw.buf.as<uint16_t>(), static_cast<size_t>(numel));
                } else {
                    convert_16bit_weight_inplace_kernel<false><<<blocks, 256, 0, 0>>>(
                        lw.buf.as<uint16_t>(), static_cast<size_t>(numel));
                }
                check_cuda(cudaGetLastError(), "convert weight dtype");
                check_cuda(cudaStreamSynchronize(0), "sync converted weight");
            } else {
                auto convert = [&](auto* src, auto dst) {
                    std::vector<decltype(dst)> tmp(numel);
                    for (size_t i = 0; i < numel; ++i) tmp[i] = decltype(dst)(float(src[i]));
                    if (bytes > 0) {
                        check_cuda(cudaMemcpy(lw.buf.ptr, tmp.data(), bytes, cudaMemcpyHostToDevice), "upload converted weight");
                    }
                };
                if (text_fp16) {
                    if (dtype_code == 2) convert(reinterpret_cast<const float*>(data_ptr), __half{});
                    else convert(reinterpret_cast<const __nv_bfloat16*>(data_ptr), __half{});
                } else {
                    if (dtype_code == 2) convert(reinterpret_cast<const float*>(data_ptr), __nv_bfloat16{});
                    else convert(reinterpret_cast<const __half*>(data_ptr), __nv_bfloat16{});
                }
            }
        }
        lw.shape = std::move(shape);
        state->raw_weights.emplace(std::move(name), std::move(lw));
        return 0;
    });
}

int32_t perfuse_cuda_finalize(uint64_t handle, uint32_t num_kv_blocks, uint32_t block_size) {
    return ffi_call([&]() -> int32_t {
        if (handle == 0) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        state->finalize(num_kv_blocks, block_size);
        return 0;
    });
}

int32_t perfuse_cuda_is_healthy(uint64_t handle) {
    if (handle == 0) return 0;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    if (!state->finalized) return 0;
    if (state->glm_rounds && state->glm_rounds->poisoned) return 0;
    if (state->eagle_rounds && state->eagle_rounds->poisoned) return 0;
    if (state->qwen4_mtp && state->qwen4_mtp->poisoned) return 0;
    if (state->qwen4_dflash2_rounds && state->qwen4_dflash2_rounds->poisoned) return 0;
    if (cudaPeekAtLastError() != cudaSuccess) return 0;
    return 1;
}

int32_t perfuse_cuda_memory_info(uint64_t handle, PerfuseCudaMemoryInfo* out) {
    clear_error();
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    if (!state || !out) {
        set_error("memory info requires a valid model handle and an output buffer");
        return -1;
    }
    size_t free_bytes, total_bytes;
    const auto status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess) {
        set_error(cudaGetErrorString(status));
        return -1;
    }
    *out = state->qwen4_offload ? state->qwen4_offload->placement : PerfuseCudaMemoryInfo{};
    if (state->use_glm5) {
        out->expert_bytes = state->glm5_experts.mapped_bytes;
        const size_t target = std::min<size_t>(out->expert_bytes, Glm5ExpertArena::MAPPED_BYTES);
        out->experts = target / Glm5ExpertArena::EXPERT_BYTES +
                       (out->expert_bytes - target) / (3 * Glm5ExpertArena::MTP_MATRIX);
    }
    out->free_bytes = free_bytes;
    out->total_bytes = total_bytes;
    return 0;
}

int32_t perfuse_cuda_working_pool_budget(uint64_t handle, PerfuseCudaWorkingPoolInfo* out) {
    clear_error();
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    if (!state || !state->finalized || !out) {
        if (out) {
            *out = PerfuseCudaWorkingPoolInfo{};
            out->telemetry_state = 2u;
        }
        set_error("working pool info requires a finalized model and an output buffer");
        return -1;
    }
    size_t free_bytes = 0, total_bytes = 0;
    const auto status = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (status != cudaSuccess) {
        *out = PerfuseCudaWorkingPoolInfo{};
        out->telemetry_state = 2u;
        set_error(cudaGetErrorString(status));
        return -1;
    }
    PerfuseCudaWorkingPoolInfo info{};
    info.telemetry_state = 1u;
    info.free_vram_bytes = static_cast<uint64_t>(free_bytes);
    info.total_vram_bytes = static_cast<uint64_t>(total_bytes);
    const size_t penalty_slot = state->penalty_state.slot_bytes();
    if (state->qwen4) {
        const auto& q4 = *state->qwen4;
        const int cur_cap = q4.pool_capacity;
        const auto* mtp = state->qwen4_mtp.get();
        const auto* df = state->qwen4_dflash2.get();
        const auto* rounds = state->qwen4_mtp_rounds.get();
        const size_t mtp_slot = mtp && mtp->initialized
            ? mtp->carry_slot_bytes(static_cast<int>(q4.cfg.hc_count * state->cfg.hidden_size)) : 0;
        const size_t df_slot = df && df->finalized ? df->slot_bytes() : 0;
        const size_t head_slot = rounds && rounds->initialized ? rounds->draft_head.slot_bytes() : 0;
        info.active_slots = static_cast<uint32_t>(q4.seq_map.size());
        info.pool_capacity = static_cast<uint32_t>(cur_cap);
        info.max_graph_batch = static_cast<uint32_t>(qwen4::Engine::MAX_DECODE_GRAPH_BATCH);
        info.slot_bytes = q4.recurrent_slot_bytes() + mtp_slot + df_slot + penalty_slot + head_slot;

        // Growth is sequential. Each replacement temporarily keeps its old buffer,
        // but the scheduler already charges all new slots at their steady size.
        info.grow_overlap_bytes = std::max({q4.grow_transient_bytes(1), mtp_slot, df_slot,
                                           penalty_slot, head_slot});
        // Some companion pools grow lazily after the recurrent pool. Cover any
        // missing slots plus the existing graph/allocator scratch margin.
        auto lag = [cur_cap](int cap) { return static_cast<size_t>(std::max(0, cur_cap - cap)); };
        info.grow_overhead_bytes = (64ULL << 20) + lag(state->penalty_state.capacity) * penalty_slot;
        if (mtp_slot) info.grow_overhead_bytes += lag(mtp->carry_capacity) * mtp_slot;
        if (head_slot) info.grow_overhead_bytes += lag(rounds->draft_head.capacity) * head_slot;
        if (df_slot) info.grow_overhead_bytes += lag(df->pool_capacity) * df_slot;
    } else {
        const int cur_cap = state->penalty_state.capacity;
        info.active_slots = static_cast<uint32_t>(state->penalty_state.standalone_seq_map.size());
        info.pool_capacity = static_cast<uint32_t>(cur_cap);
        info.max_graph_batch = static_cast<uint32_t>(Qwen3CudaState::GRAPH_MAX_BATCH);
        const auto* rounds = state->eagle_rounds.get();
        const size_t tail = rounds ? rounds->slot_bytes() : 0;
        info.slot_bytes = penalty_slot + tail;
        info.grow_overlap_bytes = std::max(penalty_slot, tail);
        if (rounds) info.grow_overhead_bytes = (cur_cap - rounds->progress.size()) * tail;
    }
    *out = info;
    return 0;
}

int32_t perfuse_cuda_trim_working_pool(uint64_t handle, uint32_t keep_slots, uint64_t* out_freed_bytes) {
    return ffi_call([&]() -> int32_t {
        if (out_freed_bytes) *out_freed_bytes = 0;
        if (!handle || !out_freed_bytes) {
            set_error("trim working pool requires a valid model handle and output buffer");
            return -1;
        }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->finalized) {
            set_error("trim working pool requires a finalized model");
            return -1;
        }
        if (state->slots[0].pending || state->slots[1].pending ||
            (state->glm_rounds && state->glm_rounds->pending) ||
            (state->eagle_rounds && state->eagle_rounds->pending) ||
            (state->qwen4_mtp_rounds && state->qwen4_mtp_rounds->pending) ||
            (state->qwen4_dflash2_rounds && state->qwen4_dflash2_rounds->pending) ||
            (state->qwen4 && !state->qwen4->seq_map.empty()) ||
            !state->penalty_state.standalone_seq_map.empty()) {
            return 0;
        }

        check_cuda(cudaStreamSynchronize(state->stream), "sync stream before trim working pool");
        if (state->qwen4 && state->qwen4->ple_stream) {
            check_cuda(cudaStreamSynchronize(state->qwen4->ple_stream), "sync ple stream before trim working pool");
        }
        state->qwen4_grouped_prefill.release_transient_vram();
        const size_t before_bytes = state->working_pool_allocated_bytes();
        const int keep = static_cast<int>(std::min<uint32_t>(keep_slots, static_cast<uint32_t>(INT_MAX)));
        bool trimmed = false;
        const bool dflash2_needs_trim = (state->qwen4_dflash2 && state->qwen4_dflash2->finalized &&
                                         state->qwen4_dflash2->pool_capacity > keep);
        if (state->qwen4 && (state->qwen4->pool_capacity > keep || dflash2_needs_trim)) {
            if (state->qwen4_mtp_rounds) {
                state->qwen4_mtp_rounds->invalidate_graphs();
            }
            if (state->qwen4_dflash2_rounds) {
                state->qwen4_dflash2_rounds->invalidate_graphs();
            }
            if (state->qwen4->pool_capacity > keep) {
                state->qwen4->trim_recurrent_pool_if_idle(keep, state->stream);
                if (state->qwen4_mtp && state->qwen4_mtp->initialized) {
                    const int flat_dim = static_cast<int>(state->qwen4->cfg.hc_count * state->cfg.hidden_size);
                    state->qwen4_mtp->trim_carry_pool_if_idle(keep, flat_dim, state->stream);
                }
                state->penalty_state.trim_pool_if_idle(keep, state->stream);
            }
            if (dflash2_needs_trim) {
                (void)state->qwen4_dflash2->trim_pool_if_idle(keep, state->stream);
            }
            trimmed = true;
        } else if (!state->qwen4 && state->penalty_state.capacity > std::max(4, keep)) {
            state->decode_graphs.clear();
            if (state->eagle_rounds) state->eagle_rounds->trim();
            state->penalty_state.trim_pool_if_idle(keep, state->stream);
            trimmed = true;
        }
        if (trimmed) {
            check_cuda(cudaStreamSynchronize(state->stream), "sync stream after trim working pool");
        }
        const size_t after_bytes = state->working_pool_allocated_bytes();
        *out_freed_bytes = before_bytes > after_bytes ? static_cast<uint64_t>(before_bytes - after_bytes) : 0ULL;
        return 0;
    });
}

int32_t perfuse_cuda_submit_batch(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const uint64_t* seq_ids_ptr, size_t seq_ids_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
    const PerfuseCudaVisionSlice* vision_ptr, size_t vision_len,
    const uint32_t* vocab_masks_ptr, size_t vocab_masks_len,
    uint32_t vocab_mask_words,
    const int32_t* mask_seq_offsets_ptr, size_t mask_seq_offsets_len,
    uint32_t has_prefill, const uint32_t* adapter_ids, size_t adapter_count, uint32_t embedding_dim, uint32_t* out_slot
) {
    clear_error();
    if (handle == 0) { set_error("invalid model handle"); return -1; }
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    try {
        if (!out_slot) throw std::runtime_error("null out_slot");
        *out_slot = state->submit_step(
            token_ids_ptr, token_ids_len,
            prev_sample_slots_ptr, prev_sample_slots_len,
            positions_ptr, positions_len,
            slot_mapping_ptr, slot_mapping_len,
            query_starts_ptr, query_starts_len,
            context_lens_ptr, context_lens_len,
            seq_ids_ptr, seq_ids_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            sample_token_indices_ptr, sample_token_indices_len,
            sample_seq_ids_ptr, sample_seq_ids_len,
            sampling_ptr, sampling_len, vision_ptr, vision_len,
            vocab_masks_ptr, vocab_masks_len, vocab_mask_words,
            mask_seq_offsets_ptr, mask_seq_offsets_len, has_prefill, adapter_ids, adapter_count, embedding_dim
        );
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in submit_step");
        return -1;
    }
}

int32_t perfuse_cuda_submit_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const uint64_t* seq_ids_ptr, size_t seq_ids_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
    const PerfuseCudaVisionSlice* vision_ptr, size_t vision_len,
    uint32_t* out_slot
) {
    return perfuse_cuda_submit_batch(
        handle, token_ids_ptr, token_ids_len,
        prev_sample_slots_ptr, prev_sample_slots_len,
        positions_ptr, positions_len,
        slot_mapping_ptr, slot_mapping_len,
        query_starts_ptr, query_starts_len,
        context_lens_ptr, context_lens_len,
        seq_ids_ptr, seq_ids_len,
        block_tables_ptr, block_tables_len,
        max_blocks_per_seq,
        sample_token_indices_ptr, sample_token_indices_len,
        sample_seq_ids_ptr, sample_seq_ids_len,
        sampling_ptr, sampling_len,
        vision_ptr, vision_len,
        nullptr, 0, 0, nullptr, 0, token_ids_len > context_lens_len, nullptr, 0, 0, out_slot);
}

int32_t perfuse_cuda_collect_embedding(uint64_t handle, uint32_t slot, float* out, size_t count) {
    return ffi_call([&] {
        if (!handle) throw std::runtime_error("invalid model handle");
        reinterpret_cast<Qwen3CudaState*>(handle)->collect_step(slot, out, count, true);
        return 0;
    });
}

int32_t perfuse_cuda_collect_step(uint64_t handle, uint32_t slot, uint32_t* tokens, size_t count) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle))->collect_step(slot, tokens, count);
        return 0;
    });
}

void perfuse_cuda_last_step_drafts(uint64_t handle, PerfuseCudaDraftStats* stats) {
    if (handle && stats)
        *stats = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle))->last_step_drafts;
}

uint64_t perfuse_cuda_last_step_gpu_us(uint64_t handle) {
    if (!handle) return 0;
    return reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle))->last_step_gpu_us;
}

int32_t perfuse_cuda_execute_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const uint64_t* seq_ids_ptr, size_t seq_ids_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
    uint32_t* out_tokens_ptr, size_t out_tokens_len
) {
    uint32_t slot;
    int32_t rc = perfuse_cuda_submit_step(handle, token_ids_ptr, token_ids_len, nullptr, 0,
        positions_ptr, positions_len, slot_mapping_ptr, slot_mapping_len, query_starts_ptr, query_starts_len,
        context_lens_ptr, context_lens_len, seq_ids_ptr, seq_ids_len, block_tables_ptr, block_tables_len, max_blocks_per_seq,
        sample_token_indices_ptr, sample_token_indices_len, sample_seq_ids_ptr, sample_seq_ids_len,
        sampling_ptr, sampling_len, nullptr, 0, &slot);
    return rc ? rc : perfuse_cuda_collect_step(handle, slot, out_tokens_ptr, out_tokens_len);
}

int32_t perfuse_cuda_try_grouped_prefill(
    uint64_t handle,
    uint64_t seq_id,
    uint8_t seq_reset,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    uint32_t start_pos,
    const int32_t* slot_mapping_ptr,
    size_t slot_mapping_len,
    const int32_t* block_table_ptr,
    size_t block_table_len,
    uint32_t chunk_size,
    uint8_t do_sample,
    const PerfuseCudaSamplingParams* sampling_params,
    uint32_t* out_sampled_token
) {
    clear_error();
    if (!handle) { set_error("invalid model handle"); return -1; }
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    try {
        return state->try_grouped_prefill(
            seq_id, seq_reset,
            token_ids_ptr, token_ids_len, start_pos,
            slot_mapping_ptr, slot_mapping_len,
            block_table_ptr, block_table_len,
            chunk_size, do_sample, sampling_params, out_sampled_token);
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in try_grouped_prefill");
        return -1;
    }
}

static void release_seq_impl(uint64_t handle, uint64_t seq_id, bool preserve_rng) {
    if (handle == 0) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    if (state->draft) {
        for (int i = 0; i < state->draft->active; ++i) {
            if (state->draft->owners[i].id == seq_id) state->draft->active = 0;
        }
    }
    if (!preserve_rng) {
        state->sample_steps.erase(seq_id);
    }
    if (state->eagle_rounds) state->eagle_rounds->release(*state, seq_id);
    if (state->use_glm5) {
        auto it = state->penalty_state.standalone_seq_map.find(seq_id);
        if (it != state->penalty_state.standalone_seq_map.end() &&
            !state->glm.release(it->second, state->stream)) state->finalized = false;
        if (it != state->penalty_state.standalone_seq_map.end() && state->glm_rounds && state->glm_rounds->mtp &&
            !state->glm_rounds->mtp->attention.slots[it->second].release(state->stream)) state->finalized = false;
    }
    state->penalty_state.release_seq(seq_id, state->qwen4 != nullptr);
    if (state->qwen4) {
        if (((state->qwen4_mtp_rounds && state->qwen4_mtp_rounds->pending) ||
             (state->qwen4_dflash2_rounds && state->qwen4_dflash2_rounds->pending)) &&
            state->stream) {
            cudaStreamSynchronize(state->stream);
        }
        if (state->qwen4_mtp_rounds) {
            state->qwen4_mtp_rounds->invalidate_seq(state->qwen4->find_seq_slot(seq_id));
            if (!preserve_rng) {
                state->qwen4_mtp_rounds->erase_seq_rng(seq_id);
            }
        }
        if (state->qwen4_mtp) state->qwen4_mtp->invalidate_seq(state->qwen4->find_seq_slot(seq_id));
        if (state->qwen4_dflash2_rounds) {
            state->qwen4_dflash2_rounds->invalidate_seq(state->qwen4->find_seq_slot(seq_id));
            if (!preserve_rng) {
                state->qwen4_dflash2_rounds->erase_seq_rng(seq_id);
            }
        }
        state->qwen4->release_seq(seq_id);
    }
}

void perfuse_cuda_release_seq(uint64_t handle, uint64_t seq_id) {
    release_seq_impl(handle, seq_id, false);
}

void perfuse_cuda_preempt_seq(uint64_t handle, uint64_t seq_id) {
    release_seq_impl(handle, seq_id, true);
}

int32_t perfuse_cuda_seed_penalty_state(
    uint64_t handle,
    uint64_t seq_id,
    const uint32_t* seen_tokens_ptr,
    size_t seen_tokens_len,
    const uint32_t* gen_tokens_ptr,
    size_t gen_tokens_len,
    uint8_t reset_first
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle))->seed_penalty_state(
            seq_id, seen_tokens_ptr, seen_tokens_len, gen_tokens_ptr, gen_tokens_len, reset_first);
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_mtp_sync(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const int32_t* hidden_indices_ptr, size_t hidden_indices_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const uint64_t* seq_ids_ptr, size_t seq_ids_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const int32_t* next_carry_indices_ptr, size_t next_carry_indices_len
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->finalized || !state->qwen4 || !state->qwen4_mtp) {
            throw std::runtime_error("Qwen4 MTP is not enabled and finalized");
        }
        if (state->qwen4_mtp_rounds && state->qwen4_mtp_rounds->pending) {
            throw std::runtime_error("cannot call mtp_sync while an MTP round is pending");
        }
        state->qwen4_mtp->sync_from_target(
            *state, *state->qwen4,
            token_ids_ptr, token_ids_len,
            hidden_indices_ptr, hidden_indices_len,
            positions_ptr, positions_len,
            slot_mapping_ptr, slot_mapping_len,
            query_starts_ptr, query_starts_len,
            context_lens_ptr, context_lens_len,
            seq_ids_ptr, seq_ids_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            next_carry_indices_ptr, next_carry_indices_len);
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_mtp_draft(
    uint64_t handle,
    uint32_t num_steps,
    const uint32_t* initial_tokens_ptr, size_t initial_tokens_len,
    const int32_t* initial_prev_slots_ptr, size_t initial_prev_slots_len,
    const uint32_t* initial_positions_ptr, size_t initial_positions_len,
    const uint32_t* initial_context_lens_ptr, size_t initial_context_lens_len,
    const uint64_t* seq_ids_ptr, size_t seq_ids_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const int32_t* draft_slot_mapping_ptr, size_t draft_slot_mapping_len,
    uint32_t* out_draft_tokens_ptr, size_t out_draft_tokens_len
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->finalized || !state->qwen4 || !state->qwen4_mtp) {
            throw std::runtime_error("Qwen4 MTP is not enabled and finalized");
        }
        if (state->qwen4_mtp_rounds && state->qwen4_mtp_rounds->pending) {
            throw std::runtime_error("cannot call mtp_draft while an MTP round is pending");
        }
        state->qwen4_mtp->draft_steps(
            *state, *state->qwen4, num_steps,
            initial_tokens_ptr, initial_tokens_len,
            initial_prev_slots_ptr, initial_prev_slots_len,
            initial_positions_ptr, initial_positions_len,
            initial_context_lens_ptr, initial_context_lens_len,
            seq_ids_ptr, seq_ids_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            draft_slot_mapping_ptr, draft_slot_mapping_len,
            out_draft_tokens_ptr, out_draft_tokens_len);
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_test_configure_hidden_export(uint64_t handle, uint64_t layer_mask) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) {
            throw std::runtime_error("hidden export requires a Qwen4 model");
        }
        if (state->slots[0].pending || state->slots[1].pending ||
            (state->qwen4_mtp_rounds && state->qwen4_mtp_rounds->pending) ||
            (state->qwen4_dflash2_rounds && state->qwen4_dflash2_rounds->pending)) {
            throw std::runtime_error("cannot reconfigure hidden export while a step or round is pending");
        }
        state->qwen4->configure_layer_hidden_export(layer_mask);
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_test_copy_exported_hidden(
    uint64_t handle,
    uint32_t layer_idx,
    uint16_t* dst,
    size_t dst_elems,
    uint32_t* out_rows
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->finalized || !state->qwen4) {
            throw std::runtime_error("Qwen4 model is not finalized");
        }
        auto& q4 = *state->qwen4;
        auto it = std::find(q4.export_layers.begin(), q4.export_layers.end(), layer_idx);
        if (it == q4.export_layers.end()) {
            throw std::runtime_error("requested layer_idx is not enabled in export_layer_mask");
        }
        const size_t slot = static_cast<size_t>(it - q4.export_layers.begin());
        const size_t rows = static_cast<size_t>(q4.exported_layer_hidden_rows);
        const size_t row_elems = static_cast<size_t>(q4.cfg.hc_count) * q4.model_cfg.hidden_size;
        const size_t need = rows * row_elems;
        if (out_rows) *out_rows = static_cast<uint32_t>(rows);
        if (need == 0) return 0;
        if (!dst || dst_elems < need) {
            throw std::runtime_error("copy_exported_hidden dst buffer null or too small");
        }
        check_cuda(cudaStreamSynchronize(state->stream), "sync stream before copy exported hidden");
        const __half* src = q4.exported_layer_hidden.as<__half>() + slot * need;
        check_cuda(cudaMemcpy(dst, src, need * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                   "copy exported hidden D2H");
        return 0;
    });
}

int32_t perfuse_cuda_submit_speculative_round(
    uint64_t handle,
    const PerfuseCudaSpecSeq* seqs,
    size_t num_seqs,
    const int32_t* block_tables,
    size_t block_tables_len,
    const uint32_t* external_draft_tokens,
    size_t external_draft_tokens_len,
    uint32_t* out_slot
) {
    return perfuse_cuda_submit_speculative_round_masked(
        handle, seqs, num_seqs, block_tables, block_tables_len,
        external_draft_tokens, external_draft_tokens_len, nullptr, 0, out_slot);
}

int32_t perfuse_cuda_submit_speculative_round_masked(
    uint64_t handle,
    const PerfuseCudaSpecSeq* seqs,
    size_t num_seqs,
    const int32_t* block_tables,
    size_t block_tables_len,
    const uint32_t* external_draft_tokens,
    size_t external_draft_tokens_len,
    uint32_t* out_drafts, size_t out_drafts_len,
    uint32_t* out_slot
) {
    static_assert(sizeof(PerfuseCudaSamplingParams) == 28, "PerfuseCudaSamplingParams ABI layout must be 28 bytes");
    static_assert(sizeof(PerfuseCudaSpecSeq) == 72, "PerfuseCudaSpecSeq ABI layout must be 72 bytes");
    static_assert(offsetof(PerfuseCudaSpecSeq, adapter_id) == 68, "PerfuseCudaSpecSeq.adapter_id offset mismatch");
    clear_error();
    if (!handle) { set_error("invalid model handle"); return -1; }
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    bool mutated_gpu = false;
    auto& mutated_seq_slots = state->spec_mutated_seq_slots;
    mutated_seq_slots.clear();
    auto recover = [&]() noexcept {
        if (mutated_gpu) {
            state->recover_after_submit_failure();
            state->last_count = 0;
            if (state->eagle_rounds) state->eagle_rounds->primed = 0;
            if (state->qwen4 && !mutated_seq_slots.empty()) {
                for (size_t i = 0; i < num_seqs; ++i) {
                    state->qwen4->set_committed_len(seqs[i].seq_id, 0u);
                }
            }
            if (state->qwen4_mtp) {
                for (int sl : mutated_seq_slots) state->qwen4_mtp->invalidate_seq(sl);
            }
            if (state->qwen4_mtp_rounds) {
                for (int sl : mutated_seq_slots) state->qwen4_mtp_rounds->invalidate_seq(sl);
                state->qwen4_mtp_rounds->invalidate_graphs();
            }
            if (state->qwen4_dflash2_rounds) {
                for (int sl : mutated_seq_slots) state->qwen4_dflash2_rounds->invalidate_seq(sl);
                state->qwen4_dflash2_rounds->invalidate_graphs();
            }
        }
    };
    try {
        if (!out_slot) throw std::runtime_error("null out_slot");
        if (!state->finalized || (!state->qwen4 && !state->eagle_rounds && !state->glm_rounds)) {
            throw std::runtime_error("speculative rounds mode is not enabled and finalized");
        }
        if (!seqs || num_seqs == 0) {
            throw std::runtime_error("submit_speculative_round requires non-empty seqs");
        }
        const bool any_step_pending = state->slots[0].pending || state->slots[1].pending;
        if (state->glm_rounds) {
            *out_slot = state->glm_rounds->submit(
                *state, any_step_pending, seqs, num_seqs, block_tables, block_tables_len,
                external_draft_tokens, external_draft_tokens_len, out_drafts, out_drafts_len, mutated_gpu);
        } else if (state->eagle_rounds) {
            *out_slot = state->eagle_rounds->submit(
                *state, any_step_pending, seqs, num_seqs, block_tables, block_tables_len,
                external_draft_tokens, external_draft_tokens_len, out_drafts, out_drafts_len, mutated_gpu);
        } else if (state->qwen4_dflash2 && state->qwen4_dflash2_rounds) {
            *out_slot = state->qwen4_dflash2_rounds->submit_speculative_round(
                *state, *state->qwen4, *state->qwen4_dflash2,
                any_step_pending,
                seqs, num_seqs, block_tables, block_tables_len,
                external_draft_tokens, external_draft_tokens_len, out_drafts, out_drafts_len,
                mutated_gpu, mutated_seq_slots);
        } else if (state->qwen4_mtp && state->qwen4_mtp_rounds) {
            *out_slot = state->qwen4_mtp_rounds->submit_speculative_round(
                *state, *state->qwen4, *state->qwen4_mtp,
                any_step_pending,
                seqs, num_seqs, block_tables, block_tables_len,
                external_draft_tokens, external_draft_tokens_len, out_drafts, out_drafts_len,
                mutated_gpu, mutated_seq_slots);
        } else {
            throw std::runtime_error("Qwen4 speculative rounds mode is not enabled and finalized");
        }
        return 0;
    } catch (const std::exception& e) {
        recover();
        set_error(e.what());
        return -1;
    } catch (...) {
        recover();
        set_error("unknown exception in submit_speculative_round");
        return -1;
    }
}

int32_t perfuse_cuda_collect_speculative_round(
    uint64_t handle,
    uint32_t slot,
    uint32_t* out_tokens,
    size_t out_tokens_len,
    uint32_t* out_counts,
    size_t out_counts_len,
    uint32_t* out_suffix_ready,
    size_t out_suffix_ready_len
) {
    return perfuse_cuda_collect_speculative_round_masked(
        handle, slot, nullptr, 0, out_tokens, out_tokens_len,
        out_counts, out_counts_len, out_suffix_ready, out_suffix_ready_len);
}

int32_t perfuse_cuda_collect_speculative_round_masked(
    uint64_t handle,
    uint32_t slot,
    const uint32_t* masks, size_t masks_len,
    uint32_t* out_tokens,
    size_t out_tokens_len,
    uint32_t* out_counts,
    size_t out_counts_len,
    uint32_t* out_suffix_ready,
    size_t out_suffix_ready_len
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->finalized || (!state->qwen4 && !state->eagle_rounds && !state->glm_rounds)) {
            throw std::runtime_error("speculative rounds mode is not enabled and finalized");
        }
        if (state->glm_rounds) {
            state->glm_rounds->collect(
                *state, slot, masks, masks_len, out_tokens, out_tokens_len, out_counts, out_counts_len,
                out_suffix_ready, out_suffix_ready_len);
        } else if (state->eagle_rounds) {
            state->eagle_rounds->collect(
                *state, slot, masks, masks_len, out_tokens, out_tokens_len, out_counts, out_counts_len,
                out_suffix_ready, out_suffix_ready_len);
        } else if (state->qwen4_dflash2 && state->qwen4_dflash2_rounds) {
            state->qwen4_dflash2_rounds->collect_speculative_round(
                *state, *state->qwen4, slot,
                masks, masks_len, out_tokens, out_tokens_len, out_counts, out_counts_len,
                out_suffix_ready, out_suffix_ready_len);
        } else if (state->qwen4_mtp && state->qwen4_mtp_rounds) {
            state->qwen4_mtp_rounds->collect_speculative_round(
                *state, *state->qwen4, *state->qwen4_mtp, slot,
                masks, masks_len, out_tokens, out_tokens_len, out_counts, out_counts_len,
                out_suffix_ready, out_suffix_ready_len);
        } else {
            throw std::runtime_error("Qwen4 speculative rounds mode is not enabled and finalized");
        }
        return 0;
    });
}

int32_t perfuse_cuda_state_pool_configure(
    uint64_t handle,
    uint64_t host_kv_tokens,
    uint32_t max_gpu_checkpoints,
    uint32_t max_host_checkpoints
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        state->state_pool_configure(host_kv_tokens, max_gpu_checkpoints, max_host_checkpoints);
        return 0;
    });
}

int32_t perfuse_cuda_state_pool_info(
    uint64_t handle,
    PerfuseCudaStatePoolInfo* out_info
) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !out_info) { set_error("invalid model handle or out_info"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        *out_info = state->state_pool_info();
        return 0;
    });
}

int32_t perfuse_cuda_checkpoint_save(
    uint64_t handle,
    uint64_t seq_id,
    uint32_t prefix_len,
    const uint32_t* tail_tokens_ptr,
    size_t tail_tokens_len,
    uint64_t* out_ckpt_id
) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !out_ckpt_id) { set_error("invalid model handle or out_ckpt_id"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        *out_ckpt_id = state->checkpoint_save(seq_id, prefix_len, tail_tokens_ptr, tail_tokens_len);
        return 0;
    });
}

int32_t perfuse_cuda_checkpoint_restore(
    uint64_t handle,
    uint64_t ckpt_id,
    uint64_t seq_id,
    uint32_t prefix_len,
    const uint32_t* tail_tokens_ptr,
    size_t tail_tokens_len
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        state->checkpoint_restore(ckpt_id, seq_id, prefix_len, tail_tokens_ptr, tail_tokens_len);
        return 0;
    });
}

int32_t perfuse_cuda_checkpoint_offload_async(uint64_t handle, uint64_t ckpt_id) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        return state->ckpt_pool.offload_async(ckpt_id) ? 1 : 0;
    });
}

int32_t perfuse_cuda_checkpoint_load_async(uint64_t handle, uint64_t ckpt_id) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        state->ckpt_pool.load_async(ckpt_id);
        return 0;
    });
}

int32_t perfuse_cuda_checkpoint_poll(uint64_t handle, uint64_t ckpt_id) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        return state->ckpt_pool.poll_checkpoint(ckpt_id);
    });
}

int32_t perfuse_cuda_checkpoint_sync(uint64_t handle, uint64_t ckpt_id) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        return state->ckpt_pool.sync_checkpoint(ckpt_id);
    });
}

void perfuse_cuda_checkpoint_free(uint64_t handle, uint64_t ckpt_id) {
    if (!handle) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    state->ckpt_pool.free_checkpoint(ckpt_id);
}

uint64_t perfuse_cuda_checkpoint_trim_gpu_pool(uint64_t handle, uint32_t keep_free) {
    if (!handle) return 0;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    return static_cast<uint64_t>(state->ckpt_pool.trim_gpu_pool(keep_free));
}

int32_t perfuse_cuda_kv_copy_blocks(
    uint64_t handle,
    const uint32_t* src_blocks_ptr,
    size_t src_blocks_len,
    const uint32_t* dst_blocks_ptr,
    size_t dst_blocks_len
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        if (src_blocks_len != dst_blocks_len) {
            set_error("kv_copy_blocks src_blocks/dst_blocks length mismatch");
            return -1;
        }
        if (src_blocks_len == 0) return 0;
        if (!src_blocks_ptr || !dst_blocks_ptr) {
            set_error("kv_copy_blocks null block pointer");
            return -1;
        }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        tiered_cache::tiered_cow_copy_blocks(
            state->stream, state->kv_pool, state->tiered_invalidator,
            state->num_kv_blocks, src_blocks_ptr, dst_blocks_ptr, src_blocks_len);
        return 0;
    });
}

int32_t perfuse_cuda_kv_offload_async(
    uint64_t handle,
    const uint32_t* gpu_blocks_ptr,
    size_t gpu_blocks_len,
    const uint32_t* host_slots_ptr,
    size_t host_slots_len,
    uint64_t* out_gens_ptr,
    size_t out_gens_len,
    uint64_t* out_op_id
) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !out_op_id) { set_error("invalid model handle or out_op_id"); return -1; }
        if (!gpu_blocks_ptr || !host_slots_ptr || gpu_blocks_len != host_slots_len) {
            set_error("kv_offload_async gpu_blocks/host_slots length mismatch");
            return -1;
        }
        if (out_gens_len != 0 && (!out_gens_ptr || out_gens_len != host_slots_len)) {
            set_error("kv_offload_async out_gens length mismatch");
            return -1;
        }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        *out_op_id = state->kv_pool.offload_async(
            state->stream, gpu_blocks_ptr, host_slots_ptr, gpu_blocks_len,
            out_gens_len ? out_gens_ptr : nullptr);
        return 0;
    });
}

int32_t perfuse_cuda_kv_load_async(
    uint64_t handle,
    const uint32_t* host_slots_ptr,
    size_t host_slots_len,
    const uint64_t* expected_gens_ptr,
    size_t expected_gens_len,
    const uint32_t* gpu_blocks_ptr,
    size_t gpu_blocks_len,
    uint64_t* out_op_id
) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !out_op_id) { set_error("invalid model handle or out_op_id"); return -1; }
        if (!gpu_blocks_ptr || !host_slots_ptr || !expected_gens_ptr ||
            gpu_blocks_len != host_slots_len || expected_gens_len != host_slots_len) {
            set_error("kv_load_async host_slots/expected_gens/gpu_blocks length mismatch");
            return -1;
        }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        *out_op_id = tiered_cache::tiered_strata_load_async(
            state->stream, state->kv_pool, state->tiered_invalidator,
            state->num_kv_blocks, host_slots_ptr, expected_gens_ptr, gpu_blocks_ptr, host_slots_len);
        return 0;
    });
}

int32_t perfuse_cuda_kv_transfer_poll(uint64_t handle, uint64_t op_id) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        return state->kv_pool.poll_transfer(op_id);
    });
}

int32_t perfuse_cuda_kv_transfer_sync(uint64_t handle, uint64_t op_id) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        return state->kv_pool.sync_transfer(op_id) ? 1 : 0;
    });
}

void perfuse_cuda_kv_host_free(
    uint64_t handle,
    const uint32_t* host_slots_ptr,
    size_t host_slots_len,
    const uint64_t* expected_gens_ptr,
    size_t expected_gens_len
) {
    if (!handle || !host_slots_ptr || host_slots_len == 0) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    if (expected_gens_ptr ? expected_gens_len != host_slots_len : expected_gens_len != 0) return;
    state->kv_pool.free_host_slots(host_slots_ptr, expected_gens_ptr, host_slots_len);
}

void perfuse_cuda_destroy(uint64_t handle) {
    if (handle == 0) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    delete state;
}

int32_t perfuse_cuda_qwen4_test_configure_dflash_taps(
    uint64_t handle, const uint32_t* layer_ids, int count
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) {
            throw std::runtime_error("dflash taps require a Qwen4 model");
        }
        if (state->qwen4_dflash2) {
            throw std::runtime_error("cannot override dflash taps while DFlash2 is configured");
        }
        state->qwen4->configure_dflash_taps(layer_ids, count);
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(
    uint64_t handle, uint16_t* dst, size_t dst_elems, uint32_t* out_rows, uint64_t* out_bytes
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) {
            throw std::runtime_error("dflash aux hidden requires a Qwen4 model");
        }
        auto& q4 = *state->qwen4;
        if (out_rows) *out_rows = static_cast<uint32_t>(q4.dflash_aux_hidden_rows);
        if (out_bytes) *out_bytes = static_cast<uint64_t>(q4.dflash_aux_hidden.bytes);
        const size_t rows = static_cast<size_t>(q4.dflash_aux_hidden_rows);
        const size_t need = rows * static_cast<size_t>(q4.dflash_num_taps) *
            static_cast<size_t>(q4.model_cfg.hidden_size);
        if (need == 0) return 0;
        if (!dst || dst_elems < need) {
            throw std::runtime_error("copy_dflash_aux_hidden dst buffer null or too small");
        }
        check_cuda(cudaStreamSynchronize(state->stream), "sync stream before copy dflash aux hidden");
        check_cuda(cudaMemcpy(dst, q4.dflash_aux_hidden.ptr, need * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost), "copy dflash aux hidden D2H");
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_test_configure_grouped_prefill(
    uint64_t handle,
    uint32_t micro_chunk_override,
    uint32_t macro_chunk_override,
    uint64_t staging_budget_override,
    int32_t force_mode
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) throw std::runtime_error("grouped prefill config requires Qwen4");
        auto& cfg = state->qwen4_grouped_prefill.config;
        cfg.micro_chunk_override = micro_chunk_override;
        cfg.macro_chunk_override = macro_chunk_override;
        cfg.staging_budget_override = staging_budget_override;
        cfg.force_mode = force_mode;
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_test_grouped_prefill_stats(
    uint64_t handle,
    uint64_t* out_grouped_calls,
    uint64_t* out_grouped_expert_h2d_bytes,
    uint64_t* out_standard_expert_h2d_bytes,
    uint32_t* out_last_group_count,
    uint32_t* out_last_micro_chunks
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid model handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) throw std::runtime_error("grouped prefill stats require Qwen4");
        const auto& st_gp = state->qwen4_grouped_prefill.stats;
        if (out_grouped_calls) *out_grouped_calls = st_gp.grouped_calls;
        if (out_grouped_expert_h2d_bytes) *out_grouped_expert_h2d_bytes = st_gp.grouped_expert_h2d_bytes;
        if (out_standard_expert_h2d_bytes) {
            *out_standard_expert_h2d_bytes = state->qwen4_offload
                ? state->qwen4_offload->standard_prefetch_h2d_bytes : 0ULL;
        }
        if (out_last_group_count) *out_last_group_count = st_gp.last_group_count;
        if (out_last_micro_chunks) *out_last_micro_chunks = st_gp.last_micro_chunks;
        return 0;
    });
}

int32_t perfuse_cuda_test_copy_token_page(uint64_t handle, uint32_t block, uint32_t* dst, size_t count) {
    auto* state = reinterpret_cast<Qwen3CudaState*>(handle);
    if (!state || !state->token_history.ptr || block >= state->num_kv_blocks || count != state->block_size) return -1;
    auto* page = state->token_history.as<uint32_t>() + block * count;
    if (cudaMemcpyAsync(dst, page, count * sizeof(uint32_t), cudaMemcpyDeviceToHost, state->stream) != cudaSuccess) return -1;
    return cudaStreamSynchronize(state->stream) == cudaSuccess ? 0 : -1;
}

int32_t perfuse_cuda_qwen4_test_copy_logits(
    uint64_t handle, uint16_t* dst, size_t dst_elems
) {
    return ffi_call([&]() -> int32_t {
        if (!handle || !dst) { set_error("invalid handle or dst"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        check_cuda(cudaStreamSynchronize(state->stream), "sync before copy logits");
        if (dst_elems * sizeof(uint16_t) > state->logits_buf.bytes) {
            throw std::runtime_error("copy_logits request exceeds logits_buf");
        }
        check_cuda(cudaMemcpy(dst, state->logits_buf.ptr, dst_elems * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost), "copy logits D2H");
        return 0;
    });
}

int32_t perfuse_cuda_qwen4_test_copy_seq_state(
    uint64_t handle,
    uint64_t seq_id,
    uint16_t* out_gdn_conv, size_t gdn_conv_elems,
    float* out_gdn_rec, size_t gdn_rec_elems,
    uint16_t* out_qsa_pooled_k, size_t qsa_pooled_elems,
    uint8_t* out_kv_k, size_t kv_k_bytes,
    uint8_t* out_kv_v, size_t kv_v_bytes
) {
    return ffi_call([&]() -> int32_t {
        if (!handle) { set_error("invalid handle"); return -1; }
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        if (!state->qwen4) throw std::runtime_error("copy_seq_state requires Qwen4");
        auto& q4 = *state->qwen4;
        const int slot = q4.find_seq_slot(seq_id);
        if (slot < 0) throw std::runtime_error("seq_id not found");
        check_cuda(cudaStreamSynchronize(state->stream), "sync before copy_seq_state");
        if (out_gdn_conv && gdn_conv_elems > 0 && q4.num_gdn_layers > 0) {
            const size_t slot_elems = q4.gdn_conv_slot_bytes() / sizeof(uint16_t);
            if (gdn_conv_elems < static_cast<size_t>(q4.num_gdn_layers) * slot_elems) {
                throw std::runtime_error("gdn_conv buffer too small");
            }
            for (int g = 0; g < q4.num_gdn_layers; ++g) {
                check_cuda(cudaMemcpy(
                    out_gdn_conv + static_cast<size_t>(g) * slot_elems,
                    q4.gdn_conv_states[g].as<uint16_t>() + static_cast<size_t>(slot) * slot_elems,
                    slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "copy gdn conv");
            }
        }
        if (out_gdn_rec && gdn_rec_elems > 0 && q4.num_gdn_layers > 0) {
            const size_t slot_elems = q4.gdn_rec_slot_bytes() / sizeof(float);
            if (gdn_rec_elems < static_cast<size_t>(q4.num_gdn_layers) * slot_elems) {
                throw std::runtime_error("gdn_rec buffer too small");
            }
            for (int g = 0; g < q4.num_gdn_layers; ++g) {
                check_cuda(cudaMemcpy(
                    out_gdn_rec + static_cast<size_t>(g) * slot_elems,
                    q4.gdn_rec_states[g].as<float>() + static_cast<size_t>(slot) * slot_elems,
                    slot_elems * sizeof(float), cudaMemcpyDeviceToHost), "copy gdn rec");
            }
        }
        if (out_qsa_pooled_k && qsa_pooled_elems > 0 && q4.qsa_active && q4.num_full_layers > 0) {
            const size_t num_pools = q4.qsa_pooled_k[0].num_pools;
            const size_t head_dim = static_cast<size_t>(q4.qsa_pooled_k[0].dk);
            const size_t layer_elems = num_pools * head_dim;
            if (qsa_pooled_elems < static_cast<size_t>(q4.num_full_layers) * layer_elems) {
                throw std::runtime_error("qsa_pooled_k buffer too small");
            }
            std::vector<uint8_t> h_data(layer_elems);
            std::vector<uint16_t> h_scales(num_pools);
            for (int f = 0; f < q4.num_full_layers; ++f) {
                check_cuda(cudaMemcpy(
                    h_data.data(), q4.qsa_pooled_k[f].data,
                    layer_elems * sizeof(uint8_t), cudaMemcpyDeviceToHost), "copy qsa pooled k data");
                check_cuda(cudaMemcpy(
                    h_scales.data(), q4.qsa_pooled_k[f].scales,
                    num_pools * sizeof(uint16_t), cudaMemcpyDeviceToHost), "copy qsa pooled k scales");
                uint16_t* dst = out_qsa_pooled_k + static_cast<size_t>(f) * layer_elems;
                for (size_t p = 0; p < num_pools; ++p) {
                    __half_raw sr;
                    sr.x = h_scales[p];
                    const float sc = __half2float(__half(sr));
                    const size_t base = p * head_dim;
                    for (size_t d = 0; d < head_dim; ++d) {
                        const float v = __half2float(__half(__nv_cvt_fp8_to_halfraw(h_data[base + d], __NV_E4M3))) * sc;
                        dst[base + d] = __half_as_ushort(__float2half(v));
                    }
                }
            }
        }
        if (out_kv_k && kv_k_bytes > 0 && !state->k_cache.empty()) {
            const size_t layer_b = state->k_cache[0].bytes;
            if (kv_k_bytes < static_cast<size_t>(q4.num_full_layers) * layer_b) {
                throw std::runtime_error("kv_k buffer too small");
            }
            for (int f = 0; f < q4.num_full_layers; ++f) {
                check_cuda(cudaMemcpy(out_kv_k + static_cast<size_t>(f) * layer_b,
                                      state->k_cache[f].ptr, layer_b, cudaMemcpyDeviceToHost), "copy kv_k");
            }
        }
        if (out_kv_v && kv_v_bytes > 0 && !state->v_cache.empty()) {
            const size_t layer_b = state->v_cache[0].bytes;
            if (kv_v_bytes < static_cast<size_t>(q4.num_full_layers) * layer_b) {
                throw std::runtime_error("kv_v buffer too small");
            }
            for (int f = 0; f < q4.num_full_layers; ++f) {
                check_cuda(cudaMemcpy(out_kv_v + static_cast<size_t>(f) * layer_b,
                                      state->v_cache[f].ptr, layer_b, cudaMemcpyDeviceToHost), "copy kv_v");
            }
        }
        return 0;
    });
}

} // extern "C"
