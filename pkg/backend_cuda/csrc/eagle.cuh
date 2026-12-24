#pragma once

#include "draft_linear.cuh"

namespace eagle {
using speculative::Tree;

// Expand one warp of candidates. Only the best paths go to the target.
constexpr int beam = 8, depth = 4;
constexpr int candidates = beam*depth;
static_assert(candidates == 32 && beam <= 8 && depth+1 <= beam);

struct Candidate {
    float score;
    int id;
};

struct State {
    uint32_t prefix_start, length;
    uint32_t positions[beam], inputs[beam];
    int slots[beam];
    int parents[candidates+1];
    uint32_t tokens[candidates+1];
    attention::TreePath paths[beam];
    float scores[candidates+1];
    Candidate best[beam][beam];
};

template<class T, class R>
__global__ void save_hidden(const R* hidden, T* features, int width, int part) {
    int row = blockIdx.x;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        features[(size_t(row)*3+part)*width+i] = T(hidden[size_t(row)*width+i]);
    }
}

// Two independent RMSNorms feed the concatenated [embedding, hidden] input.
// The same kernel also handles ordinary post-attention and output norms.
template<class T>
__global__ void norm(const T* hidden, const T* weight, T* output, int width, float eps,
                     const T* embedding = nullptr, const uint32_t* ids = nullptr, const T* input_weight = nullptr) {
    int i = threadIdx.x;
    bool token = gridDim.y == 2 && blockIdx.y == 0;
    auto* src = token ? embedding + size_t(ids[blockIdx.x])*width : hidden + size_t(blockIdx.x)*width;
    auto x = reinterpret_cast<const Pack8<T>*>(src)[i];
    auto w = reinterpret_cast<const Pack8<T>*>(token ? input_weight : weight)[i];
    float squares = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto a = unpack2(x.v[j]);
        squares += a.x*a.x + a.y*a.y;
    }
    squares = warp_reduce_sum(squares);
    __shared__ float sums[32];
    if (!(i&31)) sums[i/32] = squares;
    __syncthreads();
    float total = warp_reduce_sum((i&31) < blockDim.x/32 ? sums[i&31] : 0.f);
    float inv = rsqrtf(total / width + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto a = unpack2(x.v[j]);
        x.v[j] = __hmul2(pack2<T>(a.x*inv, a.y*inv), w.v[j]);
    }
    reinterpret_cast<Pack8<T>*>(output)[(size_t(blockIdx.x)*gridDim.y+blockIdx.y)*blockDim.x+i] = x;
}

// A prompt may start at a shared page or be the last chunk of a longer
// prompt. Only use the suffix with available features in the draft cache.
__global__ void prime(State* state, Tree* tree, const uint32_t* last, const uint32_t* context, int rows) {
    state->prefix_start = context[0]-rows;
    tree->count = tree->cursor = 1;
    tree->selected[0] = rows-1;
    tree->result[0] = last[0];
}

#if CUDART_VERSION >= 12080
__global__ void route(cudaGraphConditionalHandle handle, const Tree* tree) {
    cudaGraphSetConditional(handle, tree->cursor == tree->count);
}
#endif

// Feed the accepted path back in a single pass. Its last row proposes
// children. Earlier rows only populate K/V. Padding uses private slots.
__global__ void accepted(State* state, Tree* tree, StepMetadata real, StepMetadata check,
                         const uint4* features, uint4* packed, int width, int scratch) {
    int row = blockIdx.x;
    int i = row + tree->count - (depth+1);
    int src = tree->selected[max(0, i)];
    int n = 3*width/8;
    for (int j = threadIdx.x; j < n; j += blockDim.x) packed[row*n+j] = features[size_t(src)*n+j];
    if (threadIdx.x) return;
    int length = int(real.contexts[0]-1-state->prefix_start);
    state->inputs[row] = tree->result[max(0, i)];
    state->positions[row] = max(0, int(real.positions[0]) + row - depth - 1);
    state->slots[row] = i < 0 ? scratch+row : length+row-depth-1;
    if (row == depth) {
        state->length = length+1;
        state->paths[0].length = 0;
        state->scores[0] = 0;
        check.tokens[0] = tree->result[tree->count-1];
        tree->parent[0] = -1;
    }
}

// Each branch sees the whole accepted prefix and just its own draft path.
__global__ void children(State* state, StepMetadata real,
                         const uint4* hidden, uint4* residual, int width, int level, int scratch, int max_pos) {
    int i = blockIdx.x;
    int node = 1+(level-1)*beam+i;
    int source = level == 1 ? 0 : state->parents[node] - (1+(level-2)*beam);
    for (int j = threadIdx.x; j < width/8; j += blockDim.x) {
        residual[i*(width/8)+j] = hidden[source*(width/8)+j];
    }
    if (threadIdx.x) return;
    state->inputs[i] = state->tokens[node];
    state->positions[i] = min(int(real.positions[0])+level-1, max_pos-1);
    state->slots[i] = scratch+node;
    auto& path = state->paths[i];
    path.length = level;
    for (int j = level-1; j >= 0; --j) {
        path.slots[j] = scratch+node;
        node = state->parents[node];
    }
}

// Keep a small exact top-k for each parent and normalize its scores before
// comparing children of different parents. Smaller IDs win ties.
template<class T>
__global__ void rank(State* state, const T* logits, int vocab, int first) {
    int tid = threadIdx.x;
    logits += size_t(blockIdx.x)*vocab;
    uint32_t top[beam] = {};
    for (int i = tid; i < vocab; i += blockDim.x) {
        uint32_t key = (uint32_t(to_ordered(logits[i])) << 16) | (0xffffu-i);
        #pragma unroll
        for (int k = 0; k < beam; ++k) {
            uint32_t lo = min(key, top[k]);
            top[k] = max(key, top[k]);
            key = lo;
        }
    }
    __shared__ uint32_t winners[beam], local[32];
    __shared__ float sums[32];
    #pragma unroll
    for (int k = 0; k < beam; ++k) {
        uint32_t key = top[0];
        #pragma unroll
        for (int d = 16; d; d >>= 1) key = max(key, __shfl_xor_sync(0xffffffff, key, d));
        if (!(tid&31)) local[tid/32] = key;
        __syncthreads();
        if (tid < 32) {
            key = local[tid];
            #pragma unroll
            for (int d = 16; d; d >>= 1) key = max(key, __shfl_xor_sync(0xffffffff, key, d));
            if (!tid) winners[k] = key;
        }
        __syncthreads();
        if (top[0] == winners[k]) {
            #pragma unroll
            for (int j = 1; j < beam; ++j) top[j-1] = top[j];
            top[beam-1] = 0;
        }
    }
    // Soften overconfident draft logits when comparing branches. The
    // target sampler is independent of these proposal scores.
    constexpr float scale = 0.7f;
    float maximum = ordered_to_float<T>(winners[0] >> 16);
    float sum = 0;
    for (int i = tid; i < vocab; i += blockDim.x) sum += __expf((float(logits[i])-maximum)*scale);
    sum = warp_reduce_sum(sum);
    if (!(tid&31)) sums[tid/32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = warp_reduce_sum(sums[tid]);
        if (tid < beam) {
            float score = (ordered_to_float<T>(winners[tid] >> 16) - maximum)*scale - __logf(sum);
            score = isfinite(score) ? fminf(score, 0.f) : -INFINITY;
            state->best[blockIdx.x][tid] = {score + state->scores[first+blockIdx.x], int(0xffff-(winners[tid]&0xffff))};
        }
    }
}

__global__ void select(State* state, const uint32_t* mapping, int first, int next, int parents) {
    int used[beam] = {};
    for (int i = 0; i < beam; ++i) {
        int best = 0;
        for (int j = 1; j < parents; ++j) {
            if (state->best[j][used[j]].score > state->best[best][used[best]].score) best = j;
        }
        auto candidate = state->best[best][used[best]++];
        state->parents[next+i] = first+best;
        state->tokens[next+i] = mapping[candidate.id];
        state->scores[next+i] = candidate.score;
    }
}

// Log probabilities never increase down a path. Break ties in expansion
// order, so every retained candidate also retains all its ancestors.
// Compact in the original order and remap parent indices with the same mask.
__global__ void prune(const State* state, Tree* tree, uint32_t* tokens) {
    int i = threadIdx.x;
    float score = state->scores[i+1];
    int rank = 0;
    #pragma unroll
    for (int j = 0; j < candidates; ++j) {
        float other = __shfl_sync(0xffffffff, score, j);
        rank += other > score || (other == score && j < i);
    }
    uint32_t keep = __ballot_sync(0xffffffff, rank < speculative::nodes-1);
    if (!(keep & (1u << i))) return;
    int node = __popc(keep & ((1u << i)-1)) + 1;
    int parent = state->parents[i+1];
    tree->parent[node] = __popc(keep & ((1u << parent)-1));
    tokens[node] = state->tokens[i+1];
}

struct Model {
    int vocab, scratch = 0;
    DeviceBuf state, features, mapping, keys, values, tables;
    DeviceBuf input_norm, hidden_norm, post_norm, final_norm;
    DraftLinear fc, qkv, out, gate_up, down, lm_head;

    explicit Model(int size) : vocab(size) {}

    // EAGLE3 takes the inputs of decoder layers 2, L/2 and L-3.
    template<class T, class R>
    void save(cudaStream_t stream, const R* hidden, int rows, int width, int layer, int layers) {
        int part = layer == 2 ? 0 : layer == layers/2 ? 1 : layer == layers-3 ? 2 : -1;
        if (part >= 0) save_hidden<<<rows, 256, 0, stream>>>(hidden, features.as<T>(), width, part);
    }

    void load_mapping(const uint8_t* data, int target) {
        if (mapping.ptr) throw std::runtime_error("duplicate draft vocabulary map");
        std::vector<uint32_t> ids(vocab);
        for (int i = 0; i < vocab; ++i) {
            int64_t offset;
            std::memcpy(&offset, data + i*sizeof(offset), sizeof(offset));
            if (offset < 0 || offset >= target-i || (i && offset+i <= ids[i-1])) {
                throw std::runtime_error("invalid EAGLE3 vocabulary map");
            }
            ids[i] = offset+i;
        }
        mapping.ensure(ids.size()*sizeof(uint32_t));
        check_cuda(cudaMemcpy(mapping.ptr, ids.data(), mapping.bytes, cudaMemcpyHostToDevice), "upload draft vocabulary");
    }

    template<class M>
    void init(M& model) {
        if (!mapping.ptr) throw std::runtime_error("missing draft.d2t");
        const int H = model.cfg.hidden_size, I = model.cfg.intermediate_size;
        const int Q = model.cfg.num_attention_heads*128, KV = model.cfg.num_key_value_heads*128;
        auto norm_weight = [&](const char* name) {
            return model.take_weight(std::string("draft.")+name+".weight", {H});
        };
        input_norm = norm_weight("midlayer.input_layernorm");
        hidden_norm = norm_weight("midlayer.hidden_norm");
        post_norm = norm_weight("midlayer.post_attention_layernorm");
        final_norm = norm_weight("norm");
        fc.load(model, model.load_dense(3*H, {{"draft.fc", H}}), true);
        qkv.load(model, model.load_dense(2*H, {{"draft.midlayer.self_attn.q_proj", Q},
                                    {"draft.midlayer.self_attn.k_proj", KV},
                                    {"draft.midlayer.self_attn.v_proj", KV}}), true);
        out.load(model, model.load_dense(Q, {{"draft.midlayer.self_attn.o_proj", H}}));
        gate_up.load(model, model.load_dense(H, {{"draft.midlayer.mlp.gate_proj", I}, {"draft.midlayer.mlp.up_proj", I}}));
        down.load(model, model.load_dense(I, {{"draft.midlayer.mlp.down_proj", H}}));
        lm_head.load(model, model.load_dense(H, {{"draft.lm_head", vocab}}));
        int pages = std::min<int>(model.num_kv_blocks, model.graph_max_blocks);
        scratch = pages*16;
        state.ensure(sizeof(State));
        keys.ensure((size_t(scratch)+candidates)*KV*2);
        values.ensure(keys.bytes);
        std::vector<int> host(pages);
        std::iota(host.begin(), host.end(), 0);
        tables.ensure(pages*sizeof(int));
        check_cuda(cudaMemcpy(tables.ptr, host.data(), tables.bytes, cudaMemcpyHostToDevice), "upload draft block table");
        auto warm = [&](const DraftLinear& op, int rows, bool add = false) {
            if (!op.packed.ptr) model.get_or_create_plan(rows, op.outputs, op.inputs, add);
        };
        warm(fc, depth+1);
        warm(qkv, depth+1);
        warm(qkv, beam);
        for (int rows : {1, beam}) {
            warm(out, rows, true);
            warm(gate_up, rows);
            warm(down, rows, true);
            warm(lm_head, rows);
        }
    }

    // Reuse target scratch while the draft is running. Only the auxiliary
    // hidden states and draft K/V survive the next target forward.
    template<class T, class M>
    void project_kv(M& m, int rows, const uint32_t* inputs, const uint32_t* positions, const int* slots,
                    const ushort2* grid = nullptr) {
        int width = m.cfg.hidden_size;
        int heads = m.cfg.num_attention_heads, kv = m.cfg.num_key_value_heads;
        norm<<<dim3(rows, 2), width/8, 0, m.stream>>>(
            m.hidden_buf.template as<T>(), hidden_norm.as<T>(), m.gate_up_buf.template as<T>(), width,
            m.cfg.rms_norm_eps, m.embed_tokens.template as<T>(), inputs, input_norm.as<T>());
        qkv.project(m, rows, m.gate_up_buf.template as<T>(), m.qkv_buf.template as<T>());
        fused_qkv_norm_rope_cache_kernel<T, false><<<dim3(rows, heads+kv), 32, 0, m.stream>>>(
            m.qkv_buf.template as<T>(), m.q_buf.template as<T>(), nullptr, nullptr,
            m.cos_cache.template as<T>(), m.sin_cache.template as<T>(), positions, slots,
            keys.as<T>(), values.as<T>(), heads, kv, 128, 16, m.cfg.rms_norm_eps, grid);
    }

    template<class T, class M>
    void prefill(M& m, StepMetadata real, int rows, const ushort2* grid) {
        prime<<<1, 1, 0, m.stream>>>(state.as<State>(), m.draft->tree.template as<Tree>(),
                                    m.out_tokens_dev.template as<uint32_t>(), real.contexts, rows);
        // Position i consumes target features at i and the embedding of i+1.
        // Defer the last row until the decode graph sees the sampled token.
        if (rows > 1) {
            fc.project(m, rows-1, features.as<T>(), m.hidden_buf.template as<T>());
            project_kv<T>(m, rows-1, real.tokens+1, real.positions, nullptr, grid);
        }
        check_cuda(cudaGetLastError(), "prime EAGLE3 cache");
    }

    template<class T, class M>
    void predict(M& m, int level) {
        int width = m.cfg.hidden_size, inter = m.cfg.intermediate_size;
        int heads = m.cfg.num_attention_heads, kv = m.cfg.num_key_value_heads;
        auto* s = state.as<State>();
        int rows = level ? beam : 1;
        auto* q = m.q_buf.template as<T>() + (level ? 0 : depth*heads*128);
        auto* hidden = m.hidden_buf.template as<T>() + (level ? 0 : depth*width);
        auto* normed = m.normed_buf.template as<T>();
        auto* attn = m.attn_out_buf.template as<T>();
        auto* act = m.mlp_act_buf.template as<T>();
        auto* logits = m.logits_buf.template as<T>();
        paged_attention_d128_kernel<T, false, true><<<dim3(rows, heads), 128, 0, m.stream>>>(
            q, keys.as<T>(), values.as<T>(), nullptr, &s->length, tables.as<int>(), attn,
            1, heads, kv, 16, m.graph_max_blocks, nullptr, s->paths);
        out.project(m, rows, attn, hidden, true);
        norm<<<rows, width/8, 0, m.stream>>>(hidden, post_norm.as<T>(), normed, width, m.cfg.rms_norm_eps);
        gate_up.project(m, rows, normed, m.gate_up_buf.template as<T>());
        fused_gate_up_silu_kernel<<<dim3(rows, (inter/8+255)/256), 256, 0, m.stream>>>(
            m.gate_up_buf.template as<T>(), act, rows, inter);
        down.project(m, rows, act, hidden, true);
        norm<<<rows, width/8, 0, m.stream>>>(hidden, final_norm.as<T>(), normed, width, m.cfg.rms_norm_eps);
        lm_head.project(m, rows, normed, logits);
        int first = level ? 1+(level-1)*beam : 0;
        rank<<<rows, 1024, 0, m.stream>>>(s, logits, vocab, first);
        select<<<1, 1, 0, m.stream>>>(s, mapping.as<uint32_t>(), first, 1+level*beam, rows);
    }

    template<class T, class M>
    void propose(M& m, Tree* tree, StepMetadata real, StepMetadata check) {
        auto* s = state.as<State>();
        int width = m.cfg.hidden_size;
        accepted<<<depth+1, 256, 0, m.stream>>>(s, tree, real, check, features.as<uint4>(),
                                                m.mlp_act_buf.template as<uint4>(), width, scratch);
        fc.project(m, depth+1, m.mlp_act_buf.template as<T>(), m.hidden_buf.template as<T>());
        project_kv<T>(m, depth+1, s->inputs, s->positions, s->slots);
        predict<T>(m, 0);
        for (int level = 1; level < depth; ++level) {
            auto* parent = m.hidden_buf.template as<uint4>() + (level == 1 ? depth*width/8 : 0);
            children<<<beam, 256, 0, m.stream>>>(s, real, parent, m.normed_buf.template as<uint4>(),
                                                 width, level, scratch, m.cfg.max_seq_len);
            check_cuda(cudaMemcpyAsync(m.hidden_buf.ptr, m.normed_buf.ptr, size_t(beam)*width*sizeof(T),
                                       cudaMemcpyDeviceToDevice, m.stream), "gather EAGLE3 paths");
            project_kv<T>(m, beam, s->inputs, s->positions, s->slots);
            predict<T>(m, level);
        }
        prune<<<1, candidates, 0, m.stream>>>(s, tree, check.tokens);
        check_cuda(cudaGetLastError(), "EAGLE3 proposal");
    }
};
} // namespace eagle
