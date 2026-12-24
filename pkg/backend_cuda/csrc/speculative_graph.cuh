#pragma once

#if CUDART_VERSION >= 12080
namespace speculative {

template<class F>
void capture(cudaStream_t stream, cudaGraph_t graph, F record, cudaGraphNode_t* after = nullptr) {
    check_cuda(cudaStreamBeginCaptureToGraph(stream, graph, after, nullptr, after ? 1 : 0,
                                              cudaStreamCaptureModeThreadLocal), "begin speculative capture");
    try {
        record();
    } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        throw;
    }
    check_cuda(cudaStreamEndCapture(stream, &graph), "end speculative capture");
}

struct Branch {
    cudaGraphNode_t node;
    cudaGraph_t* arms;
};

// The routing kernel sets the device-side handle before the selected arm runs.
template<class Route>
Branch capture_branch(cudaStream_t stream, cudaGraph_t& graph, unsigned arms, Route route) {
    check_cuda(cudaGraphCreate(&graph, 0), "create speculative graph");
    cudaGraphConditionalHandle handle;
    check_cuda(cudaGraphConditionalHandleCreate(&handle, graph), "create speculative condition");
    capture(stream, graph, [&] { route(handle); });
    cudaGraphNode_t root = nullptr, node = nullptr;
    size_t count = 1;
    check_cuda(cudaGraphGetRootNodes(graph, &root, &count), "get speculative root");
    if (count != 1 || !root) throw std::runtime_error("expected one speculative routing kernel");
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = arms == 1 ? cudaGraphCondTypeIf : cudaGraphCondTypeSwitch;
    params.conditional.size = arms;
#if CUDART_VERSION >= 13000
    check_cuda(cudaGraphAddNode(&node, graph, &root, nullptr, 1, &params), "add speculative branch");
#else
    check_cuda(cudaGraphAddNode(&node, graph, &root, 1, &params), "add speculative branch");
#endif
    return {node, params.conditional.phGraph_out};
}

} // namespace speculative
#endif
