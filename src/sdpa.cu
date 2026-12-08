#include "sdpa.cuh"
#include <array>
namespace {
struct Desc {
    cudnnBackendDescriptor_t handle{};
    explicit Desc(cudnnBackendDescriptorType_t type) {
        GPU(cudnnBackendCreateDescriptor(type, &handle));
    }
    Desc(const Desc&) = delete;
    ~Desc() {
        cudnnBackendDestroyDescriptor(handle);
    }
    template <class T>
    void set(cudnnBackendAttributeName_t key, cudnnBackendAttributeType_t type, const T* ptr,
             int n = 1) {
        GPU(cudnnBackendSetAttribute(handle, key, type, n, ptr));
    }
    void seal() {
        GPU(cudnnBackendFinalize(handle));
    }
};
} // namespace
struct AttentionPlan {
    Desc execution{CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR};
    bool supported = false;
    AttentionPlan(Compute& g, int batch, int length) {
        std::vector<std::unique_ptr<Desc>> tensors;
        Desc op(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR),
            graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        cudnnBackendAttributeName_t keys[] = {
            CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC,
            CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC,
            CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC};
        for (int i = 0; i < 5; ++i) {
            auto& tensor =
                *tensors.emplace_back(std::make_unique<Desc>(CUDNN_BACKEND_TENSOR_DESCRIPTOR));
            int64_t shape[] = {batch, 24, length, 128}, strides[] = {length * 3072, 128, 3072, 1},
                    uid = i + 1, align = 16;
            auto dtype = CUDNN_DATA_BFLOAT16;
            if (i == 4) {
                std::fill_n(shape, 4, 1);
                std::fill_n(strides, 4, 1);
                dtype = CUDNN_DATA_FLOAT;
                align = 4;
                bool value = true;
                tensor.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, &value);
            }
            tensor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
            tensor.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, shape, 4);
            tensor.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, strides, 4);
            tensor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &align);
            tensor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &dtype);
            tensor.seal();
            op.set(keys[i], CUDNN_TYPE_BACKEND_DESCRIPTOR, &tensor.handle);
        }
        op.seal();
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &g.dnn);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, &op.handle);
        graph.seal();
        Desc heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        auto mode = CUDNN_HEUR_MODE_A;
        heur.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.handle);
        heur.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, &mode);
        heur.seal();
        int64_t n = 0;
        GPU(cudnnBackendGetAttribute(heur.handle, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                     CUDNN_TYPE_BACKEND_DESCRIPTOR, 0, &n, nullptr));
        if (!n)
            return;
        Desc config(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        GPU(cudnnBackendGetAttribute(heur.handle, CUDNN_ATTR_ENGINEHEUR_RESULTS,
                                     CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &n, &config.handle));
        execution.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, &g.dnn);
        execution.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                      &config.handle);
        auto rc = cudnnBackendFinalize(execution.handle);
        if (rc == CUDNN_STATUS_NOT_SUPPORTED)
            return;
        GPU(rc);
        int64_t bytes = 0;
        GPU(cudnnBackendGetAttribute(execution.handle, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                     CUDNN_TYPE_INT64, 1, &n, &bytes));
        supported = bytes >= 0 && size_t(bytes) <= g.scratch;
    }
};
Tensor WindowAttention::run(Compute& g, const Tensor& q, const Tensor& k, const Tensor& v, int batch) {
    int length = q.rows() / batch;
    auto& plan = plans[{batch, length}];
    if (!plan)
        plan = std::make_shared<AttentionPlan>(g, batch, length);
    if (!plan->supported)
        return flash_attention(q, k, v, batch);
    Tensor out(q.t, q.h, q.w, q.c);
    float scale = 1 / std::sqrt(128.f);
    int64_t ids[] = {1, 2, 3, 4, 5};
    void* data[] = {q.bf(), k.bf(), v.bf(), out.bf(), &scale};
    void* work = g.work.storage.get();
    Desc variant(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    variant.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, ids, 5);
    variant.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, data, 5);
    variant.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, &work);
    variant.seal();
    GPU(cudnnBackendExecute(g.dnn, plan->execution.handle, variant.handle));
    return out;
}
