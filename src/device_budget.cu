#include "device_budget.cuh"
#include "gpu.cuh"
#include <fstream>
#include <sys/resource.h>
#include <unistd.h>

uint64_t budget::resident_bytes() {
    std::ifstream stat("/proc/self/statm");
    uint64_t pages, rss;
    if (!(stat >> pages >> rss))
        throw std::runtime_error("cannot read process RSS");
    return rss * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
}
void budget::check_host() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage))
        throw std::runtime_error("cannot read peak RSS");
    if (uint64_t(usage.ru_maxrss) * 1024 > host)
        throw std::runtime_error("16 GiB process RSS budget exceeded");
}
namespace {
void nvcheck(nvmlReturn_t rc) {
    if (rc != NVML_SUCCESS)
        throw std::runtime_error(std::string("NVML: ") + nvmlErrorString(rc));
}
} // namespace
DeviceUsage::DeviceUsage() {
    nvcheck(nvmlInit_v2());
    try {
        GPU(cudaGetDevice(&ordinal));
        char pci[32];
        GPU(cudaDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
        nvcheck(nvmlDeviceGetHandleByPciBusId_v2(pci, &handle));
        if (used() + budget::GiB >= budget::device)
            throw std::runtime_error(
                "insufficient device-wide VRAM headroom to initialize inference within 14 GiB");
    } catch (...) {
        nvmlShutdown();
        throw;
    }
}
DeviceUsage::~DeviceUsage() {
    nvmlShutdown();
}
uint64_t DeviceUsage::used() const {
    nvmlMemory_v2_t memory{};
    memory.version = nvmlMemory_v2;
    nvcheck(nvmlDeviceGetMemoryInfo_v2(handle, &memory));
    return memory.used;
}
DeviceBudget::DeviceBudget(const DeviceUsage& usage) : gpu(usage) {
    try {
        GPU(cudaDeviceSynchronize());
        GPU(cudaDeviceGetMemPool(&previous, gpu.ordinal));
        GPU(cudaMemPoolTrimTo(previous, 0));
        uint64_t occupied = gpu.used();
        if (occupied + budget::device_margin >= budget::device)
            throw std::runtime_error("insufficient device-wide VRAM headroom for inference");
        // Round down to a coarse pool allocation granularity.
        capacity = (budget::device - occupied - budget::device_margin) / (32 * budget::MiB) *
                   (32 * budget::MiB);
        if (!capacity)
            throw std::runtime_error("insufficient device memory budget");
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.location = {cudaMemLocationTypeDevice, gpu.ordinal};
        props.maxSize = capacity;
        GPU(cudaMemPoolCreate(&pool, &props));
        uint64_t actual = 0;
        GPU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrMaxPoolSize, &actual));
        if (actual != capacity)
            throw std::runtime_error("CUDA did not honor the requested memory pool cap");
        uint64_t keep = 128 * budget::MiB;
        GPU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
        GPU(cudaDeviceSetMemPool(gpu.ordinal, pool));
    } catch (...) {
        if (pool)
            cudaMemPoolDestroy(pool);
        throw;
    }
}
DeviceBudget::~DeviceBudget() {
    cudaDeviceSetMemPool(gpu.ordinal, previous);
    cudaStreamSynchronize(0);
    cudaMemPoolDestroy(pool);
}
size_t DeviceBudget::available() const {
    uint64_t allocated = 0, reserved = 0;
    GPU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &allocated));
    GPU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    uint64_t occupied = gpu.used(), outside = occupied > reserved ? occupied - reserved : 0;
    uint64_t cap = outside + budget::device_margin < budget::device
                       ? std::min(capacity, budget::device - outside - budget::device_margin)
                       : 0;
    return cap > allocated ? cap - allocated : 0;
}
void DeviceBudget::reclaim() const {
    GPU(cudaStreamSynchronize(0));
    GPU(cudaMemPoolTrimTo(pool, 0));
}
void DeviceBudget::verify() const {
    auto occupied = gpu.used();
    if (occupied > budget::device)
        throw std::runtime_error("device-wide memory.used exceeded 14 GiB");
    uint64_t reserved = 0;
    GPU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    auto outside = occupied > reserved ? occupied - reserved : 0;
    if (outside + capacity > budget::device)
        throw std::runtime_error("device-wide VRAM headroom changed during inference; free GPU memory "
                                 "to stay within 14 GiB");
    budget::check_host();
}
