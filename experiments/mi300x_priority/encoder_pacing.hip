#include <hip/hip_runtime.h>
#include <cstdint>

__global__ void park_wave(uint64_t ticks) {
    const uint64_t begin = __builtin_amdgcn_s_memrealtime();
    while (__builtin_amdgcn_s_memrealtime() - begin < ticks)
        __builtin_amdgcn_s_sleep(16);
}

extern "C" int park(uint64_t ticks, hipStream_t stream) {
    hipLaunchKernelGGL(park_wave, dim3(1), dim3(1), 0, stream, ticks);
    return hipGetLastError();
}
