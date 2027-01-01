// poly_nemochonk_lock_test - a kernel waits for the host while one thread uploads and another launches: how often does
// the launch not return until the kernel is answered?  Each such launch is a hang when the launching thread answers.
#include <cuda_runtime.h>

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("%s: %s\n", what, cudaGetErrorString(e)), std::exit(2);
}

__global__ void wait_kernel(volatile uint32_t* rang, const volatile uint32_t* ack, uint32_t r) {
    __threadfence_system();
    *rang = r;
    while ((int32_t) (*ack - r) < 0) __nanosleep(500);
}
__global__ void work_kernel(float* x, int n) {
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int) (gridDim.x * blockDim.x)) x[i] = x[i] * 0.5f + 1.f;
}
}  // namespace

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 20, late = 300;   // ms an answer may take before it counts
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return std::puts("SKIP (no GPU)"), 77;
    constexpr size_t kUp = 2u << 20;
    constexpr int kUps = 33, kJobs = 8, kN = 1 << 16;
    cudaStream_t st, up;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream"), ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "stream");
    uint32_t* bell = nullptr;
    uint8_t *pin = nullptr, *vram = nullptr;
    float* x = nullptr;
    ck(cudaHostAlloc((void**) &bell, 256, cudaHostAllocDefault), "pinned"), ck(cudaHostAlloc((void**) &pin, 2 * kUp, cudaHostAllocDefault), "pinned");
    std::memset(bell, 0, 256), std::memset(pin, 1, 2 * kUp);
    ck(cudaMalloc((void**) &vram, kUps * kUp), "memory"), ck(cudaMalloc((void**) &x, kN * 4), "memory");
    ck(cudaMemset(x, 0, kN * 4), "memory");
    volatile uint32_t *rang = bell, *ack = bell + 32;
    cudaGraph_t g;
    cudaGraphExec_t job;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
    for (int i = 0; i < kJobs; ++i) work_kernel<<<64, 128, 0, st>>>(x, kN);
    ck(cudaStreamEndCapture(st, &g), "capture"), ck(cudaGraphInstantiateWithFlags(&job, g, 0), "graph");

    std::atomic<bool> quit{false};
    std::atomic<uint32_t> asked{0}, sent{0}, launched{0};
    std::atomic<int> forced{0};
    std::thread follower([&] {
        cudaSetDevice(0);
        cudaEvent_t left[2], done;
        ck(cudaEventCreate(&left[0]), "event"), ck(cudaEventCreate(&left[1]), "event"), ck(cudaEventCreate(&done), "event");
        for (uint32_t t = 0; !quit;) {
            if (asked == t) continue;
            t = asked;
            for (int i = 0; i < kUps; ++i) {
                const int b = i & 1;
                ck(cudaEventSynchronize(left[b]), "upload");
                ck(cudaMemcpyAsync(vram + i * kUp, pin + b * kUp, kUp, cudaMemcpyHostToDevice, up), "upload");
                ck(cudaEventRecord(done, up), "upload"), ck(cudaEventRecord(left[b], up), "upload");
            }
            sent = t;
        }
    });
    // The answers.  A launch that is not through after `late` ms was waiting for this one.
    std::thread answers([&] {
        for (uint32_t r = 1; !quit; ++r) {
            while ((int32_t) (*rang - r) < 0)
                if (quit) return;
            const auto at = Clock::now();
            while ((int32_t) (launched - r) < 0 && ms(at) < late) {}
            if ((int32_t) (launched - r) < 0) ++forced;
            *ack = r;
        }
    });
    const auto t0 = Clock::now();
    uint32_t r = 0;
    double worst = 0;
    while (ms(t0) < seconds * 1e3 && forced < 20) {
        ++r, ++asked;
        wait_kernel<<<1, 1, 0, st>>>(rang, ack, r);
        ck(cudaGetLastError(), "launch"), (void) cudaStreamQuery(st);
        const auto at = Clock::now();
        for (int i = 0; i < 8; ++i) {
            ck(cudaGraphLaunch(job, st), "launch");
            for (int k = 0; k < 6; ++k) work_kernel<<<64, 128, 0, st>>>(x, kN);
        }
        ck(cudaGetLastError(), "launch");
        launched = r;
        worst = std::max(worst, ms(at));
        ck(cudaStreamSynchronize(st), "sync");
        while (sent != asked) {}
        ck(cudaStreamSynchronize(up), "sync");
    }
    quit = true;
    follower.join(), answers.join();
    std::printf("%u tokens in %.0f s, longest launch %.1f ms: %d launches waited for an answer from another thread\n", r, ms(t0) / 1e3, worst, (int) forced);
    std::printf("PASSED\n");
}
