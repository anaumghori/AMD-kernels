#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <hip/hip_runtime.h>

#define HIP_CHECK(command)                                                     \
  do {                                                                         \
    const hipError_t error = (command);                                         \
    if (error != hipSuccess) {                                                 \
      std::fprintf(stderr, "%s failed at %s:%d: %s\n", #command, __FILE__,      \
                   __LINE__, hipGetErrorString(error));                        \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

constexpr unsigned int kBlockSize = 256;
constexpr unsigned int kTimingIterations = 25;
constexpr float kThreshold = 0.5f;

struct Sum {
  __device__ double operator()(float value) const { return value; }
};

struct CountAbove {
  __device__ unsigned int operator()(float value) const { return value > kThreshold; }
};

template <typename T>
__device__ T wave_sum(T value) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down(value, offset);
  }
  return value;
}

template <typename T>
__device__ void write_block_sum(T value, T *output) {
  // At most eight wavefronts in a 256-thread block on wave32 or wave64.
  __shared__ T wave_sums[kBlockSize / 32];
  const unsigned int lane = threadIdx.x % warpSize;
  const unsigned int wave = threadIdx.x / warpSize;
  value = wave_sum(value);
  if (lane == 0) {
    wave_sums[wave] = value;
  }
  __syncthreads();

  if (wave == 0) {
    value = wave_sum(lane < kBlockSize / warpSize ? wave_sums[lane] : T{});
    if (lane == 0) {
      output[blockIdx.x] = value;
    }
  }
}

template <bool Atomic, typename Operation, typename T>
__global__ void reduce_input(const float *input, size_t n, T *output, Operation op) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * kBlockSize + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * kBlockSize;
  const size_t packs = n / 4;
  const auto *packed = reinterpret_cast<const float4 *>(input);
  T local{};
  for (size_t i = tid; i < packs; i += stride) {
    const float4 v = packed[i];
    local += op(v.x);
    local += op(v.y);
    local += op(v.z);
    local += op(v.w);
  }
  if (tid < n % 4) {
    local += op(input[4 * packs + tid]);
  }

  if constexpr (Atomic) {
    atomicAdd(output, local);
  } else {
    write_block_sum(local, output);
  }
}

template <typename T>
__global__ void finish_reduction(const T *partials, unsigned int blocks, T *output) {
  T local{};
  for (unsigned int i = threadIdx.x; i < blocks; i += kBlockSize) {
    local += partials[i];
  }
  write_block_sum(local, output);
}

template <typename Operation, typename T>
bool compare_strategies(const char *name, Operation op, T expected, double tolerance,
                        const float *input, size_t n, unsigned int blocks) {
  T *partials = nullptr, *result = nullptr;
  HIP_CHECK(hipMalloc(&partials, blocks * sizeof(T)));
  HIP_CHECK(hipMalloc(&result, sizeof(T)));
  hipEvent_t start{}, stop{};
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));

  const auto run = [&](const char *strategy, auto launch) {
    HIP_CHECK(hipMemset(result, 0xff, sizeof(T)));
    launch();
    T actual{};
    HIP_CHECK(hipMemcpy(&actual, result, sizeof(T), hipMemcpyDeviceToHost));
    if (!(std::abs(static_cast<double>(actual) - expected) <= tolerance)) {
      std::fprintf(stderr, "%s, %s failed: expected %.17g, got %.17g\n",
                   name, strategy, static_cast<double>(expected), static_cast<double>(actual));
      return false;
    }

    HIP_CHECK(hipEventRecord(start));
    for (unsigned int i = 0; i < kTimingIterations; ++i) {
      launch();
    }
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
    const double ms = static_cast<double>(elapsed) / kTimingIterations;
    std::printf("%s, %s: passed (%.17g), %.3f ms, %.1f input GB/s\n",
                name, strategy, static_cast<double>(actual), ms, n * sizeof(float) / (ms * 1e6));
    return true;
  };

  const bool atomic_ok = run("atomic (including reset)", [&] {
    HIP_CHECK(hipMemsetAsync(result, 0, sizeof(T), nullptr));
    reduce_input<true><<<blocks, kBlockSize>>>(input, n, result, op);
    HIP_CHECK(hipGetLastError());
  });
  const bool two_pass_ok = run("two passes", [&] {
    reduce_input<false><<<blocks, kBlockSize>>>(input, n, partials, op);
    HIP_CHECK(hipGetLastError());
    finish_reduction<<<1, kBlockSize>>>(partials, blocks, result);
    HIP_CHECK(hipGetLastError());
  });

  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(partials));
  HIP_CHECK(hipFree(result));
  return atomic_ok && two_pass_ok;
}

int main(int argc, char **argv) {
  unsigned int elements = (1u << 24) + 3;
  if (argc > 2) {
    std::fprintf(stderr, "usage: %s [elements]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (argc == 2) {
    const char *end = argv[1] + std::strlen(argv[1]);
    const auto parsed = std::from_chars(argv[1], end, elements);
    if (parsed.ec != std::errc{} || parsed.ptr != end || elements == 0) {
      std::fprintf(stderr, "expected a positive 32-bit element count, got '%s'\n", argv[1]);
      return EXIT_FAILURE;
    }
  }

  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  const unsigned int blocks = std::min((elements - 1) / (4 * kBlockSize) + 1,
                                       4u * props.multiProcessorCount);
  std::printf("%s: %u elements, %u blocks x %u threads, wave%d, count threshold %g\n",
              props.name, elements, blocks, kBlockSize, props.warpSize, kThreshold);

  std::vector<float> input(elements);
  long double reference_sum = 0.0L;
  unsigned int reference_count = 0;
  unsigned int state = 12345;
  for (float &value : input) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state) * 0x1p-32f;
    reference_sum += value;
    reference_count += value > kThreshold;
  }

  float *d_input = nullptr;
  const size_t bytes = input.size() * sizeof(float);
  HIP_CHECK(hipMalloc(&d_input, bytes));
  HIP_CHECK(hipMemcpy(d_input, input.data(), bytes, hipMemcpyHostToDevice));
  const double expected = static_cast<double>(reference_sum);
  const bool sum_ok = compare_strategies("sum", Sum{}, expected, 1e-10 * expected,
                                          d_input, elements, blocks);
  const bool count_ok = compare_strategies("count", CountAbove{}, reference_count, 0.0,
                                            d_input, elements, blocks);
  HIP_CHECK(hipFree(d_input));
  return sum_ok && count_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
