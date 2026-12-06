#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(command)                                                     \
  do {                                                                         \
    const hipError_t error = (command);                                        \
    if (error != hipSuccess) {                                                 \
      std::fprintf(stderr, "HIP error: '%s' (code %d) at %s:%d\n",             \
                   hipGetErrorString(error), static_cast<int>(error), __FILE__, \
                   __LINE__);                                                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

constexpr unsigned int kBlockSize = 256;
constexpr unsigned int kSmallWindow = 5;
constexpr unsigned int kLargeWindow = 9;
constexpr unsigned int kTimingIterations = 25;
constexpr size_t kDefaultElements = size_t{1} << 22;
constexpr float kVerificationTolerance = 1.0e-5f;

template <unsigned int BlockSize, unsigned int WindowSize>
__global__ __launch_bounds__(BlockSize) void stencil_global_memory(
    const float *__restrict__ input, float *__restrict__ output, size_t n) {
  static_assert(BlockSize > 0 && WindowSize % 2 == 1,
                "BlockSize must be positive and WindowSize must be odd");

  const size_t index = static_cast<size_t>(blockIdx.x) * BlockSize + threadIdx.x;
  if (index >= n) {
    return;
  }

  constexpr int radius = static_cast<int>(WindowSize / 2);
  constexpr float inv_window = 1.0f / static_cast<float>(WindowSize);
  const long long last = static_cast<long long>(n) - 1;
  float sum = 0.0f;

#pragma unroll
  for (int offset = -radius; offset <= radius; ++offset) {
    long long neighbour = static_cast<long long>(index) + offset;
    neighbour = neighbour < 0 ? 0 : (neighbour > last ? last : neighbour);
    sum += input[static_cast<size_t>(neighbour)];
  }
  output[index] = sum * inv_window;
}

template <unsigned int BlockSize, unsigned int WindowSize>
__global__ __launch_bounds__(BlockSize) void stencil_shared_memory(
    const float *__restrict__ input, float *__restrict__ output, size_t n) {
  static_assert(BlockSize > 0 && WindowSize % 2 == 1,
                "BlockSize must be positive and WindowSize must be odd");

  if (n == 0) {
    return;
  }

  constexpr int radius = static_cast<int>(WindowSize / 2);
  constexpr unsigned int buffer_size = BlockSize + WindowSize - 1;
  __shared__ float buffer[buffer_size];

  const size_t block_start = static_cast<size_t>(blockIdx.x) * BlockSize;
  const long long last = static_cast<long long>(n) - 1;

  for (unsigned int slot = threadIdx.x; slot < buffer_size; slot += BlockSize) {
    long long src = static_cast<long long>(block_start) +
                    static_cast<long long>(slot) - radius;
    src = src < 0 ? 0 : (src > last ? last : src);
    buffer[slot] = input[static_cast<size_t>(src)];
  }
  __syncthreads();

  const size_t index = block_start + threadIdx.x;
  if (index >= n) {
    return;
  }

  constexpr float inv_window = 1.0f / static_cast<float>(WindowSize);
  float sum = 0.0f;

#pragma unroll
  for (unsigned int offset = 0; offset < WindowSize; ++offset) {
    sum += buffer[threadIdx.x + offset];
  }
  output[index] = sum * inv_window;
}

void stencil_cpu(const std::vector<float> &input, std::vector<float> &output,
                 unsigned int window_size) {
  const long long radius = static_cast<long long>(window_size / 2);
  const long long last = static_cast<long long>(input.size()) - 1;

  for (size_t i = 0; i < input.size(); ++i) {
    float sum = 0.0f;
    for (long long offset = -radius; offset <= radius; ++offset) {
      long long neighbour = static_cast<long long>(i) + offset;
      neighbour = neighbour < 0 ? 0 : (neighbour > last ? last : neighbour);
      sum += input[static_cast<size_t>(neighbour)];
    }
    output[i] = sum / static_cast<float>(window_size);
  }
}

size_t verify(const char *label, const std::vector<float> &expected,
              const std::vector<float> &actual) {
  size_t mismatches = 0;
  size_t first_bad = 0;
  float worst_relative_error = 0.0f;

  for (size_t i = 0; i < expected.size(); ++i) {
    const float difference = std::fabs(actual[i] - expected[i]);
    const float magnitude = std::max(1.0f, std::fabs(expected[i]));
    const float relative_error = difference / magnitude;

    if (!std::isfinite(relative_error)) {
      if (mismatches == 0) {
        first_bad = i;
      }
      ++mismatches;
      worst_relative_error = relative_error;
      continue;
    }

    if (relative_error > worst_relative_error) {
      worst_relative_error = relative_error;
    }
    if (relative_error > kVerificationTolerance) {
      if (mismatches == 0) {
        first_bad = i;
      }
      ++mismatches;
    }
  }

  if (mismatches == 0) {
    std::printf("  %-22s: passed (worst relative error %.3e)\n", "verification",
                static_cast<double>(worst_relative_error));
    return 0;
  }

  std::fprintf(stderr,
               "  %-22s: FAILED for %s - %zu of %zu elements outside tolerance "
               "%.1e\n",
               "verification", label, mismatches, expected.size(),
               static_cast<double>(kVerificationTolerance));
  std::fprintf(stderr,
               "  first mismatch at index %zu: expected %g, got %g "
               "(worst relative error %.3e)\n",
               first_bad, static_cast<double>(expected[first_bad]),
               static_cast<double>(actual[first_bad]),
               static_cast<double>(worst_relative_error));
  return mismatches;
}

template <unsigned int WindowSize>
size_t run_window_size(const std::vector<float> &h_input,
                       std::vector<float> &h_reference,
                       std::vector<float> &h_result, const float *d_input,
                       float *d_output, unsigned int grid_size) {
  stencil_cpu(h_input, h_reference, WindowSize);

  const size_t elements = h_input.size();
  const size_t bytes = elements * sizeof(float);
  const dim3 block(kBlockSize, 1, 1);
  const dim3 grid(grid_size, 1, 1);
  const double naive_bytes = static_cast<double>(WindowSize + 1) * sizeof(float);
  const double staged_bytes =
      (1.0 + static_cast<double>(kBlockSize + WindowSize - 1) / kBlockSize) *
      sizeof(float);
  const double effective_megabytes = 2.0 * static_cast<double>(bytes) / 1.0e6;

  std::printf("Window size %u (%u-point average, radius %u)\n", WindowSize,
              WindowSize, WindowSize / 2);
  std::printf("  %-22s: %u blocks x %u work-items\n", "grid", grid.x, kBlockSize);
  std::printf("  %-22s: %.0f naive versus %.1f staged bytes per element\n",
              "traffic (logical)", naive_bytes, staged_bytes);

  size_t failures = 0;
  double baseline_ms = 0.0;
  const auto run = [&](const char *label, auto &&launch) {
    HIP_CHECK(hipMemset(d_output, 0xFF, bytes));
    launch();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(h_result.data(), d_output, bytes, hipMemcpyDeviceToHost));
    failures += verify(label, h_reference, h_result);

    hipEvent_t start{};
    hipEvent_t stop{};
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start));
    for (unsigned int iteration = 0; iteration < kTimingIterations; ++iteration) {
      launch();
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));

    float total_milliseconds = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_milliseconds, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    const double milliseconds =
        static_cast<double>(total_milliseconds) / kTimingIterations;
    if (baseline_ms == 0.0) {
      baseline_ms = milliseconds;
    }
    std::printf("  %-22s: %.3f ms/launch, %.1f effective GB/s, %.2fx baseline\n",
                label, milliseconds, effective_megabytes / milliseconds,
                baseline_ms / milliseconds);
  };

  run("naive, global memory", [&]() {
    stencil_global_memory<kBlockSize, WindowSize>
        <<<grid, block>>>(d_input, d_output, elements);
  });

  run("shared, halo in LDS", [&]() {
    stencil_shared_memory<kBlockSize, WindowSize>
        <<<grid, block>>>(d_input, d_output, elements);
  });

  std::printf("\n");
  return failures;
}

int main(int argc, char **argv) {
  size_t elements = kDefaultElements;

  if (argc > 1) {
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(argv[1], &end, 10);
    if (argv[1][0] == '-' || end == argv[1] || *end != '\0' || parsed == 0) {
      std::fprintf(
          stderr,
          "error: the element count must be a positive integer, got '%s'\n",
          argv[1]);
      return EXIT_FAILURE;
    }
    elements = static_cast<size_t>(parsed);
  }

  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));

  const size_t grid_blocks = (elements - 1) / kBlockSize + 1;
  if (grid_blocks > static_cast<size_t>(props.maxGridSize[0])) {
    std::fprintf(stderr,
                 "error: %zu blocks needed, but gridDim.x is capped at %d\n",
                 grid_blocks, props.maxGridSize[0]);
    return EXIT_FAILURE;
  }
  const unsigned int grid_size = static_cast<unsigned int>(grid_blocks);

  const size_t bytes = elements * sizeof(float);

  std::printf("1D stencil with a shared-memory halo\n");
  std::printf("  %-22s: %s\n", "device", props.name);
  std::printf("  %-22s: %zu (%.1f MiB per array)\n", "elements", elements,
              static_cast<double>(bytes) / (1024.0 * 1024.0));
  std::printf("\n");

  std::vector<float> h_input(elements);
  std::vector<float> h_reference(elements);
  std::vector<float> h_result(elements);

  unsigned int state = 12345;
  for (float &value : h_input) {
    state = state * 1664525u + 1013904223u;
    value = static_cast<float>(state >> 8) / 16777216.0f;
  }

  float *d_input = nullptr;
  float *d_output = nullptr;
  HIP_CHECK(hipMalloc(&d_input, bytes));
  HIP_CHECK(hipMalloc(&d_output, bytes));
  HIP_CHECK(hipMemcpy(d_input, h_input.data(), bytes, hipMemcpyHostToDevice));

  size_t failures = 0;

  failures += run_window_size<kSmallWindow>(h_input, h_reference, h_result,
                                            d_input, d_output, grid_size);
  failures += run_window_size<kLargeWindow>(h_input, h_reference, h_result,
                                            d_input, d_output, grid_size);

  HIP_CHECK(hipFree(d_input));
  HIP_CHECK(hipFree(d_output));

  if (failures != 0) {
    std::fprintf(stderr, "\nverification failed for %zu element(s) in total\n",
                 failures);
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
