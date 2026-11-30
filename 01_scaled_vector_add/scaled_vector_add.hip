#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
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
constexpr unsigned int kSingleWorkgroupSize = 64;
constexpr unsigned int kTimingIterations = 25;
constexpr size_t kDefaultElements = size_t{1} << 22;
constexpr float kDefaultScalar = 2.0f;
constexpr float kVerificationTolerance = 1.0e-5f;

inline unsigned int ceiling_div(size_t n, size_t b) {
  return static_cast<unsigned int>((n + b - 1) / b);
}

__global__ void scaled_vector_add_single_workgroup(float a, const float *x, float *y, size_t n) {
  size_t index = threadIdx.x;
  const size_t stride = blockDim.x;
  while (index < n) {
    y[index] = a * x[index] + y[index];
    index += stride;
  }
}

__global__ void scaled_vector_add_one_thread_per_element(float a, const float *x, float *y, size_t n) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < n) {
    y[index] = a * x[index] + y[index];
  }
}

__global__ void scaled_vector_add_grid_stride(float a, const float *x, float *y, size_t n) {
  const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < n; index += stride) {
    y[index] = a * x[index] + y[index];
  }
}

void scaled_vector_add_cpu(float a, const std::vector<float> &x, const std::vector<float> &y,
                           std::vector<float> &result) {
  for (size_t i = 0; i < x.size(); ++i) {
    result[i] = a * x[i] + y[i];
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
    std::printf("  %-20s: passed (worst relative error %.3e)\n", "verification",
                static_cast<double>(worst_relative_error));
    return 0;
  }

  std::fprintf(stderr,
               "  %-20s: FAILED for %s - %zu of %zu elements outside tolerance "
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

int main(int argc, char **argv) {
  size_t elements = kDefaultElements;
  float a = kDefaultScalar;

  if (argc > 1) {
    elements = static_cast<size_t>(std::strtoull(argv[1], nullptr, 10));
  }
  if (argc > 2) {
    a = static_cast<float>(std::atof(argv[2]));
  }
  if (elements == 0) {
    std::fprintf(stderr, "error: the element count must be a positive integer, got '%s'\n",
                 argc > 1 ? argv[1] : "0");
    return EXIT_FAILURE;
  }

  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));

  const double theoretical_peak_gbs =
      2.0 * static_cast<double>(props.memoryClockRate) * 1.0e3 *
      (static_cast<double>(props.memoryBusWidth) / 8.0) / 1.0e9;

  const size_t bytes_per_array = elements * sizeof(float);

  // One read of x, one read of y and one write of y per element.
  const double bytes_per_element = 3.0 * sizeof(float);

  std::printf("Scaled vector add (AXPY)\n");
  std::printf("  %-20s: %s\n", "device", props.name);
  std::printf("  %-20s: %d\n", "compute units", props.multiProcessorCount);
  std::printf("  %-20s: %d work-items\n", "wavefront width", props.warpSize);
  std::printf("  %-20s: %.1f GB/s (clock x bus width)\n", "theoretical peak BW",
              theoretical_peak_gbs);
  std::printf("  %-20s: %zu (%.1f MiB per array)\n", "elements", elements,
              static_cast<double>(bytes_per_array) / (1024.0 * 1024.0));
  std::printf("  %-20s: %g\n\n", "scalar a", static_cast<double>(a));

  std::vector<float> h_x(elements);
  std::vector<float> h_y(elements);
  std::vector<float> h_reference(elements);
  std::vector<float> h_result(elements);

  std::iota(h_x.begin(), h_x.end(), 1.0f);
  std::fill(h_y.begin(), h_y.end(), 1.0f);
  scaled_vector_add_cpu(a, h_x, h_y, h_reference);

  float *d_x = nullptr;
  float *d_y = nullptr;
  HIP_CHECK(hipMalloc(&d_x, bytes_per_array));
  HIP_CHECK(hipMalloc(&d_y, bytes_per_array));
  HIP_CHECK(hipMemcpy(d_x, h_x.data(), bytes_per_array, hipMemcpyHostToDevice));

  double baseline_ms = 0.0;
  size_t failures = 0;

  // Resets the output, checks one launch, then times the strategy.
  const auto run_strategy = [&](const char *label, auto &&launch) {
    HIP_CHECK(
        hipMemcpy(d_y, h_y.data(), bytes_per_array, hipMemcpyHostToDevice));
    launch();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(h_result.data(), d_y, bytes_per_array,
                        hipMemcpyDeviceToHost));
    failures += verify(label, h_reference, h_result);

    hipEvent_t start{};
    hipEvent_t stop{};
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start));
    for (unsigned int iteration = 0; iteration < kTimingIterations; ++iteration) {
      launch();
    }
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));

    float total_milliseconds = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&total_milliseconds, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));

    const double milliseconds =
        static_cast<double>(total_milliseconds) / kTimingIterations;
    const double per_launch_megabytes =
        bytes_per_element * static_cast<double>(elements) / 1.0e6;
    if (baseline_ms == 0.0) {
      baseline_ms = milliseconds;
    }
    std::printf("  %-20s: %.3f ms/launch, %.1f GB/s, %.1fx baseline\n", "time",
                milliseconds, per_launch_megabytes / milliseconds,
                baseline_ms / milliseconds);
  };

  std::printf("Strategy 1: one workgroup (%u work-items), strided loop\n",
              kSingleWorkgroupSize);
  run_strategy("single workgroup", [&]() {
    scaled_vector_add_single_workgroup<<<dim3(1, 1, 1),
                                        dim3(kSingleWorkgroupSize, 1, 1)>>>(
        a, d_x, d_y, elements);
  });

  std::printf("\nStrategy 2: one work-item per element (%u per block)\n",
              kBlockSize);
  {
    const unsigned int grid_size = ceiling_div(elements, kBlockSize);
    if (grid_size > static_cast<unsigned int>(props.maxGridSize[0])) {
      std::fprintf(stderr,
                   "  %-20s: skipped, %u blocks needed but gridDim.x is capped "
                   "at %d\n",
                   "grid", grid_size, props.maxGridSize[0]);
    } else {
      std::printf("  %-20s: %u blocks x %u work-items\n", "grid", grid_size,
                  kBlockSize);
      run_strategy("one work-item per element", [&]() {
        scaled_vector_add_one_thread_per_element<<<dim3(grid_size, 1, 1),
                                                  dim3(kBlockSize, 1, 1)>>>(
            a, d_x, d_y, elements);
      });
    }
  }

  std::printf(
      "\nStrategy 3: grid-stride loop (%u per block, grid sized to the GPU)\n",
      kBlockSize);
  {
    int blocks_per_cu = 0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_cu, scaled_vector_add_grid_stride,
        static_cast<int>(kBlockSize), 0));

    unsigned int grid_size =
        static_cast<unsigned int>(props.multiProcessorCount) *
        static_cast<unsigned int>(blocks_per_cu);
    grid_size = std::min(grid_size, ceiling_div(elements, kBlockSize));

    const size_t total_work_items = static_cast<size_t>(grid_size) * kBlockSize;
    std::printf(
        "  %-20s: %u blocks x %u work-items = %zu work-items (%d per CU)\n",
        "grid", grid_size, kBlockSize, total_work_items, blocks_per_cu);
    std::printf("  %-20s: about %zu elements per work-item\n", "work",
                (elements + total_work_items - 1) / total_work_items);

    run_strategy("grid-stride loop", [&]() {
      scaled_vector_add_grid_stride<<<dim3(grid_size, 1, 1),
                                      dim3(kBlockSize, 1, 1)>>>(a, d_x, d_y,
                                                                elements);
    });
  }

  HIP_CHECK(hipFree(d_x));
  HIP_CHECK(hipFree(d_y));

  if (failures != 0) {
    std::fprintf(stderr, "\nverification failed for %zu element(s) in total\n",
                 failures);
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
