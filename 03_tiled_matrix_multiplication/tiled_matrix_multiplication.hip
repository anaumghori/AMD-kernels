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

constexpr unsigned int kBlockSide = 16;
constexpr unsigned int kTimingIterations = 25;

struct Shape {
  size_t rows;
  size_t inner;
  size_t cols;
};

__global__ void multiply_naive(const float *a, const float *b, float *c,
                               Shape shape) {
  const size_t row = static_cast<size_t>(blockIdx.y) * kBlockSide + threadIdx.y;
  const size_t col = static_cast<size_t>(blockIdx.x) * kBlockSide + threadIdx.x;
  if (row >= shape.rows || col >= shape.cols) {
    return;
  }

  float sum = 0.0f;
  for (size_t k = 0; k < shape.inner; ++k) {
    sum += a[row * shape.inner + k] * b[k * shape.cols + col];
  }
  c[row * shape.cols + col] = sum;
}

template <unsigned int OutputsPerSide>
__global__ void multiply_tiled(const float *a, const float *b, float *c,
                               Shape shape) {
  constexpr unsigned int tile = kBlockSide * OutputsPerSide;
  __shared__ float tile_a[tile][tile];
  __shared__ float tile_b[tile][tile];
  const size_t block_row = static_cast<size_t>(blockIdx.y) * tile;
  const size_t block_col = static_cast<size_t>(blockIdx.x) * tile;
  float sums[OutputsPerSide][OutputsPerSide]{};

  for (size_t base = 0; base < shape.inner; base += tile) {
#pragma unroll
    for (unsigned int i = 0; i < OutputsPerSide; ++i) {
      const unsigned int y = threadIdx.y + i * kBlockSide;
#pragma unroll
      for (unsigned int j = 0; j < OutputsPerSide; ++j) {
        const unsigned int x = threadIdx.x + j * kBlockSide;
        tile_a[y][x] = block_row + y < shape.rows && base + x < shape.inner
                           ? a[(block_row + y) * shape.inner + base + x]
                           : 0.0f;
        tile_b[y][x] = base + y < shape.inner && block_col + x < shape.cols
                           ? b[(base + y) * shape.cols + block_col + x]
                           : 0.0f;
      }
    }
    __syncthreads();

#pragma unroll
    for (unsigned int k = 0; k < tile; ++k) {
#pragma unroll
      for (unsigned int i = 0; i < OutputsPerSide; ++i) {
        const float left = tile_a[threadIdx.y + i * kBlockSide][k];
#pragma unroll
        for (unsigned int j = 0; j < OutputsPerSide; ++j) {
          sums[i][j] += left * tile_b[k][threadIdx.x + j * kBlockSide];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (unsigned int i = 0; i < OutputsPerSide; ++i) {
    const size_t row = block_row + threadIdx.y + i * kBlockSide;
#pragma unroll
    for (unsigned int j = 0; j < OutputsPerSide; ++j) {
      const size_t col = block_col + threadIdx.x + j * kBlockSide;
      if (row < shape.rows && col < shape.cols) {
        c[row * shape.cols + col] = sums[i][j];
      }
    }
  }
}

std::vector<double> multiply_cpu(const std::vector<float> &a,
                                 const std::vector<float> &b, Shape shape) {
  std::vector<double> result(shape.rows * shape.cols);
  for (size_t row = 0; row < shape.rows; ++row) {
    for (size_t k = 0; k < shape.inner; ++k) {
      const double left = a[row * shape.inner + k];
      for (size_t col = 0; col < shape.cols; ++col) {
        result[row * shape.cols + col] += left * b[k * shape.cols + col];
      }
    }
  }
  return result;
}

int main(int argc, char **argv) {
  Shape shape{513, 257, 769};
  if (argc != 1 && argc != 4) {
    std::fprintf(stderr, "usage: %s [rows inner cols]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (argc == 4) {
    size_t *dimensions[] = {&shape.rows, &shape.inner, &shape.cols};
    for (int i = 0; i < 3; ++i) {
      const char *arg = argv[i + 1];
      const char *end = arg + std::strlen(arg);
      const auto parsed = std::from_chars(arg, end, *dimensions[i]);
      if (parsed.ec != std::errc{} || parsed.ptr != end || *dimensions[i] == 0) {
        std::fprintf(stderr, "invalid matrix dimension: '%s'\n", arg);
        return EXIT_FAILURE;
      }
    }
  }

  const size_t max_input = std::vector<float>().max_size();
  if (shape.rows > max_input / shape.inner || shape.inner > max_input / shape.cols ||
      shape.rows > std::vector<double>().max_size() / shape.cols) {
    std::fprintf(stderr, "matrix dimensions exceed addressable storage\n");
    return EXIT_FAILURE;
  }

  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  if ((shape.cols - 1) / kBlockSide >= static_cast<size_t>(props.maxGridSize[0]) ||
      (shape.rows - 1) / kBlockSide >= static_cast<size_t>(props.maxGridSize[1])) {
    std::fprintf(stderr, "matrix dimensions exceed the device grid limits\n");
    return EXIT_FAILURE;
  }
  const auto grid = [&](unsigned int tile) {
    return dim3(static_cast<unsigned int>((shape.cols - 1) / tile + 1),
                static_cast<unsigned int>((shape.rows - 1) / tile + 1));
  };
  const dim3 block(kBlockSide, kBlockSide);

  std::vector<float> a(shape.rows * shape.inner), b(shape.inner * shape.cols);
  unsigned int state = 12345;
  for (auto *matrix : {&a, &b}) {
    for (float &value : *matrix) {
      state = state * 1664525u + 1013904223u;
      value = (static_cast<int>(state >> 28) - 8) / 8.0f;
    }
  }
  const auto reference = multiply_cpu(a, b, shape);
  std::vector<float> result(reference.size());
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  HIP_CHECK(hipMalloc(&d_a, a.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_b, b.size() * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_c, result.size() * sizeof(float)));
  HIP_CHECK(hipMemcpy(d_a, a.data(), a.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b, b.data(), b.size() * sizeof(float), hipMemcpyHostToDevice));

  std::printf("%s: (%zu x %zu) * (%zu x %zu)\n", props.name, shape.rows,
              shape.inner, shape.inner, shape.cols);
  hipEvent_t start{}, stop{};
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  bool passed = true;
  const auto run = [&](const char *label, auto launch) {
    HIP_CHECK(hipMemset(d_c, 0xff, result.size() * sizeof(float)));
    launch();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(result.data(), d_c, result.size() * sizeof(float),
                        hipMemcpyDeviceToHost));
    for (size_t i = 0; i < result.size(); ++i) {
      if (!(std::abs(result[i] - reference[i]) <= 1e-5 * (1.0 + std::abs(reference[i])))) {
        std::fprintf(stderr, "%s failed at (%zu, %zu): expected %.10g, got %.10g\n",
                     label, i / shape.cols, i % shape.cols, reference[i], result[i]);
        passed = false;
        return;
      }
    }

    HIP_CHECK(hipEventRecord(start));
    for (unsigned int i = 0; i < kTimingIterations; ++i) {
      launch();
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(stop));
    HIP_CHECK(hipEventSynchronize(stop));
    float elapsed = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
    const double ms = static_cast<double>(elapsed) / kTimingIterations;
    std::printf("%s: passed, %.3f ms, %.1f GFLOP/s\n", label, ms,
                2.0 * shape.rows * shape.inner * shape.cols / (ms * 1e6));
  };

  run("naive", [&] {
    multiply_naive<<<grid(kBlockSide), block>>>(d_a, d_b, d_c, shape);
  });
  run("16x16 tile", [&] {
    multiply_tiled<1><<<grid(kBlockSide), block>>>(d_a, d_b, d_c, shape);
  });
  run("32x32 tile, 2x2 per thread", [&] {
    multiply_tiled<2><<<grid(2 * kBlockSide), block>>>(d_a, d_b, d_c, shape);
  });

  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_c));
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
