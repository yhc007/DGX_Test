extern "C" __global__ void vector_add(float* a, float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// Naive matrix multiplication (for comparison)
extern "C" __global__ void matrix_mul(float* a, float* b, float* c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += a[row * n + k] * b[k * n + col];
        }
        c[row * n + col] = sum;
    }
}

// Optimized matrix multiplication with shared memory tiling
#define TILE_SIZE 32

extern "C" __global__ void matrix_mul_shared(float* a, float* b, float* c, int n) {
    __shared__ float tile_a[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_b[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;
    int num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE + threadIdx.x;
        if (row < n && a_col < n) {
            tile_a[threadIdx.y][threadIdx.x] = a[row * n + a_col];
        } else {
            tile_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        int b_row = t * TILE_SIZE + threadIdx.y;
        if (b_row < n && col < n) {
            tile_b[threadIdx.y][threadIdx.x] = b[b_row * n + col];
        } else {
            tile_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

// Shared memory with bank conflict padding
#define TILE_SIZE_V2 32

extern "C" __global__ void matrix_mul_shared_v2(float* __restrict__ a,
                                                 float* __restrict__ b,
                                                 float* __restrict__ c,
                                                 int n) {
    __shared__ float tile_a[TILE_SIZE_V2][TILE_SIZE_V2 + 1];
    __shared__ float tile_b[TILE_SIZE_V2][TILE_SIZE_V2 + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE_V2 + ty;
    int col = blockIdx.x * TILE_SIZE_V2 + tx;

    float sum = 0.0f;
    int num_tiles = (n + TILE_SIZE_V2 - 1) / TILE_SIZE_V2;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE_V2 + tx;
        tile_a[ty][tx] = (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;

        int b_row = t * TILE_SIZE_V2 + ty;
        tile_b[ty][tx] = (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE_V2; k++) {
            sum = fmaf(tile_a[ty][k], tile_b[k][tx], sum);
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

// ============================================================================
// Tensor Core implementation using WMMA (Warp Matrix Multiply Accumulate)
// ============================================================================

#include <mma.h>
using namespace nvcuda;

// WMMA tile dimensions for FP16
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

// Block configuration for Tensor Core kernel
#define WARP_SIZE 32
#define WARPS_PER_BLOCK_X 4
#define WARPS_PER_BLOCK_Y 4
#define BLOCK_DIM_X (WARPS_PER_BLOCK_X * WARP_SIZE)  // 128
#define BLOCK_DIM_Y WARPS_PER_BLOCK_Y                 // 4

// Tensor Core kernel using FP16 with FP32 accumulation
// Input: FP16 matrices, Output: FP32 matrix
extern "C" __global__ void matrix_mul_wmma_fp16(
    const half* __restrict__ a,
    const half* __restrict__ b,
    float* __restrict__ c,
    int M, int N, int K)
{
    // Shared memory for tiles
    __shared__ half smem_a[WARPS_PER_BLOCK_Y * WMMA_M][WMMA_K + 8];  // +8 for bank conflict
    __shared__ half smem_b[WMMA_K][WARPS_PER_BLOCK_X * WMMA_N + 8];

    // Warp and lane indices
    int warpId = threadIdx.y;
    int laneId = threadIdx.x;

    // Warp position in output tile
    int warpX = warpId % WARPS_PER_BLOCK_X;
    int warpY = warpId / WARPS_PER_BLOCK_X;

    // Global position
    int blockRowStart = blockIdx.y * (WARPS_PER_BLOCK_Y * WMMA_M);
    int blockColStart = blockIdx.x * (WARPS_PER_BLOCK_X * WMMA_N);

    int warpRowStart = blockRowStart + warpY * WMMA_M;
    int warpColStart = blockColStart + warpX * WMMA_N;

    // Declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> frag_b;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_c;

    // Initialize accumulator
    wmma::fill_fragment(frag_c, 0.0f);

    // Loop over K dimension
    for (int k = 0; k < K; k += WMMA_K) {
        // Load tiles into shared memory (collaborative loading)
        // Each thread loads multiple elements

        // Load A tile
        for (int i = threadIdx.y; i < WARPS_PER_BLOCK_Y * WMMA_M; i += blockDim.y) {
            int globalRow = blockRowStart + i;
            for (int j = threadIdx.x; j < WMMA_K; j += WARP_SIZE) {
                int globalCol = k + j;
                if (globalRow < M && globalCol < K) {
                    smem_a[i][j] = a[globalRow * K + globalCol];
                } else {
                    smem_a[i][j] = __float2half(0.0f);
                }
            }
        }

        // Load B tile
        for (int i = threadIdx.y; i < WMMA_K; i += blockDim.y) {
            int globalRow = k + i;
            for (int j = threadIdx.x; j < WARPS_PER_BLOCK_X * WMMA_N; j += WARP_SIZE) {
                int globalCol = blockColStart + j;
                if (globalRow < K && globalCol < N) {
                    smem_b[i][j] = b[globalRow * N + globalCol];
                } else {
                    smem_b[i][j] = __float2half(0.0f);
                }
            }
        }

        __syncthreads();

        // Load fragments from shared memory and perform WMMA
        wmma::load_matrix_sync(frag_a, &smem_a[warpY * WMMA_M][0], WMMA_K + 8);
        wmma::load_matrix_sync(frag_b, &smem_b[0][warpX * WMMA_N], WARPS_PER_BLOCK_X * WMMA_N + 8);

        // Perform matrix multiply-accumulate
        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);

        __syncthreads();
    }

    // Store result to global memory
    if (warpRowStart < M && warpColStart < N) {
        wmma::store_matrix_sync(&c[warpRowStart * N + warpColStart], frag_c, N, wmma::mem_row_major);
    }
}

// Simplified Tensor Core kernel - single warp per 16x16 output tile
extern "C" __global__ void matrix_mul_wmma_simple(
    const half* __restrict__ a,
    const half* __restrict__ b,
    float* __restrict__ c,
    int M, int N, int K)
{
    // Each warp computes one 16x16 output tile
    int warpM = (blockIdx.y * blockDim.y + threadIdx.y);
    int warpN = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;

    if (warpM * WMMA_M >= M || warpN * WMMA_N >= N) return;

    // Declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> frag_a;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> frag_b;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_c;

    wmma::fill_fragment(frag_c, 0.0f);

    // Loop over K dimension
    for (int k = 0; k < K; k += WMMA_K) {
        int aRow = warpM * WMMA_M;
        int aCol = k;
        int bRow = k;
        int bCol = warpN * WMMA_N;

        // Bounds check and load
        if (aRow < M && aCol + WMMA_K <= K) {
            wmma::load_matrix_sync(frag_a, &a[aRow * K + aCol], K);
        } else {
            wmma::fill_fragment(frag_a, __float2half(0.0f));
        }

        if (bRow + WMMA_K <= K && bCol < N) {
            wmma::load_matrix_sync(frag_b, &b[bRow * N + bCol], N);
        } else {
            wmma::fill_fragment(frag_b, __float2half(0.0f));
        }

        wmma::mma_sync(frag_c, frag_a, frag_b, frag_c);
    }

    // Store result
    int cRow = warpM * WMMA_M;
    int cCol = warpN * WMMA_N;
    if (cRow < M && cCol < N) {
        wmma::store_matrix_sync(&c[cRow * N + cCol], frag_c, N, wmma::mem_row_major);
    }
}

// Helper kernel to convert FP32 to FP16
extern "C" __global__ void convert_fp32_to_fp16(const float* __restrict__ input,
                                                 half* __restrict__ output,
                                                 int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = __float2half(input[idx]);
    }
}

// Helper kernel to convert FP16 to FP32
extern "C" __global__ void convert_fp16_to_fp32(const half* __restrict__ input,
                                                 float* __restrict__ output,
                                                 int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = __half2float(input[idx]);
    }
}
