#pragma once
// Device helpers shared by the solver binaries and the tests: the row sampler
// of Algorithm 1, line 1, its iteration counter, and the block-norm kernel
// behind metrics::gram_coherence.

#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <cstdint>

// Row sampler (Algorithm 1, line 1). Writes n row indices in {0, ..., m-1} to
// d_rows, where n is the number of rows drawn per launch: b for mini-batch
// SGD and s*b for CA-SGD.
//
// Index i of the launch with counter value iter = *d_iter is the first 32-bit
// output u of the Philox4x32-10 subsequence iter*n + i under seed rng_seed,
// reduced to floor(u * m / 2^32). The indices depend on (rng_seed, iter, n, i)
// only, so every rank computes the same rows without a host generator and
// without communication, as the block-column partition requires.
//
// Line 1 specifies s*b indices drawn i.i.d. uniformly with replacement. The
// kernel relates to that specification as follows.
//   - The draws are pseudorandom. Distinct (iter, i) use distinct Philox
//     subsequences, and an index can repeat within a launch.
//   - The multiply-high reduction to {0, ..., m-1} is near-uniform, not
//     exactly uniform: unless m divides 2^32, some indices receive one more
//     preimage than others, so each index has probability within 2^-32 of
//     1/m.
//   - The subsequence is keyed on iter*n + i, so changing n (that is, b or s)
//     changes which rows a run reads, even with the same seed.
__global__ inline void sample_rows_kernel(
    int* __restrict__ d_rows, int n, int m,
    unsigned long long rng_seed,
    const int* __restrict__ d_iter)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long iter = (unsigned long long)(unsigned)*d_iter;
    curandStatePhilox4_32_10_t s;
    curand_init(rng_seed, iter * (unsigned long long)n + i, 0, &s);
    // floor(u * m / 2^32), formed in 64 bits.
    d_rows[i] = (int)(((unsigned long long)curand(&s) * (unsigned long long)(unsigned)m) >> 32);
}

// Advances the device-resident iteration counter that sample_rows_kernel
// reads. Launched with one thread at the start of each step, so the counter
// is 1 at the first step after a reset to 0.
__global__ inline void increment_counter(int* __restrict__ d_iter)
{
    ++(*d_iter);
}

// Squared Frobenius norms of the off-diagonal b x b blocks of the FP32 Gram
// matrix d_G (sb x sb, column-major, sb = s*b). For each pair i < j the kernel
// sums the squares of the block in rows i*b.., columns j*b.., and writes the
// result to block_norms[j*(j-1)/2 + i], s*(s-1)/2 values in all. That block
// is the transpose of G_{j,i}, the block the correction of Algorithm 1,
// line 11 reads; the two norms agree when d_G is symmetric.
//
// Launch with a dim3(s, s) grid and 256 threads per block; the shared-memory
// reduction assumes that block size. Grid blocks with i >= j return at once.
// Used only by metrics::gram_coherence, outside the captured graphs.
__global__ inline void gram_block_frob_sq_kernel(
    const float* __restrict__ d_G,
    float*       __restrict__ block_norms,
    int sb, int b)
{
    int j = blockIdx.x, i = blockIdx.y;
    if (i >= j) return;

    __shared__ float sdata[256];

    float partial = 0.f;
    for (int elem = threadIdx.x; elem < b * b; elem += 256) {
        int r = elem % b, c = elem / b;
        float v = d_G[(j * b + c) * sb + (i * b + r)];
        partial += v * v;
    }
    sdata[threadIdx.x] = partial;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        block_norms[j * (j - 1) / 2 + i] = sdata[0];
}
