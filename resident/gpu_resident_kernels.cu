// ============================================================================
// gpu_resident_kernels.cu — Suite CUDA de Execucao 100% Residente na GPU
// Compilacao (Linux x86_64):
//   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
//        gpu_resident_kernels.cu -o libgpu_resident.so -lcudart
//
// Zero dependencias externas alem de CUDA Runtime e <cooperative_groups.h>.
// Todos os retornos cudaError_t sao verificados (fail-closed).
// ============================================================================

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace cg = cooperative_groups;

#define MEGA_DIM    512
#define MEGA_HIDDEN 1024
#define MEGA_VOCAB  1024
#define MEGA_LAYERS 4

#define MODE_FP32      0
#define MODE_Q8_0      1
#define MODE_I2_S      2
#define MODE_I2_S_DP4A 3

#define Q8_BLOCK_SIZE 32
#define Q8_BLOCK_BYTES 34

#define BW_FP32      0
#define BW_FP16      1
#define BW_Q8_0      2
#define BW_I2_S      3
#define BW_I2_S_DP4A 4
#define BW_Q8_0_DP4A 5
#define BW_NUM_FMTS  6

#define SUP_RING_CAPACITY 64
#define SUP_VECTOR_DIM    64
#define SUP_NUM_DOCS      256
#define SUP_I2S_LEN       256
#define SUP_JOURNAL_LEN   32

#define CMD_NONE          0
#define CMD_I2S_DOT       1
#define CMD_VECTOR_SEARCH 2
#define CMD_EMIT_DECISION 3
#define CMD_HALT          4

#define BLOCK_SIZE 256

#define CUDA_CHECK(expr, err_field, cleanup_label)                             \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "[gpu_resident] CUDA erro %d (%s) em %s:%d: %s\n", \
                    (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__,   \
                    #expr);                                                    \
            (err_field) = (int)_err;                                           \
            goto cleanup_label;                                                \
        }                                                                      \
    } while (0)

extern "C" {

typedef struct {
    char name[64];
    int cc_major;
    int cc_minor;
    int sm_count;
    int pad0;
    unsigned long long vram_bytes;
    int shared_mem_per_block;
    int cooperative_launch_supported;
    int barrier_max_blocks_per_sm;
    int mega_max_blocks_per_sm;
    int last_cuda_error;
    int pad1;
} GpuDeviceInfo;

typedef struct {
    int ok;
    int num_blocks;
    int block_size;
    int num_barriers;
    int repeats;
    int verified_passes;
    int verified_blocks;
    int last_cuda_error;
    double avg_us_per_barrier;
    double p99_us_per_barrier;
    double max_us_per_barrier;
    double min_us_per_barrier;
    double total_gpu_ms;
} BarrierBenchResult;

typedef struct {
    int ok;
    int mode;
    int steps;
    int num_blocks;
    int block_size;
    int launch_count;
    int nan_or_inf_count;
    int last_cuda_error;
    double gpu_ms;
    double tok_per_sec;
} MegaRunResult;

typedef struct {
    int ok;
    int format;
    int rows;
    int cols;
    int num_buffers;
    int repeats;
    unsigned long long bytes_per_buffer;
    unsigned long long pool_bytes;
    double avg_us;
    double p99_us;
    double max_us;
    double gb_per_s;
    double gw_per_s;
    double cosine_vs_fp32;
    int last_cuda_error;
    int nan_or_inf_count;
} BitwidthEntry;

typedef struct {
    int cmd_id;
    int cmd_type;
    int status;
    int reserved;
    float param0;
    float param1;
    float result;
    int aux_id;
} GpuSupSlot;

typedef struct {
    int head;
    int tail;
    int total_completed;
    int is_halted;
    GpuSupSlot slots[SUP_RING_CAPACITY];
} GpuSupRing;

typedef struct {
    int ok;
    int total_commands_exec;
    int i2s_done;
    int vec_searches_done;
    int decisions_done;
    int halted_cleanly;
    int cycles_used;
    int launch_count;
    double gpu_ms;
    float journal[SUP_JOURNAL_LEN];
    int last_cuda_error;
    int pad0;
} SupervisorResult;

} // extern "C"

// ============================================================================
// Conversoes e Helpers Deterministicos (Device & Host)
// ============================================================================

__host__ __device__ __forceinline__ float half_bits_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h & 0x7C00u) >> 10;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x0400u;
            out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out_bits, sizeof(float));
    return f;
}

__host__ static uint16_t float_to_half_bits_host(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
        return (uint16_t)(sign | half_m);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x0400u) {
            half_m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
}

__device__ __forceinline__ float block_reduce_sum_fast(float val, float* smem) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        float wval = (lane < (BLOCK_SIZE >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            wval += __shfl_down_sync(0xFFFFFFFFu, wval, offset);
        }
        if (lane == 0) {
            smem[0] = wval;
        }
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    return block_reduce_sum_fast(val, smem);
}

__device__ __forceinline__ float dot_row_fp32(
    const float* __restrict__ w_row,
    const float* __restrict__ x,
    int cols,
    float* smem
) {
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        acc += w_row[c] * x[c];
    }
    return block_reduce_sum_fast(acc, smem);
}

__device__ __forceinline__ float dot_row_q8_0(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ x,
    int cols,
    float* smem
) {
    int n_blocks = cols / Q8_BLOCK_SIZE;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = BLOCK_SIZE >> 5;
    float acc = 0.0f;
    for (int b = wid; b < n_blocks; b += n_warps) {
        const uint8_t* blk = w_row + (size_t)b * Q8_BLOCK_BYTES;
        float d = 0.0f;
        if (lane == 0) {
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            d = half_bits_to_float(d_bits);
        }
        d = __shfl_sync(0xFFFFFFFFu, d, 0);
        int8_t q = (int8_t)blk[2 + lane];
        float xv = x[b * Q8_BLOCK_SIZE + lane];
        acc += d * ((float)q * xv);
    }
    return block_reduce_sum_fast(acc, smem);
}

__device__ __forceinline__ float dot_row_i2_s(
    const uint32_t* __restrict__ w_row,
    const float* __restrict__ x,
    int cols,
    float scale,
    float* smem
) {
    int n_uints = cols / 16;
    int tid = (int)threadIdx.x;
    float acc = 0.0f;
    if ((n_uints & 31) == 0 && n_uints >= 32) {
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = BLOCK_SIZE >> 5;
        int shift = (lane & 15) * 2;
        int half_sel = (lane >= 16) ? 1 : 0;
        for (int u_base = wid * 32; u_base < n_uints; u_base += n_warps * 32) {
            uint32_t my_word = w_row[u_base + lane];
            int x_base = u_base * 16;
            #pragma unroll 4
            for (int s = 0; s < 16; ++s) {
                uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, my_word, s * 2);
                uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, my_word, s * 2 + 1);
                uint32_t src_w = half_sel ? w_hi : w_lo;
                uint32_t code = (src_w >> shift) & 3u;
                float xv = x[x_base + s * 32 + lane];
                acc += (code == 1u) ? xv : ((code == 2u) ? -xv : 0.0f);
            }
        }
    } else {
        for (int u = tid; u < n_uints; u += BLOCK_SIZE) {
            uint32_t p = w_row[u];
            int base = u * 16;
            #pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                uint32_t code = (p >> (i * 2)) & 3u;
                float xv = x[base + i];
                acc += (code == 1u) ? xv : ((code == 2u) ? -xv : 0.0f);
            }
        }
    }
    return block_reduce_sum_fast(acc * scale, smem);
}

__host__ __device__ __forceinline__ int8_t quant_i8_sym_round(float v) {
    float r = (v >= 0.0f) ? floorf(v + 0.5f) : ceilf(v - 0.5f);
    int q = (int)r;
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

__device__ __forceinline__ int32_t unpack_4trits_i8x4(uint32_t b) {
    uint32_t pos = ((b & 0x55u) * 0x00041041u) & 0x01010101u;
    uint32_t neg = (((b >> 1) & 0x55u) * 0x00041041u) & 0x01010101u;
    uint32_t clean_pos = pos & (~neg);
    uint32_t clean_neg = neg & (~pos);
    return (int32_t)(clean_pos | (clean_neg * 0xFFu));
}

__device__ __forceinline__ float dot_row_i2_s_dp4a(
    const uint32_t* __restrict__ w_row,
    const int32_t* __restrict__ x_q8_i32,
    int cols,
    float combined_scale,
    float* smem
) {
    int n_uints = cols / 16;
    int acc = 0;
    for (int u = (int)threadIdx.x; u < n_uints; u += BLOCK_SIZE) {
        uint32_t p = w_row[u];
        int xb = u * 4;
        acc = __dp4a(unpack_4trits_i8x4(p & 0xFFu), x_q8_i32[xb + 0], acc);
        acc = __dp4a(unpack_4trits_i8x4((p >> 8) & 0xFFu), x_q8_i32[xb + 1], acc);
        acc = __dp4a(unpack_4trits_i8x4((p >> 16) & 0xFFu), x_q8_i32[xb + 2], acc);
        acc = __dp4a(unpack_4trits_i8x4((p >> 24) & 0xFFu), x_q8_i32[xb + 3], acc);
    }
    return block_reduce_sum_fast((float)acc * combined_scale, smem);
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        if (other > val) val = other;
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float wval = (lane < (BLOCK_SIZE >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xFFFFFFFFu, wval, offset);
            if (other > wval) wval = other;
        }
        if (lane == 0) smem[0] = wval;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float dot_row_dispatch(
    int mode,
    const void* __restrict__ base_ptr,
    size_t row_idx,
    int cols,
    float scale,
    const float* __restrict__ x,
    const int8_t* __restrict__ x_q8,
    float x_q8_scale,
    float* smem
) {
    if (mode == MODE_FP32) {
        const float* w = ((const float*)base_ptr) + row_idx * (size_t)cols;
        return dot_row_fp32(w, x, cols, smem);
    } else if (mode == MODE_Q8_0) {
        size_t row_bytes = (size_t)(cols / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES;
        const uint8_t* w = ((const uint8_t*)base_ptr) + row_idx * row_bytes;
        return dot_row_q8_0(w, x, cols, smem);
    } else if (mode == MODE_I2_S_DP4A) {
        size_t row_uints = (size_t)(cols / 16);
        const uint32_t* w = ((const uint32_t*)base_ptr) + row_idx * row_uints;
        return dot_row_i2_s_dp4a(w, (const int32_t*)x_q8, cols, scale * x_q8_scale, smem);
    } else {
        size_t row_uints = (size_t)(cols / 16);
        const uint32_t* w = ((const uint32_t*)base_ptr) + row_idx * row_uints;
        return dot_row_i2_s(w, x, cols, scale, smem);
    }
}

static size_t matrix_bytes(int mode, size_t rows, size_t cols) {
    if (mode == MODE_FP32) return rows * cols * sizeof(float);
    if (mode == MODE_Q8_0) return rows * (cols / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES;
    return rows * (cols / 16) * sizeof(uint32_t);
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

// ============================================================================
// Prova 1: Barreira Cooperativa (1 unico launch, N grid.sync())
// ============================================================================

__global__ __launch_bounds__(BLOCK_SIZE, 2)
void k_coop_barrier_bench(
    int num_barriers,
    unsigned int* block_counters,
    unsigned int* pass_counter
) {
    cg::grid_group grid = cg::this_grid();
    int bid = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int gsz = (int)gridDim.x;

    for (int b = 0; b < num_barriers; ++b) {
        if (tid == 0) {
            block_counters[bid] += 1u;
        }
        grid.sync();
    }

    if (bid == 0 && tid == 0) {
        unsigned int ok_blocks = 0u;
        for (int k = 0; k < gsz; ++k) {
            if (block_counters[k] == (unsigned int)num_barriers) {
                ok_blocks++;
            }
        }
        pass_counter[0] = ok_blocks;
    }
}

// ============================================================================
// Prova 2: Megakernel Persistente Multi-Camada / Multi-Passo (1 launch)
// ============================================================================

__global__ __launch_bounds__(BLOCK_SIZE, 2)
void k_persistent_megakernel(
    int mode,
    int steps,
    int start_token,
    const float* __restrict__ embd,
    const float* __restrict__ rms_w,
    const float* __restrict__ out_norm_w,
    const void* __restrict__ w_gate,
    const void* __restrict__ w_up,
    const void* __restrict__ w_down,
    const void* __restrict__ w_lm,
    const float* __restrict__ tensor_scales,
    float* __restrict__ act_x,
    float* __restrict__ act_norm,
    float* __restrict__ act_h,
    int8_t* __restrict__ act_q8,
    float* __restrict__ act_q8_scale,
    float* __restrict__ logits,
    float* __restrict__ scratch_scalar,
    int* __restrict__ cur_tok_dev,
    int* __restrict__ token_history
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ float smem[BLOCK_SIZE];
    __shared__ int smem_idx[BLOCK_SIZE];

    int bid = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int gsz = (int)gridDim.x;

    if (bid == 0 && tid == 0) {
        cur_tok_dev[0] = start_token;
    }
    grid.sync();

    size_t gate_layer_bytes = (mode == MODE_FP32)
        ? (size_t)MEGA_HIDDEN * MEGA_DIM * sizeof(float)
        : (mode == MODE_Q8_0
            ? (size_t)MEGA_HIDDEN * (MEGA_DIM / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES
            : (size_t)MEGA_HIDDEN * (MEGA_DIM / 16) * sizeof(uint32_t));
    size_t down_layer_bytes = (mode == MODE_FP32)
        ? (size_t)MEGA_DIM * MEGA_HIDDEN * sizeof(float)
        : (mode == MODE_Q8_0
            ? (size_t)MEGA_DIM * (MEGA_HIDDEN / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES
            : (size_t)MEGA_DIM * (MEGA_HIDDEN / 16) * sizeof(uint32_t));

    for (int step = 0; step < steps; ++step) {
        int cur_tok = *(volatile const int*)cur_tok_dev;
        if (cur_tok < 0 || cur_tok >= MEGA_VOCAB) cur_tok = 0;

        // 1. Embedding lookup
        const float* e_row = embd + (size_t)cur_tok * MEGA_DIM;
        for (int i = bid * BLOCK_SIZE + tid; i < MEGA_DIM; i += gsz * BLOCK_SIZE) {
            act_x[i] = e_row[i];
        }
        grid.sync();

        // 2. Transformer FFN Residual Layers
        for (int l = 0; l < MEGA_LAYERS; ++l) {
            // 2a. RMSNorm(act_x) -> scalar inv_rms
            if (bid == 0) {
                float ss = 0.0f;
                for (int i = tid; i < MEGA_DIM; i += BLOCK_SIZE) {
                    float v = act_x[i];
                    ss += v * v;
                }
                float sum_sq = block_reduce_sum(ss, smem);
                if (tid == 0) {
                    scratch_scalar[0] = rsqrtf(sum_sq / (float)MEGA_DIM + 1e-5f);
                }
            }
            grid.sync();

            float inv_rms = *(volatile const float*)scratch_scalar;
            const float* rw = rms_w + (size_t)l * MEGA_DIM;
            for (int i = bid * BLOCK_SIZE + tid; i < MEGA_DIM; i += gsz * BLOCK_SIZE) {
                act_norm[i] = act_x[i] * inv_rms * rw[i];
            }
            grid.sync();

            // 2a-q. Quantizacao dinamica de ativacoes para W1.58A8 (__dp4a)
            float xq_scale = 0.0f;
            if (mode == MODE_I2_S_DP4A) {
                if (bid == 0) {
                    float amax = 0.0f;
                    for (int i = tid; i < MEGA_DIM; i += BLOCK_SIZE) {
                        float av = fabsf(act_norm[i]);
                        if (av > amax) amax = av;
                    }
                    float max_val = block_reduce_max(amax, smem);
                    if (tid == 0) {
                        act_q8_scale[0] = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
                    }
                }
                grid.sync();
                xq_scale = *(volatile const float*)act_q8_scale;
                float inv_s = (xq_scale > 0.0f) ? (1.0f / xq_scale) : 0.0f;
                for (int i = bid * BLOCK_SIZE + tid; i < MEGA_DIM; i += gsz * BLOCK_SIZE) {
                    act_q8[i] = quant_i8_sym_round(act_norm[i] * inv_s);
                }
                grid.sync();
            }

            // 2b. Gate + Up + SwiGLU
            const uint8_t* wg_l = ((const uint8_t*)w_gate) + (size_t)l * gate_layer_bytes;
            const uint8_t* wu_l = ((const uint8_t*)w_up) + (size_t)l * gate_layer_bytes;
            float sc_g = tensor_scales[l * 3 + 0];
            float sc_u = tensor_scales[l * 3 + 1];
            for (int r = bid; r < MEGA_HIDDEN; r += gsz) {
                float g = dot_row_dispatch(mode, wg_l, (size_t)r, MEGA_DIM, sc_g, act_norm, act_q8, xq_scale, smem);
                float u = dot_row_dispatch(mode, wu_l, (size_t)r, MEGA_DIM, sc_u, act_norm, act_q8, xq_scale, smem);
                if (tid == 0) {
                    float silu = g / (1.0f + expf(-g));
                    act_h[r] = silu * u;
                }
            }
            grid.sync();

            if (mode == MODE_I2_S_DP4A) {
                if (bid == 0) {
                    float amax = 0.0f;
                    for (int i = tid; i < MEGA_HIDDEN; i += BLOCK_SIZE) {
                        float av = fabsf(act_h[i]);
                        if (av > amax) amax = av;
                    }
                    float max_val = block_reduce_max(amax, smem);
                    if (tid == 0) {
                        act_q8_scale[0] = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
                    }
                }
                grid.sync();
                xq_scale = *(volatile const float*)act_q8_scale;
                float inv_s = (xq_scale > 0.0f) ? (1.0f / xq_scale) : 0.0f;
                for (int i = bid * BLOCK_SIZE + tid; i < MEGA_HIDDEN; i += gsz * BLOCK_SIZE) {
                    act_q8[i] = quant_i8_sym_round(act_h[i] * inv_s);
                }
                grid.sync();
            }

            // 2c. Down + Residual
            const uint8_t* wd_l = ((const uint8_t*)w_down) + (size_t)l * down_layer_bytes;
            float sc_d = tensor_scales[l * 3 + 2];
            for (int r = bid; r < MEGA_DIM; r += gsz) {
                float d = dot_row_dispatch(mode, wd_l, (size_t)r, MEGA_HIDDEN, sc_d, act_h, act_q8, xq_scale, smem);
                if (tid == 0) {
                    act_x[r] += d;
                }
            }
            grid.sync();
        }

        // 3. Final RMSNorm
        if (bid == 0) {
            float ss = 0.0f;
            for (int i = tid; i < MEGA_DIM; i += BLOCK_SIZE) {
                float v = act_x[i];
                ss += v * v;
            }
            float sum_sq = block_reduce_sum(ss, smem);
            if (tid == 0) {
                scratch_scalar[0] = rsqrtf(sum_sq / (float)MEGA_DIM + 1e-5f);
            }
        }
        grid.sync();

        float final_inv_rms = *(volatile const float*)scratch_scalar;
        for (int i = bid * BLOCK_SIZE + tid; i < MEGA_DIM; i += gsz * BLOCK_SIZE) {
            act_norm[i] = act_x[i] * final_inv_rms * out_norm_w[i];
        }
        grid.sync();

        float lm_xq_scale = 0.0f;
        if (mode == MODE_I2_S_DP4A) {
            if (bid == 0) {
                float amax = 0.0f;
                for (int i = tid; i < MEGA_DIM; i += BLOCK_SIZE) {
                    float av = fabsf(act_norm[i]);
                    if (av > amax) amax = av;
                }
                float max_val = block_reduce_max(amax, smem);
                if (tid == 0) {
                    act_q8_scale[0] = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
                }
            }
            grid.sync();
            lm_xq_scale = *(volatile const float*)act_q8_scale;
            float inv_s = (lm_xq_scale > 0.0f) ? (1.0f / lm_xq_scale) : 0.0f;
            for (int i = bid * BLOCK_SIZE + tid; i < MEGA_DIM; i += gsz * BLOCK_SIZE) {
                act_q8[i] = quant_i8_sym_round(act_norm[i] * inv_s);
            }
            grid.sync();
        }

        // 4. LM Head
        float sc_lm = tensor_scales[MEGA_LAYERS * 3];
        for (int v = bid; v < MEGA_VOCAB; v += gsz) {
            float val = dot_row_dispatch(mode, w_lm, (size_t)v, MEGA_DIM, sc_lm, act_norm, act_q8, lm_xq_scale, smem);
            if (tid == 0) {
                logits[v] = val;
            }
        }
        grid.sync();

        // 5. ArgMax deterministico (desempate pelo menor indice)
        if (bid == 0) {
            float best_val = -1e38f;
            int best_idx = 0;
            for (int v = tid; v < MEGA_VOCAB; v += BLOCK_SIZE) {
                float lv = logits[v];
                if (lv > best_val || (lv == best_val && v < best_idx)) {
                    best_val = lv;
                    best_idx = v;
                }
            }
            smem[tid] = best_val;
            smem_idx[tid] = best_idx;
            __syncthreads();
            for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float ov = smem[tid + stride];
                    int oi = smem_idx[tid + stride];
                    if (ov > smem[tid] || (ov == smem[tid] && oi < smem_idx[tid])) {
                        smem[tid] = ov;
                        smem_idx[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                token_history[step] = smem_idx[0];
                cur_tok_dev[0] = smem_idx[0];
            }
        }
        grid.sync();
    }
}

// ============================================================================
// Sub-prova 2B: Streaming Uncached de Largura de Banda (FP32/FP16/Q8_0/I2_S)
// ============================================================================

__global__ void k_bw_fp32(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    const float4* w4 = (const float4*)(w + (size_t)r * cols);
    const float4* x4 = (const float4*)x;
    int n4 = cols / 4;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n4; i += BLOCK_SIZE) {
        float4 a = w4[i];
        float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    __shared__ float smem[BLOCK_SIZE];
    float s = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) y[r] = s;
}

__global__ void k_bw_fp16(const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    const uint4* w8 = (const uint4*)(w + (size_t)r * cols);
    const float4* x4 = (const float4*)x;
    int n8 = cols / 8;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += BLOCK_SIZE) {
        uint4 p = w8[i];
        float4 b0 = x4[i * 2];
        float4 b1 = x4[i * 2 + 1];
        acc += half_bits_to_float((uint16_t)(p.x & 0xFFFFu)) * b0.x;
        acc += half_bits_to_float((uint16_t)(p.x >> 16)) * b0.y;
        acc += half_bits_to_float((uint16_t)(p.y & 0xFFFFu)) * b0.z;
        acc += half_bits_to_float((uint16_t)(p.y >> 16)) * b0.w;
        acc += half_bits_to_float((uint16_t)(p.z & 0xFFFFu)) * b1.x;
        acc += half_bits_to_float((uint16_t)(p.z >> 16)) * b1.y;
        acc += half_bits_to_float((uint16_t)(p.w & 0xFFFFu)) * b1.z;
        acc += half_bits_to_float((uint16_t)(p.w >> 16)) * b1.w;
    }
    __shared__ float smem[BLOCK_SIZE];
    float s = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) y[r] = s;
}

__global__ void k_bw_q8_0(const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    size_t row_bytes = (size_t)(cols / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES;
    __shared__ float smem[BLOCK_SIZE];
    float s = dot_row_q8_0(w + (size_t)r * row_bytes, x, cols, smem);
    if (threadIdx.x == 0) y[r] = s;
}

__global__ void k_bw_i2_s(const uint32_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, float scale) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    size_t row_u = (size_t)(cols / 16);
    __shared__ float smem[BLOCK_SIZE];
    float s = dot_row_i2_s(w + (size_t)r * row_u, x, cols, scale, smem);
    if (threadIdx.x == 0) y[r] = s;
}

// 1 warp = 1 linha (8 linhas por bloco), x_q8 (8 KB) em shared memory, 4 trits por __dp4a
__global__ void k_bw_i2_s_dp4a(
    const uint32_t* __restrict__ w,
    const int32_t* __restrict__ x_q8_i32,
    float combined_scale,
    float* __restrict__ y,
    int rows,
    int cols
) {
    __shared__ int32_t sx4[2048]; // suporta cols <= 8192 (8192 bytes int8)
    int n_i32 = cols / 4;
    for (int i = (int)threadIdx.x; i < n_i32; i += BLOCK_SIZE) {
        sx4[i] = x_q8_i32[i];
    }
    __syncthreads();

    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int r = (int)blockIdx.x * 8 + wid;
    if (r >= rows) return;

    const uint4* w4 = (const uint4*)(w + (size_t)r * (size_t)(cols / 16));
    int n4 = cols / 64;
    int acc = 0;
    for (int i = lane; i < n4; i += 32) {
        uint4 v = w4[i];
        int xb = i * 16;
        uint32_t p0 = v.x;
        acc = __dp4a(unpack_4trits_i8x4(p0 & 0xFFu), sx4[xb + 0], acc);
        acc = __dp4a(unpack_4trits_i8x4((p0 >> 8) & 0xFFu), sx4[xb + 1], acc);
        acc = __dp4a(unpack_4trits_i8x4((p0 >> 16) & 0xFFu), sx4[xb + 2], acc);
        acc = __dp4a(unpack_4trits_i8x4((p0 >> 24) & 0xFFu), sx4[xb + 3], acc);

        uint32_t p1 = v.y;
        acc = __dp4a(unpack_4trits_i8x4(p1 & 0xFFu), sx4[xb + 4], acc);
        acc = __dp4a(unpack_4trits_i8x4((p1 >> 8) & 0xFFu), sx4[xb + 5], acc);
        acc = __dp4a(unpack_4trits_i8x4((p1 >> 16) & 0xFFu), sx4[xb + 6], acc);
        acc = __dp4a(unpack_4trits_i8x4((p1 >> 24) & 0xFFu), sx4[xb + 7], acc);

        uint32_t p2 = v.z;
        acc = __dp4a(unpack_4trits_i8x4(p2 & 0xFFu), sx4[xb + 8], acc);
        acc = __dp4a(unpack_4trits_i8x4((p2 >> 8) & 0xFFu), sx4[xb + 9], acc);
        acc = __dp4a(unpack_4trits_i8x4((p2 >> 16) & 0xFFu), sx4[xb + 10], acc);
        acc = __dp4a(unpack_4trits_i8x4((p2 >> 24) & 0xFFu), sx4[xb + 11], acc);

        uint32_t p3 = v.w;
        acc = __dp4a(unpack_4trits_i8x4(p3 & 0xFFu), sx4[xb + 12], acc);
        acc = __dp4a(unpack_4trits_i8x4((p3 >> 8) & 0xFFu), sx4[xb + 13], acc);
        acc = __dp4a(unpack_4trits_i8x4((p3 >> 16) & 0xFFu), sx4[xb + 14], acc);
        acc = __dp4a(unpack_4trits_i8x4((p3 >> 24) & 0xFFu), sx4[xb + 15], acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[r] = (float)acc * combined_scale;
    }
}

// Q8_0_DP4A (W8A8): mesmos 34 bytes/bloco de 32 pesos do Q8_0, mas em planos
// separados (qs contiguos, depois escalas FP16) para leitura uint4 alinhada e
// __dp4a. Ativacao quantizada por bloco de 32 (escala propria por bloco).
// 1 warp = 1 linha (8 linhas por bloco), x_q8 em shared como uint4 (sem
// conflito de banco na leitura vetorizada), 4 __dp4a por uint4 de pesos.
__global__ void k_bw_q8_0_dp4a(
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_scales,
    float* __restrict__ y,
    int rows,
    int cols
) {
    __shared__ uint4 sx16[512];      // cols <= 8192 (8192 bytes int8)
    __shared__ float sx_scale[256];  // cols / 32 escalas
    int n16 = cols / 16;
    int n_blocks = cols / Q8_BLOCK_SIZE;
    const uint4* x16 = (const uint4*)x_q8_i32;
    for (int i = (int)threadIdx.x; i < n16; i += BLOCK_SIZE) {
        sx16[i] = x16[i];
    }
    for (int i = (int)threadIdx.x; i < n_blocks; i += BLOCK_SIZE) {
        sx_scale[i] = x_scales[i];
    }
    __syncthreads();

    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int r = (int)blockIdx.x * 8 + wid;
    if (r >= rows) return;

    const uint4* w4 = (const uint4*)(w + (size_t)r * (size_t)cols);
    const uint16_t* w_scales =
        (const uint16_t*)(w + (size_t)rows * (size_t)cols) + (size_t)r * n_blocks;
    float acc = 0.0f;
    for (int i = lane; i < n16; i += 32) {
        uint4 v = w4[i];
        uint4 xv = sx16[i];
        int s = 0;
        s = __dp4a((int32_t)v.x, (int32_t)xv.x, s);
        s = __dp4a((int32_t)v.y, (int32_t)xv.y, s);
        s = __dp4a((int32_t)v.z, (int32_t)xv.z, s);
        s = __dp4a((int32_t)v.w, (int32_t)xv.w, s);
        int b = i >> 1; // 16 pesos por uint4 = meio bloco de 32
        acc += (float)s * (half_bits_to_float(w_scales[b]) * sx_scale[b]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        y[r] = acc;
    }
}

// ============================================================================
// Prova 3: Supervisor Persistente + Ring-Buffer na VRAM (1 launch <<<1,256>>>)
// ============================================================================

__global__ void k_persistent_supervisor(
    GpuSupRing* ring,
    const float* __restrict__ query_vec,
    const float* __restrict__ doc_embeddings,
    const uint32_t* __restrict__ i2s_weights,
    const float* __restrict__ activation_x,
    int max_cycles,
    int* __restrict__ out_total_exec,
    int* __restrict__ out_i2s_done,
    int* __restrict__ out_vec_done,
    int* __restrict__ out_dec_done,
    int* __restrict__ out_halted,
    int* __restrict__ out_cycles,
    float* __restrict__ out_journal
) {
    __shared__ float smem[BLOCK_SIZE];
    __shared__ int smem_idx[BLOCK_SIZE];
    __shared__ int s_cmd_type;
    __shared__ float s_param0;
    __shared__ float s_param1;
    __shared__ int s_tail;
    __shared__ int s_done;

    int tid = (int)threadIdx.x;
    int total_exec = 0;
    int i2s_done = 0;
    int vec_done = 0;
    int dec_done = 0;
    int halted = 0;
    int cycles = 0;

    if (tid == 0) {
        for (int i = 0; i < SUP_JOURNAL_LEN; ++i) out_journal[i] = 0.0f;
    }
    __syncthreads();

    for (cycles = 0; cycles < max_cycles; ++cycles) {
        if (tid == 0) {
            int tail = ring->tail;
            int head = ring->head;
            if (tail == head) {
                s_cmd_type = CMD_NONE;
                s_done = 1;
            } else {
                int idx = tail % SUP_RING_CAPACITY;
                s_tail = idx;
                s_cmd_type = ring->slots[idx].cmd_type;
                s_param0 = ring->slots[idx].param0;
                s_param1 = ring->slots[idx].param1;
                s_done = 0;
                ring->slots[idx].status = 1;
            }
        }
        __syncthreads();

        if (s_done) break;

        if (s_cmd_type == CMD_I2S_DOT) {
            float val = dot_row_i2_s(i2s_weights, activation_x, SUP_I2S_LEN, s_param0, smem);
            if (tid == 0) {
                ring->slots[s_tail].result = val;
                ring->slots[s_tail].status = 2;
                if (total_exec < SUP_JOURNAL_LEN) out_journal[total_exec] = val;
                i2s_done++;
                total_exec++;
                ring->tail = (ring->tail + 1) % SUP_RING_CAPACITY;
                ring->total_completed++;
            }
            __syncthreads();
        } else if (s_cmd_type == CMD_VECTOR_SEARCH) {
            // Cada thread avalia 1 documento (SUP_NUM_DOCS == 256 == BLOCK_SIZE)
            float sim = -1e38f;
            int doc_id = tid;
            if (tid < SUP_NUM_DOCS) {
                float dot = 0.0f, nq = 0.0f, nd = 0.0f;
                int off = tid * SUP_VECTOR_DIM;
                for (int i = 0; i < SUP_VECTOR_DIM; ++i) {
                    float q = query_vec[i];
                    float v = doc_embeddings[off + i];
                    dot += q * v;
                    nq += q * q;
                    nd += v * v;
                }
                float denom = sqrtf(nq) * sqrtf(nd);
                sim = (denom > 1e-6f) ? (dot / denom) : 0.0f;
            }
            smem[tid] = sim;
            smem_idx[tid] = doc_id;
            __syncthreads();
            for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float os = smem[tid + stride];
                    int oi = smem_idx[tid + stride];
                    if (os > smem[tid] || (os == smem[tid] && oi < smem_idx[tid])) {
                        smem[tid] = os;
                        smem_idx[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                ring->slots[s_tail].result = smem[0];
                ring->slots[s_tail].aux_id = smem_idx[0];
                ring->slots[s_tail].status = 2;
                if (total_exec < SUP_JOURNAL_LEN) out_journal[total_exec] = smem[0];
                vec_done++;
                total_exec++;
                ring->tail = (ring->tail + 1) % SUP_RING_CAPACITY;
                ring->total_completed++;
            }
            __syncthreads();
        } else if (s_cmd_type == CMD_EMIT_DECISION) {
            if (tid == 0) {
                float v = s_param0 * 0.5f + s_param1;
                ring->slots[s_tail].result = v;
                ring->slots[s_tail].status = 2;
                if (total_exec < SUP_JOURNAL_LEN) out_journal[total_exec] = v;
                dec_done++;
                total_exec++;
                ring->tail = (ring->tail + 1) % SUP_RING_CAPACITY;
                ring->total_completed++;
            }
            __syncthreads();
        } else if (s_cmd_type == CMD_HALT) {
            if (tid == 0) {
                ring->slots[s_tail].result = 1.0f;
                ring->slots[s_tail].status = 2;
                ring->is_halted = 1;
                if (total_exec < SUP_JOURNAL_LEN) out_journal[total_exec] = 1.0f;
                total_exec++;
                ring->tail = (ring->tail + 1) % SUP_RING_CAPACITY;
                ring->total_completed++;
                halted = 1;
            }
            __syncthreads();
            break;
        } else {
            if (tid == 0) {
                ring->tail = (ring->tail + 1) % SUP_RING_CAPACITY;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        out_total_exec[0] = total_exec;
        out_i2s_done[0] = i2s_done;
        out_vec_done[0] = vec_done;
        out_dec_done[0] = dec_done;
        out_halted[0] = halted;
        out_cycles[0] = cycles + (halted ? 1 : 0);
    }
}

// ============================================================================
// API C Exportada
// ============================================================================

extern "C" {

int gpu_probe_device(GpuDeviceInfo* out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(GpuDeviceInfo));

    int dev_count = 0;
    cudaDeviceProp prop;
    int coop = 0;
    int b_bpsm = 0;
    int m_bpsm = 0;

    CUDA_CHECK(cudaGetDeviceCount(&dev_count), out_info->last_cuda_error, fail);
    if (dev_count <= 0) {
        out_info->last_cuda_error = (int)cudaErrorNoDevice;
        return -2;
    }

    memset(&prop, 0, sizeof(prop));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0), out_info->last_cuda_error, fail);
    strncpy(out_info->name, prop.name, 63);
    out_info->name[63] = '\0';
    out_info->cc_major = prop.major;
    out_info->cc_minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    out_info->vram_bytes = (unsigned long long)prop.totalGlobalMem;
    out_info->shared_mem_per_block = (int)prop.sharedMemPerBlock;

    CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0), out_info->last_cuda_error, fail);
    out_info->cooperative_launch_supported = coop;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b_bpsm, k_coop_barrier_bench, BLOCK_SIZE, 0),
               out_info->last_cuda_error, fail);
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&m_bpsm, k_persistent_megakernel, BLOCK_SIZE, 0),
               out_info->last_cuda_error, fail);
    out_info->barrier_max_blocks_per_sm = b_bpsm;
    out_info->mega_max_blocks_per_sm = m_bpsm;
    return 0;

fail:
    return -1;
}

int gpu_bench_coop_barrier(int num_barriers, int repeats, BarrierBenchResult* out) {
    if (!out || num_barriers <= 0 || repeats <= 0) return -1;
    memset(out, 0, sizeof(BarrierBenchResult));
    out->block_size = BLOCK_SIZE;
    out->num_barriers = num_barriers;
    out->repeats = repeats;

    GpuDeviceInfo info;
    if (gpu_probe_device(&info) != 0) {
        out->last_cuda_error = info.last_cuda_error;
        return -1;
    }
    if (info.cooperative_launch_supported == 0 || info.barrier_max_blocks_per_sm < 1) {
        out->last_cuda_error = (int)cudaErrorCooperativeLaunchTooLarge;
        return -2;
    }

    int max_coop_blocks = info.barrier_max_blocks_per_sm * info.sm_count;
    int num_blocks = info.sm_count * 2;
    if (num_blocks > max_coop_blocks) num_blocks = max_coop_blocks;
    if (num_blocks < 1) num_blocks = 1;
    out->num_blocks = num_blocks;

    unsigned int* d_block_cnt = NULL;
    unsigned int* d_pass_cnt = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    double* samples = (double*)calloc((size_t)repeats, sizeof(double));
    if (!samples) return -3;

    int rc = -1;
    int verified_passes = 0;
    unsigned int last_verified_blocks = 0u;
    double total_ms = 0.0;
    double sum = 0.0;
    int p99_idx = 0;

    CUDA_CHECK(cudaMalloc(&d_block_cnt, (size_t)num_blocks * sizeof(unsigned int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_pass_cnt, sizeof(unsigned int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_start), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out->last_cuda_error, cleanup);

    // Warmup (1 launch cooperativo)
    CUDA_CHECK(cudaMemset(d_block_cnt, 0, (size_t)num_blocks * sizeof(unsigned int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemset(d_pass_cnt, 0, sizeof(unsigned int)), out->last_cuda_error, cleanup);
    {
        int w_barriers = (num_barriers > 64) ? 64 : num_barriers;
        void* args[] = { &w_barriers, &d_block_cnt, &d_pass_cnt };
        dim3 grid((unsigned int)num_blocks);
        dim3 block(BLOCK_SIZE);
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k_coop_barrier_bench, grid, block, args, 0, 0),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaDeviceSynchronize(), out->last_cuda_error, cleanup);
    }

    for (int r = 0; r < repeats; ++r) {
        CUDA_CHECK(cudaMemset(d_block_cnt, 0, (size_t)num_blocks * sizeof(unsigned int)), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemset(d_pass_cnt, 0, sizeof(unsigned int)), out->last_cuda_error, cleanup);
        void* args[] = { &num_barriers, &d_block_cnt, &d_pass_cnt };
        dim3 grid((unsigned int)num_blocks);
        dim3 block(BLOCK_SIZE);
        CUDA_CHECK(cudaEventRecord(ev_start, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k_coop_barrier_bench, grid, block, args, 0, 0),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventRecord(ev_stop, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventSynchronize(ev_stop), out->last_cuda_error, cleanup);

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), out->last_cuda_error, cleanup);
        total_ms += (double)ms;
        samples[r] = ((double)ms * 1000.0) / (double)num_barriers;

        unsigned int pass_val = 0u;
        CUDA_CHECK(cudaMemcpy(&pass_val, d_pass_cnt, sizeof(unsigned int), cudaMemcpyDeviceToHost),
                   out->last_cuda_error, cleanup);
        last_verified_blocks = pass_val;
        if (pass_val == (unsigned int)num_blocks) {
            verified_passes++;
        }
    }

    qsort(samples, (size_t)repeats, sizeof(double), cmp_double);
    sum = 0.0;
    for (int r = 0; r < repeats; ++r) sum += samples[r];
    p99_idx = (int)(0.99 * (double)repeats);
    if (p99_idx >= repeats) p99_idx = repeats - 1;

    out->avg_us_per_barrier = sum / (double)repeats;
    out->min_us_per_barrier = samples[0];
    out->p99_us_per_barrier = samples[p99_idx];
    out->max_us_per_barrier = samples[repeats - 1];
    out->total_gpu_ms = total_ms;
    out->verified_passes = verified_passes;
    out->verified_blocks = (int)last_verified_blocks;
    out->ok = (verified_passes == repeats) ? 1 : 0;
    rc = out->ok ? 0 : -4;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (d_block_cnt) cudaFree(d_block_cnt);
    if (d_pass_cnt) cudaFree(d_pass_cnt);
    free(samples);
    return rc;
}

int gpu_run_persistent_megakernel(
    int mode,
    int steps,
    int start_token,
    const float* embd,
    const float* rms_w,
    const float* out_norm_w,
    const void* w_gate,
    const void* w_up,
    const void* w_down,
    const void* w_lm,
    const float* tensor_scales,
    int* out_tokens,
    float* out_last_logits,
    MegaRunResult* out
) {
    if (!out || !embd || !rms_w || !out_norm_w || !w_gate || !w_up || !w_down || !w_lm ||
        !tensor_scales || !out_tokens || !out_last_logits) return -1;
    if (mode < MODE_FP32 || mode > MODE_I2_S_DP4A || steps <= 0) return -1;

    memset(out, 0, sizeof(MegaRunResult));
    out->mode = mode;
    out->steps = steps;
    out->block_size = BLOCK_SIZE;

    GpuDeviceInfo info;
    if (gpu_probe_device(&info) != 0) {
        out->last_cuda_error = info.last_cuda_error;
        return -1;
    }
    if (info.cooperative_launch_supported == 0 || info.mega_max_blocks_per_sm < 1) {
        out->last_cuda_error = (int)cudaErrorCooperativeLaunchTooLarge;
        return -2;
    }

    int max_coop_blocks = info.mega_max_blocks_per_sm * info.sm_count;
    int num_blocks = max_coop_blocks;
    if (num_blocks > MEGA_HIDDEN) num_blocks = MEGA_HIDDEN;
    if (num_blocks < 1) num_blocks = 1;
    out->num_blocks = num_blocks;

    size_t embd_bytes = (size_t)MEGA_VOCAB * MEGA_DIM * sizeof(float);
    size_t rms_bytes = (size_t)MEGA_LAYERS * MEGA_DIM * sizeof(float);
    size_t out_norm_bytes = (size_t)MEGA_DIM * sizeof(float);
    size_t gate_bytes = (size_t)MEGA_LAYERS * matrix_bytes(mode, MEGA_HIDDEN, MEGA_DIM);
    size_t down_bytes = (size_t)MEGA_LAYERS * matrix_bytes(mode, MEGA_DIM, MEGA_HIDDEN);
    size_t lm_bytes = matrix_bytes(mode, MEGA_VOCAB, MEGA_DIM);
    size_t scales_bytes = (size_t)(MEGA_LAYERS * 3 + 1) * sizeof(float);

    float *d_embd = NULL, *d_rms = NULL, *d_out_norm = NULL, *d_scales = NULL;
    void *d_gate = NULL, *d_up = NULL, *d_down = NULL, *d_lm = NULL;
    float *d_act_x = NULL, *d_act_norm = NULL, *d_act_h = NULL, *d_logits = NULL, *d_scratch = NULL;
    int8_t *d_act_q8 = NULL;
    float *d_act_q8_scale = NULL;
    int *d_cur_tok = NULL, *d_hist = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    int rc = -1;
    int bad = 0;

    CUDA_CHECK(cudaMalloc(&d_embd, embd_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rms, rms_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_out_norm, out_norm_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_scales, scales_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_gate, gate_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_up, gate_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_down, down_bytes), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_lm, lm_bytes), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaMalloc(&d_act_x, (size_t)MEGA_DIM * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_act_norm, (size_t)MEGA_DIM * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_act_h, (size_t)MEGA_HIDDEN * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_act_q8, (size_t)((MEGA_HIDDEN > MEGA_DIM) ? MEGA_HIDDEN : MEGA_DIM) * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_act_q8_scale, sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)MEGA_VOCAB * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_scratch, sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_cur_tok, sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_hist, (size_t)steps * sizeof(int)), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaMemcpy(d_embd, embd, embd_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rms, rms_w, rms_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_out_norm, out_norm_w, out_norm_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_scales, tensor_scales, scales_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_gate, w_gate, gate_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_up, w_up, gate_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_down, w_down, down_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_lm, w_lm, lm_bytes, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaEventCreate(&ev_start), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out->last_cuda_error, cleanup);

    // 1 UNICO launch cooperativo para todos os steps e todas as camadas
    {
        void* args[] = {
            &mode, &steps, &start_token,
            &d_embd, &d_rms, &d_out_norm,
            &d_gate, &d_up, &d_down, &d_lm,
            &d_scales,
            &d_act_x, &d_act_norm, &d_act_h,
            &d_act_q8, &d_act_q8_scale,
            &d_logits,
            &d_scratch, &d_cur_tok, &d_hist
        };
        dim3 grid((unsigned int)num_blocks);
        dim3 block(BLOCK_SIZE);
        CUDA_CHECK(cudaEventRecord(ev_start, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k_persistent_megakernel, grid, block, args, 0, 0),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventRecord(ev_stop, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventSynchronize(ev_stop), out->last_cuda_error, cleanup);
    }

    {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), out->last_cuda_error, cleanup);
        out->gpu_ms = (double)ms;
        out->tok_per_sec = (ms > 0.0f) ? ((double)steps * 1000.0 / (double)ms) : 0.0;
    }

    CUDA_CHECK(cudaMemcpy(out_tokens, d_hist, (size_t)steps * sizeof(int), cudaMemcpyDeviceToHost),
               out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(out_last_logits, d_logits, (size_t)MEGA_VOCAB * sizeof(float), cudaMemcpyDeviceToHost),
               out->last_cuda_error, cleanup);

    bad = 0;
    for (int i = 0; i < MEGA_VOCAB; ++i) {
        if (!isfinite(out_last_logits[i])) bad++;
    }
    out->nan_or_inf_count = bad;
    out->launch_count = 1;
    out->ok = (bad == 0) ? 1 : 0;
    rc = out->ok ? 0 : -5;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (d_embd) cudaFree(d_embd);
    if (d_rms) cudaFree(d_rms);
    if (d_out_norm) cudaFree(d_out_norm);
    if (d_scales) cudaFree(d_scales);
    if (d_gate) cudaFree(d_gate);
    if (d_up) cudaFree(d_up);
    if (d_down) cudaFree(d_down);
    if (d_lm) cudaFree(d_lm);
    if (d_act_x) cudaFree(d_act_x);
    if (d_act_norm) cudaFree(d_act_norm);
    if (d_act_h) cudaFree(d_act_h);
    if (d_act_q8) cudaFree(d_act_q8);
    if (d_act_q8_scale) cudaFree(d_act_q8_scale);
    if (d_logits) cudaFree(d_logits);
    if (d_scratch) cudaFree(d_scratch);
    if (d_cur_tok) cudaFree(d_cur_tok);
    if (d_hist) cudaFree(d_hist);
    return rc;
}

static uint64_t bw_rng(uint64_t* s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static double calc_cosine(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        double va = (double)a[i];
        double vb = (double)b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    double denom = sqrt(na) * sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

int gpu_bench_bitwidths(int repeats, BitwidthEntry* out_entries) {
    if (!out_entries || repeats <= 0) return -1;
    const int rows = 8192;
    const int cols = 8192;
    const size_t n_weights = (size_t)rows * (size_t)cols;

    uint64_t seed = 0xBEEF12345678ULL;
    float* h_x = (float*)malloc((size_t)cols * sizeof(float));
    int8_t* h_x_q8 = (int8_t*)malloc((size_t)cols * sizeof(int8_t));
    float* h_ref_y = (float*)malloc((size_t)rows * sizeof(float));
    float* h_cur_y = (float*)malloc((size_t)rows * sizeof(float));
    float* h_fp32 = (float*)malloc(n_weights * sizeof(float));
    uint16_t* h_fp16 = (uint16_t*)malloc(n_weights * sizeof(uint16_t));
    size_t q8_bytes = (size_t)rows * (size_t)(cols / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES;
    uint8_t* h_q8 = (uint8_t*)malloc(q8_bytes);
    uint8_t* h_q8_soa = (uint8_t*)malloc(q8_bytes);
    int8_t* h_x_q8b = (int8_t*)malloc((size_t)cols * sizeof(int8_t));
    float* h_x_scales = (float*)malloc((size_t)(cols / Q8_BLOCK_SIZE) * sizeof(float));
    size_t i2s_uints = n_weights / 16;
    uint32_t* h_i2s = (uint32_t*)calloc(i2s_uints, sizeof(uint32_t));
    double* samples = (double*)calloc((size_t)repeats, sizeof(double));

    const float i2s_scale = 0.6666667f;
    float x_amax = 0.0f;
    float x_q8_scale = 0.0f;
    float x_inv_s = 0.0f;
    float* d_x = NULL;
    int8_t* d_x_q8 = NULL;
    int8_t* d_x_q8b = NULL;
    float* d_x_scales = NULL;
    float* d_y = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    int rc = -1;

    memset(out_entries, 0, BW_NUM_FMTS * sizeof(BitwidthEntry));
    if (!h_x || !h_x_q8 || !h_ref_y || !h_cur_y || !h_fp32 || !h_fp16 || !h_q8 || !h_q8_soa || !h_x_q8b || !h_x_scales || !h_i2s || !samples) goto cleanup;

    for (int i = 0; i < cols; ++i) {
        float vx = ((float)(bw_rng(&seed) & 0xFFFFu) / 32768.0f) - 1.0f;
        h_x[i] = vx;
        float av = fabsf(vx);
        if (av > x_amax) x_amax = av;
    }
    x_q8_scale = (x_amax > 0.0f) ? (x_amax / 127.0f) : 0.0f;
    x_inv_s = (x_q8_scale > 0.0f) ? (1.0f / x_q8_scale) : 0.0f;
    for (int i = 0; i < cols; ++i) {
        h_x_q8[i] = quant_i8_sym_round(h_x[i] * x_inv_s);
    }
    for (size_t i = 0; i < n_weights; ++i) {
        float v = ((float)(bw_rng(&seed) & 0xFFFFu) / 32768.0f) - 1.0f;
        h_fp32[i] = v;
        h_fp16[i] = float_to_half_bits_host(v);
    }
    // Quantizacao Q8_0
    for (int r = 0; r < rows; ++r) {
        size_t r_off = (size_t)r * (size_t)cols;
        size_t b_row = (size_t)r * (size_t)(cols / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES;
        for (int b = 0; b < cols / Q8_BLOCK_SIZE; ++b) {
            const float* src = h_fp32 + r_off + (size_t)b * Q8_BLOCK_SIZE;
            float amax = 0.0f;
            for (int j = 0; j < Q8_BLOCK_SIZE; ++j) {
                float av = fabsf(src[j]);
                if (av > amax) amax = av;
            }
            float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            uint16_t d_bits = float_to_half_bits_host(d);
            float d_eff = half_bits_to_float(d_bits);
            uint8_t* dst = h_q8 + b_row + (size_t)b * Q8_BLOCK_BYTES;
            dst[0] = (uint8_t)(d_bits & 0xFFu);
            dst[1] = (uint8_t)(d_bits >> 8);
            float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            for (int j = 0; j < Q8_BLOCK_SIZE; ++j) {
                int q = (int)lrintf(src[j] * inv_d);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dst[2 + j] = (uint8_t)(int8_t)q;
            }
        }
    }
    // Q8_0_DP4A: mesmos blocos em planos separados (qs, depois escalas FP16)
    for (int r = 0; r < rows; ++r) {
        size_t b_row = (size_t)r * (size_t)(cols / Q8_BLOCK_SIZE) * Q8_BLOCK_BYTES;
        uint8_t* qs_dst = h_q8_soa + (size_t)r * (size_t)cols;
        uint8_t* sc_dst = h_q8_soa + (size_t)rows * (size_t)cols
            + (size_t)r * (size_t)(cols / Q8_BLOCK_SIZE) * 2;
        for (int b = 0; b < cols / Q8_BLOCK_SIZE; ++b) {
            const uint8_t* blk = h_q8 + b_row + (size_t)b * Q8_BLOCK_BYTES;
            memcpy(qs_dst + (size_t)b * Q8_BLOCK_SIZE, blk + 2, Q8_BLOCK_SIZE);
            sc_dst[b * 2] = blk[0];
            sc_dst[b * 2 + 1] = blk[1];
        }
    }
    // Ativacao quantizada por bloco de 32 para o Q8_0_DP4A (W8A8)
    for (int b = 0; b < cols / Q8_BLOCK_SIZE; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < Q8_BLOCK_SIZE; ++j) {
            float av = fabsf(h_x[b * Q8_BLOCK_SIZE + j]);
            if (av > amax) amax = av;
        }
        float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        h_x_scales[b] = d;
        float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < Q8_BLOCK_SIZE; ++j) {
            h_x_q8b[b * Q8_BLOCK_SIZE + j] =
                quant_i8_sym_round(h_x[b * Q8_BLOCK_SIZE + j] * inv_d);
        }
    }
    // Quantizacao ternaria I2_S com limiar 0.333f
    for (size_t i = 0; i < n_weights; ++i) {
        float v = h_fp32[i];
        uint32_t code = (v > 0.333f) ? 1u : ((v < -0.333f) ? 2u : 0u);
        h_i2s[i / 16] |= (code << ((i % 16) * 2));
    }

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)cols * sizeof(float)), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_x_q8, (size_t)cols * sizeof(int8_t)), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * sizeof(float)), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_x, h_x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_x_q8, h_x_q8, (size_t)cols * sizeof(int8_t), cudaMemcpyHostToDevice), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_x_q8b, (size_t)cols * sizeof(int8_t)), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_x_scales, (size_t)(cols / Q8_BLOCK_SIZE) * sizeof(float)), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_x_q8b, h_x_q8b, (size_t)cols * sizeof(int8_t), cudaMemcpyHostToDevice), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_x_scales, h_x_scales, (size_t)(cols / Q8_BLOCK_SIZE) * sizeof(float), cudaMemcpyHostToDevice), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_start), out_entries[0].last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out_entries[0].last_cuda_error, cleanup);

    for (int fmt = 0; fmt < BW_NUM_FMTS; ++fmt) {
        BitwidthEntry* e = &out_entries[fmt];
        memset(e, 0, sizeof(BitwidthEntry));
        e->format = fmt;
        e->rows = rows;
        e->cols = cols;
        e->repeats = repeats;

        const void* h_src = NULL;
        size_t bpb = 0;
        int n_bufs = 2;
        if (fmt == BW_FP32) { h_src = h_fp32; bpb = n_weights * 4; n_bufs = 2; }
        else if (fmt == BW_FP16) { h_src = h_fp16; bpb = n_weights * 2; n_bufs = 3; }
        else if (fmt == BW_Q8_0) { h_src = h_q8; bpb = q8_bytes; n_bufs = 4; }
        else if (fmt == BW_Q8_0_DP4A) { h_src = h_q8_soa; bpb = q8_bytes; n_bufs = 4; }
        else { h_src = h_i2s; bpb = i2s_uints * 4; n_bufs = 16; }

        e->num_buffers = n_bufs;
        e->bytes_per_buffer = (unsigned long long)bpb;
        e->pool_bytes = (unsigned long long)bpb * (unsigned long long)n_bufs;

        void* d_bufs[16] = {0};
        double sum = 0.0;
        int p99_idx = 0;
        double sec = 0.0;
        for (int bi = 0; bi < n_bufs; ++bi) {
            CUDA_CHECK(cudaMalloc(&d_bufs[bi], bpb), e->last_cuda_error, fmt_cleanup);
            CUDA_CHECK(cudaMemcpy(d_bufs[bi], h_src, bpb, cudaMemcpyHostToDevice), e->last_cuda_error, fmt_cleanup);
        }

        // Warmup
        if (fmt == BW_FP32) k_bw_fp32<<<rows, BLOCK_SIZE>>>((const float*)d_bufs[0], d_x, d_y, rows, cols);
        else if (fmt == BW_FP16) k_bw_fp16<<<rows, BLOCK_SIZE>>>((const uint16_t*)d_bufs[0], d_x, d_y, rows, cols);
        else if (fmt == BW_Q8_0) k_bw_q8_0<<<rows, BLOCK_SIZE>>>((const uint8_t*)d_bufs[0], d_x, d_y, rows, cols);
        else if (fmt == BW_I2_S) k_bw_i2_s<<<rows, BLOCK_SIZE>>>((const uint32_t*)d_bufs[0], d_x, d_y, rows, cols, i2s_scale);
        else if (fmt == BW_Q8_0_DP4A) k_bw_q8_0_dp4a<<<rows / 8, BLOCK_SIZE>>>((const uint8_t*)d_bufs[0], (const int32_t*)d_x_q8b, d_x_scales, d_y, rows, cols);
        else k_bw_i2_s_dp4a<<<rows / 8, BLOCK_SIZE>>>((const uint32_t*)d_bufs[0], (const int32_t*)d_x_q8, i2s_scale * x_q8_scale, d_y, rows, cols);
        CUDA_CHECK(cudaGetLastError(), e->last_cuda_error, fmt_cleanup);
        CUDA_CHECK(cudaDeviceSynchronize(), e->last_cuda_error, fmt_cleanup);

        // Capturar referencia/cosseno do buffer 0 e contar NaN/Inf
        CUDA_CHECK(cudaMemcpy(h_cur_y, d_y, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost), e->last_cuda_error, fmt_cleanup);
        e->nan_or_inf_count = 0;
        for (int yi = 0; yi < rows; ++yi) {
            if (!isfinite(h_cur_y[yi])) e->nan_or_inf_count++;
        }
        if (fmt == BW_FP32) {
            memcpy(h_ref_y, h_cur_y, (size_t)rows * sizeof(float));
            e->cosine_vs_fp32 = 1.0;
        } else {
            e->cosine_vs_fp32 = calc_cosine(h_ref_y, h_cur_y, rows);
        }

        // Medicoes ciclicas (pool >= 256 MB, evita L2 cache)
        for (int r = 0; r < repeats; ++r) {
            int bi = r % n_bufs;
            CUDA_CHECK(cudaEventRecord(ev_start, 0), e->last_cuda_error, fmt_cleanup);
            if (fmt == BW_FP32) k_bw_fp32<<<rows, BLOCK_SIZE>>>((const float*)d_bufs[bi], d_x, d_y, rows, cols);
            else if (fmt == BW_FP16) k_bw_fp16<<<rows, BLOCK_SIZE>>>((const uint16_t*)d_bufs[bi], d_x, d_y, rows, cols);
            else if (fmt == BW_Q8_0) k_bw_q8_0<<<rows, BLOCK_SIZE>>>((const uint8_t*)d_bufs[bi], d_x, d_y, rows, cols);
            else if (fmt == BW_I2_S) k_bw_i2_s<<<rows, BLOCK_SIZE>>>((const uint32_t*)d_bufs[bi], d_x, d_y, rows, cols, i2s_scale);
            else if (fmt == BW_Q8_0_DP4A) k_bw_q8_0_dp4a<<<rows / 8, BLOCK_SIZE>>>((const uint8_t*)d_bufs[bi], (const int32_t*)d_x_q8b, d_x_scales, d_y, rows, cols);
            else k_bw_i2_s_dp4a<<<rows / 8, BLOCK_SIZE>>>((const uint32_t*)d_bufs[bi], (const int32_t*)d_x_q8, i2s_scale * x_q8_scale, d_y, rows, cols);
            CUDA_CHECK(cudaEventRecord(ev_stop, 0), e->last_cuda_error, fmt_cleanup);
            CUDA_CHECK(cudaEventSynchronize(ev_stop), e->last_cuda_error, fmt_cleanup);
            CUDA_CHECK(cudaGetLastError(), e->last_cuda_error, fmt_cleanup);
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), e->last_cuda_error, fmt_cleanup);
            samples[r] = (double)ms * 1000.0;
        }

        qsort(samples, (size_t)repeats, sizeof(double), cmp_double);
        sum = 0.0;
        for (int r = 0; r < repeats; ++r) sum += samples[r];
        p99_idx = (int)(0.99 * (double)repeats);
        if (p99_idx >= repeats) p99_idx = repeats - 1;
        e->avg_us = sum / (double)repeats;
        e->p99_us = samples[p99_idx];
        e->max_us = samples[repeats - 1];
        sec = e->avg_us * 1e-6;
        if (sec > 0.0) {
            e->gb_per_s = ((double)bpb / 1e9) / sec;
            e->gw_per_s = ((double)n_weights / 1e9) / sec;
        }
        e->ok = (e->nan_or_inf_count == 0) ? 1 : 0;

    fmt_cleanup:
        for (int bi = 0; bi < n_bufs; ++bi) {
            if (d_bufs[bi]) cudaFree(d_bufs[bi]);
        }
        if (!e->ok) goto cleanup;
    }

    rc = 0;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (d_x) cudaFree(d_x);
    if (d_x_q8) cudaFree(d_x_q8);
    if (d_x_q8b) cudaFree(d_x_q8b);
    if (d_x_scales) cudaFree(d_x_scales);
    if (d_y) cudaFree(d_y);
    free(h_x);
    free(h_x_q8);
    free(h_ref_y);
    free(h_cur_y);
    free(h_fp32);
    free(h_fp16);
    free(h_q8);
    free(h_q8_soa);
    free(h_x_q8b);
    free(h_x_scales);
    free(h_i2s);
    free(samples);
    return rc;
}

int gpu_run_persistent_supervisor(
    const float* query_vec,
    const float* doc_embeddings,
    const uint32_t* i2s_weights,
    const float* activation_x,
    const int* cmd_types,
    const float* cmd_param0,
    const float* cmd_param1,
    int num_cmds,
    SupervisorResult* out
) {
    if (!out || !query_vec || !doc_embeddings || !i2s_weights || !activation_x ||
        !cmd_types || !cmd_param0 || !cmd_param1 || num_cmds <= 0 || num_cmds >= SUP_RING_CAPACITY) {
        return -1;
    }
    memset(out, 0, sizeof(SupervisorResult));

    GpuSupRing h_ring;
    memset(&h_ring, 0, sizeof(h_ring));
    h_ring.head = num_cmds;
    h_ring.tail = 0;
    for (int i = 0; i < num_cmds; ++i) {
        h_ring.slots[i].cmd_id = i;
        h_ring.slots[i].cmd_type = cmd_types[i];
        h_ring.slots[i].status = 0;
        h_ring.slots[i].param0 = cmd_param0[i];
        h_ring.slots[i].param1 = cmd_param1[i];
    }

    GpuSupRing* d_ring = NULL;
    float *d_q = NULL, *d_docs = NULL, *d_act = NULL, *d_journal = NULL;
    uint32_t* d_i2s = NULL;
    int *d_tot = NULL, *d_i2s_n = NULL, *d_vec_n = NULL, *d_dec_n = NULL, *d_halt = NULL, *d_cyc = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    int rc = -1;

    CUDA_CHECK(cudaMalloc(&d_ring, sizeof(GpuSupRing)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)SUP_VECTOR_DIM * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_docs, (size_t)SUP_NUM_DOCS * SUP_VECTOR_DIM * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_i2s, (size_t)(SUP_I2S_LEN / 16) * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_act, (size_t)SUP_I2S_LEN * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_journal, (size_t)SUP_JOURNAL_LEN * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_tot, sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_i2s_n, sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_vec_n, sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dec_n, sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_halt, sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(int)), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaMemcpy(d_ring, &h_ring, sizeof(GpuSupRing), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_q, query_vec, (size_t)SUP_VECTOR_DIM * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_docs, doc_embeddings, (size_t)SUP_NUM_DOCS * SUP_VECTOR_DIM * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_i2s, i2s_weights, (size_t)(SUP_I2S_LEN / 16) * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_act, activation_x, (size_t)SUP_I2S_LEN * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaEventCreate(&ev_start), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaEventRecord(ev_start, 0), out->last_cuda_error, cleanup);
    k_persistent_supervisor<<<1, BLOCK_SIZE>>>(
        d_ring, d_q, d_docs, d_i2s, d_act, 1024,
        d_tot, d_i2s_n, d_vec_n, d_dec_n, d_halt, d_cyc, d_journal
    );
    CUDA_CHECK(cudaGetLastError(), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventRecord(ev_stop, 0), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventSynchronize(ev_stop), out->last_cuda_error, cleanup);

    {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), out->last_cuda_error, cleanup);
        out->gpu_ms = (double)ms;
    }

    CUDA_CHECK(cudaMemcpy(&out->total_commands_exec, d_tot, sizeof(int), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(&out->i2s_done, d_i2s_n, sizeof(int), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(&out->vec_searches_done, d_vec_n, sizeof(int), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(&out->decisions_done, d_dec_n, sizeof(int), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(&out->halted_cleanly, d_halt, sizeof(int), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(&out->cycles_used, d_cyc, sizeof(int), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(out->journal, d_journal, (size_t)SUP_JOURNAL_LEN * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);

    out->launch_count = 1;
    out->ok = (out->halted_cleanly == 1 && out->total_commands_exec == num_cmds) ? 1 : 0;
    rc = out->ok ? 0 : -4;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (d_ring) cudaFree(d_ring);
    if (d_q) cudaFree(d_q);
    if (d_docs) cudaFree(d_docs);
    if (d_i2s) cudaFree(d_i2s);
    if (d_act) cudaFree(d_act);
    if (d_journal) cudaFree(d_journal);
    if (d_tot) cudaFree(d_tot);
    if (d_i2s_n) cudaFree(d_i2s_n);
    if (d_vec_n) cudaFree(d_vec_n);
    if (d_dec_n) cudaFree(d_dec_n);
    if (d_halt) cudaFree(d_halt);
    if (d_cyc) cudaFree(d_cyc);
    return rc;
}

} // extern "C"
