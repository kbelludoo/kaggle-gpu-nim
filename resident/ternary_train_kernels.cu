// ============================================================================
// ternary_train_kernels.cu — Treino e Inferencia Nascendo em 1,5-bit Ternario
// (I2_S, -1/0/+1) 100% Residentes na GPU (Zero Pesos Float, Zero Adam FP32).
//
// Contratos P0:
//   - Pesos existem SOMENTE como trits I2_S (2 bits/peso):
//       w_row (forward __dp4a) e w_col (backward __dp4a sem transpor).
//   - Escala por linha em FP16 (row_scale_f16) e bias sao os unicos floats
//     por camada, declarados separadamente dos pesos.
//   - Atualizacao discreta no device (zero momentos FP32):
//       Variante A (0): trit 2b + acumulador int8 (10 bits/peso logico)
//       Variante B (1): trit 2b + acumulador int4 ( 6 bits/peso logico)
//       Variante C (2): trit 2b + virada estocastica (2 bits/peso logico)
//   - 1 unico cudaLaunchCooperativeKernel para todos os N steps.
//   - 100% dos retornos cudaError_t verificados e propagados (fail-closed).
// ============================================================================

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace cg = cooperative_groups;

// Dimensões parametrizáveis por -D (preset --ternary-scale compila a
// mesma rede bem maior); sem define, o padrão histórico não muda.
#ifndef T_IN
#define T_IN       128
#endif
#ifndef T_H1
#define T_H1       256
#endif
#ifndef T_H2
#define T_H2       256
#endif
#ifndef T_OUT
#define T_OUT      16
#endif

#define T_W1       (T_H1 * T_IN)
#define T_W2       (T_H2 * T_H1)
#define T_W3       (T_OUT * T_H2)
#define T_TOTAL_W  (T_W1 + T_W2 + T_W3)
#define T_TOTAL_R  (T_H1 + T_H2 + T_OUT)

#define T_W1_U     (T_W1 / 16)
#define T_W2_U     (T_W2 / 16)
#define T_W3_U     (T_W3 / 16)
#define T_TOTAL_U  (T_W1_U + T_W2_U + T_W3_U)

#define T_W2_COL_U (T_H1 * (T_H2 / 16))
#define T_W3_COL_U (T_H2 * (T_OUT / 16))

#define T_MAX_BATCH  64
#define T_BLOCK_SIZE 256

#define VARIANT_INT8  0
#define VARIANT_INT4  1
#define VARIANT_STOCH 2

#define T_GAIN_A   10
#define T_TH_A     56
#define T_GAIN_B   2
#define T_TH_B     6
#define T_PGAIN_C  0.010f
#define T_RNG_SEED 0x158B17Eu

#define CUDA_CHECK(expr, err_field, cleanup_label)                             \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "[ternary_train] CUDA erro %d (%s) em %s:%d: %s\n",\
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
    int cooperative_launch_supported;
    int train_max_blocks_per_sm;
    int last_cuda_error;
    int pad1;
} TDeviceInfo;

typedef struct {
    int ok;
    int variant;
    int steps;
    int batch_size;
    int num_blocks;
    int block_size;
    int launch_count;
    int nan_or_inf_count;
    unsigned long long trit_flips_total;
    double initial_loss;
    double final_loss;
    double gpu_ms;
    double steps_per_sec;
    double samples_per_sec;
    int last_cuda_error;
    int pad0;
    // Memória livre do device medida (cudaMemGetInfo) antes e depois
    // de todas as alocações do treino; delta = custo real na VRAM.
    unsigned long long mem_free_before_alloc;
    unsigned long long mem_free_after_alloc;
} TTrainResult;

typedef struct {
    int ok;
    int n_samples;
    int repeats;
    int nan_or_inf_count;
    double loss;
    double accuracy;
    double avg_us;
    double p99_us;
    double max_us;
    double inferences_per_sec;
    int last_cuda_error;
    int pad0;
} TEvalResult;

typedef struct {
    int ok;
    int rows;
    int cols;
    int repeats;
    unsigned long long pool_bytes;
    double avg_us;
    double p99_us;
    double max_us;
    double gb_per_s;
    double gw_per_s;
    int nan_or_inf_count;
    int last_cuda_error;
} TStreamResult;

} // extern "C"

// ============================================================================
// Helpers Deterministicos (IEEE FP16, Bit-Tricks, Quantizacao Int8/Int4, RNG)
// ============================================================================

__host__ __device__ __forceinline__ float round_half_away(float v) {
    return (v >= 0.0f) ? floorf(v + 0.5f) : ceilf(v - 0.5f);
}

__host__ __device__ __forceinline__ int8_t quant_i8_sym(float v) {
    int q = (int)round_half_away(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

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

__host__ __device__ __forceinline__ uint16_t float_to_half_bits(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t hm = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (hm & 1u))) hm++;
        return (uint16_t)(sign | hm);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x0400u) {
            hm = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | hm);
}

__device__ __forceinline__ int32_t unpack_4trits_i8x4(uint32_t b) {
    uint32_t pos = ((b & 0x55u) * 0x00041041u) & 0x01010101u;
    uint32_t neg = (((b >> 1) & 0x55u) * 0x00041041u) & 0x01010101u;
    uint32_t clean_pos = pos & (~neg);
    uint32_t clean_neg = neg & (~pos);
    return (int32_t)(clean_pos | (clean_neg * 0xFFu));
}

__host__ __device__ __forceinline__ int decode_trit(uint32_t word, int lane) {
    uint32_t c = (word >> (lane * 2)) & 3u;
    return (c == 1u) ? 1 : ((c == 2u) ? -1 : 0);
}

__host__ __device__ __forceinline__ uint32_t encode_trit(int t) {
    return (t > 0) ? 1u : ((t < 0) ? 2u : 0u);
}

__host__ __device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__host__ __device__ __forceinline__ int get_int4(const uint8_t* packed, int idx) {
    uint8_t byte_v = packed[idx >> 1];
    uint32_t nib = (idx & 1) ? (byte_v >> 4) : (byte_v & 0x0Fu);
    return (nib & 8u) ? ((int)nib - 16) : (int)nib;
}

__host__ __device__ __forceinline__ uint8_t pack_int4_pair(int lo, int hi) {
    return (uint8_t)(((uint32_t)lo & 0x0Fu) | (((uint32_t)hi & 0x0Fu) << 4));
}

__device__ __forceinline__ int32_t dp4a_i2s_row(const uint32_t* __restrict__ w_u, const int32_t* __restrict__ x_i32, int cols) {
    int n_u = cols / 16;
    int32_t acc = 0;
    for (int u = 0; u < n_u; ++u) {
        uint32_t p = w_u[u];
        int xb = u * 4;
        acc = __dp4a(unpack_4trits_i8x4(p & 0xFFu), x_i32[xb + 0], acc);
        acc = __dp4a(unpack_4trits_i8x4((p >> 8) & 0xFFu), x_i32[xb + 1], acc);
        acc = __dp4a(unpack_4trits_i8x4((p >> 16) & 0xFFu), x_i32[xb + 2], acc);
        acc = __dp4a(unpack_4trits_i8x4((p >> 24) & 0xFFu), x_i32[xb + 3], acc);
    }
    return acc;
}

__device__ __forceinline__ int32_t dp4a_batch64(const int32_t* __restrict__ a_i32, const int32_t* __restrict__ b_i32, int batch_i32) {
    int32_t acc = 0;
    #pragma unroll 4
    for (int k = 0; k < batch_i32; ++k) {
        acc = __dp4a(a_i32[k], b_i32[k], acc);
    }
    return acc;
}

__device__ __forceinline__ double block_reduce_sum_f64(double val, double* smem_d) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    if (lane == 0) smem_d[wid] = val;
    __syncthreads();
    if (wid == 0) {
        double wv = (lane < 8) ? smem_d[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) wv += __shfl_down_sync(0xFFFFFFFFu, wv, off);
        if (lane == 0) smem_d[0] = wv;
    }
    __syncthreads();
    double res = smem_d[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int32_t block_reduce_max_i32(int32_t val, int32_t* smem_i) {
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int32_t o = __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (o > val) val = o;
    }
    if (lane == 0) smem_i[wid] = val;
    __syncthreads();
    if (wid == 0) {
        int32_t wv = (lane < 8) ? smem_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            int32_t o = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            if (o > wv) wv = o;
        }
        if (lane == 0) smem_i[0] = wv;
    }
    __syncthreads();
    int32_t res = smem_i[0];
    __syncthreads();
    return res;
}

static int cmp_double(const void* a, const void* b) {
    double da = *(const double*)a;
    double db = *(const double*)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

// ============================================================================
// Helper: reconstrucao deterministica de W_col a partir de W_row (1 thread/word)
// ============================================================================

__device__ __forceinline__ void rebuild_wcol_word(
    const uint32_t* __restrict__ w_row,
    uint32_t* __restrict__ w_col,
    int rows,
    int cols,
    int col_u_idx
) {
    int col_words_per_col = rows / 16;
    int i = col_u_idx / col_words_per_col;
    int r_word = col_u_idx - i * col_words_per_col;
    int r_base = r_word * 16;
    int row_u = cols / 16;
    uint32_t out_w = 0u;
    int word_in_row = i >> 4;
    int lane_in_row = i & 15;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int r = r_base + k;
        uint32_t rw = w_row[r * row_u + word_in_row];
        uint32_t code = (rw >> (lane_in_row * 2)) & 3u;
        out_w |= (code << (k * 2));
    }
    w_col[col_u_idx] = out_w;
}

// ============================================================================
// Helper: atualizacao discreta de 1 word I2_S (16 pesos consecutivos)
// ============================================================================

__device__ __forceinline__ int update_i2s_word(
    int variant,
    int step,
    int steps,
    int layer_id,
    int w_word_idx,
    int rows,
    int cols,
    int batch_i32,
    float layer_scale_g,
    int th_a,
    int th_b,
    float pgain_scale,
    uint32_t* __restrict__ w_row,
    int8_t* __restrict__ acc_i8,
    uint8_t* __restrict__ acc_i4,
    const int8_t* __restrict__ dz_q8_T,
    const int8_t* __restrict__ act_q8_T
) {
    int o = w_word_idx / (cols / 16);
    int u_in_row = w_word_idx - o * (cols / 16);
    int i_base = u_in_row * 16;
    const int32_t* dz32 = (const int32_t*)(dz_q8_T + o * (batch_i32 * 4));
    uint32_t old_w = w_row[w_word_idx];
    uint32_t new_w = 0u;
    int flips = 0;
    float denom = (layer_scale_g > 1.0f) ? layer_scale_g : 1.0f;
    int stage = (step * 10 < steps * 5) ? 0 : ((step * 10 < steps * 8) ? 1 : 2);

    for (int k = 0; k < 16; ++k) {
        int i = i_base + k;
        int flat_idx = o * cols + i;
        const int32_t* act32 = (const int32_t*)(act_q8_T + i * (batch_i32 * 4));
        int32_t g_i32 = dp4a_batch64(dz32, act32, batch_i32);
        float g_norm = __fdiv_rn((float)g_i32, denom);
        if (g_norm > 3.0f) g_norm = 3.0f;
        if (g_norm < -3.0f) g_norm = -3.0f;
        int trit = decode_trit(old_w, k);
        int old_trit = trit;

        if (variant == VARIANT_INT8) {
            int g_gain = (stage == 0) ? T_GAIN_A : ((stage == 1) ? 5 : 2);
            int g_int = (int)round_half_away(__fmul_rn(g_norm, (float)g_gain));
            if (g_int > 32) g_int = 32;
            if (g_int < -32) g_int = -32;
            int a = (int)acc_i8[flat_idx];
            a = (a * 31) / 32 - g_int;
            if (a >= th_a && trit < 1) {
                trit += 1;
                a -= th_a;
            } else if (a <= -th_a && trit > -1) {
                trit -= 1;
                a += th_a;
            }
            if (a > 127) a = 127;
            if (a < -127) a = -127;
            acc_i8[flat_idx] = (int8_t)a;
        } else if (variant == VARIANT_INT4) {
            float g_gain_f = (stage == 0) ? (float)T_GAIN_B : ((stage == 1) ? 1.0f : 0.5f);
            int g_int = (int)round_half_away(__fmul_rn(g_norm, g_gain_f));
            int g_cap = (stage == 0) ? 3 : 2;
            if (g_int > g_cap) g_int = g_cap;
            if (g_int < -g_cap) g_int = -g_cap;
            int a = get_int4(acc_i4, flat_idx);
            if ((step & 3) == 0) {
                if (a > 0) a -= 1;
                else if (a < 0) a += 1;
            }
            a -= g_int;
            if (a >= th_b && trit < 1) {
                trit += 1;
                a -= th_b;
            } else if (a <= -th_b && trit > -1) {
                trit -= 1;
                a += th_b;
            }
            if (a > 7) a = 7;
            if (a < -7) a = -7;
            // Cada thread e dono exclusivo de 16 pesos alinhados -> 8 bytes distintos
            if ((k & 1) == 0) {
                acc_i4[flat_idx >> 1] = pack_int4_pair(a, 0);
            } else {
                uint8_t prev = acc_i4[flat_idx >> 1] & 0x0Fu;
                acc_i4[flat_idx >> 1] = (uint8_t)(prev | (((uint32_t)a & 0x0Fu) << 4));
            }
        } else {
            float pg = ((stage == 0) ? T_PGAIN_C : ((stage == 1) ? 0.004f : 0.0015f)) * pgain_scale;
            float p_flip = __fmul_rn(fabsf(g_norm), pg);
            if (p_flip > 0.15f) p_flip = 0.15f;
            uint32_t h = mix32(T_RNG_SEED ^ ((uint32_t)step * 0x9E3779B1u) ^
                               ((uint32_t)layer_id * 0x85EBCA6Bu) ^ (uint32_t)flat_idx);
            float u = (float)(h & 0xFFFFu) / 65536.0f;
            if (u < p_flip) {
                if (g_norm < 0.0f && trit < 1) trit += 1;
                else if (g_norm > 0.0f && trit > -1) trit -= 1;
            }
        }
        if (trit != old_trit) flips++;
        new_w |= (encode_trit(trit) << (k * 2));
    }

    w_row[w_word_idx] = new_w;
    return flips;
}

// ============================================================================
// Kernel Cooperativo Persistente de Treino Ternario 1,58-bit (1 launch!)
// ============================================================================

__global__ __launch_bounds__(T_BLOCK_SIZE, 2)
void k_persistent_ternary_train(
    int variant,
    int steps,
    int batch_size,
    int n_train,
    const int8_t* __restrict__ train_x_q8,
    const float* __restrict__ train_x_scale,
    const int* __restrict__ train_y,
    uint32_t* __restrict__ w1_row,
    uint32_t* __restrict__ w2_row,
    uint32_t* __restrict__ w3_row,
    uint32_t* __restrict__ w2_col,
    uint32_t* __restrict__ w3_col,
    uint16_t* __restrict__ rs1,
    uint16_t* __restrict__ rs2,
    uint16_t* __restrict__ rs3,
    float* __restrict__ b1,
    float* __restrict__ b2,
    float* __restrict__ b3,
    int8_t* __restrict__ acc1_i8,
    int8_t* __restrict__ acc2_i8,
    int8_t* __restrict__ acc3_i8,
    uint8_t* __restrict__ acc1_i4,
    uint8_t* __restrict__ acc2_i4,
    uint8_t* __restrict__ acc3_i4,
    // Scratch buffers na VRAM (reusados entre passos)
    float* __restrict__ a1_f,
    float* __restrict__ a2_f,
    int8_t* __restrict__ a1_q8,
    int8_t* __restrict__ a2_q8,
    float* __restrict__ a1_sc,
    float* __restrict__ a2_sc,
    float* __restrict__ dz3_f,
    float* __restrict__ dz2_f,
    float* __restrict__ dz1_f,
    int8_t* __restrict__ dz3_q8_s,
    int8_t* __restrict__ dz2_q8_s,
    float* __restrict__ dz3_s_sc,
    float* __restrict__ dz2_s_sc,
    int8_t* __restrict__ x_q8_T,
    int8_t* __restrict__ a1_q8_T,
    int8_t* __restrict__ a2_q8_T,
    int8_t* __restrict__ dz1_q8_T,
    int8_t* __restrict__ dz2_q8_T,
    int8_t* __restrict__ dz3_q8_T,
    float* __restrict__ layer_scale_g,
    float* __restrict__ sample_loss,
    float* __restrict__ loss_history,
    unsigned long long* __restrict__ flip_counts,
    int th_a,
    int th_b,
    float pgain_scale
) {
    cg::grid_group grid = cg::this_grid();
    __shared__ double smem_d[8];

    int bid = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int gsz = (int)gridDim.x;
    int gid = bid * T_BLOCK_SIZE + tid;
    int gstride = gsz * T_BLOCK_SIZE;
    int batch_i32 = batch_size / 4;
    float inv_b = 1.0f / (float)batch_size;
    unsigned long long local_flips = 0ULL;

    for (int step = 0; step < steps; ++step) {
        int base_idx = (step * batch_size) % n_train;

        // 1. Forward Layer 1 (__dp4a): X_q8 [B,128] x W1_row [256,128] -> A1 [B,256]
        for (int idx = gid; idx < batch_size * T_H1; idx += gstride) {
            int o = idx / batch_size;
            int s = idx - o * batch_size;
            int di = (base_idx + s) % n_train;
            const int32_t* x32 = (const int32_t*)(train_x_q8 + (size_t)di * T_IN);
            int32_t dot = dp4a_i2s_row(w1_row + (size_t)o * (T_IN / 16), x32, T_IN);
            float val = __fadd_rn(__fmul_rn((float)dot, __fmul_rn(half_bits_to_float(rs1[o]), train_x_scale[di])), b1[o]);
            a1_f[s * T_H1 + o] = (val > 0.0f) ? val : 0.0f;
        }
        grid.sync();

        // 1b. Requantizar A1 -> A1_q8 (por amostra)
        for (int s = gid; s < batch_size; s += gstride) {
            const float* src = a1_f + s * T_H1;
            int8_t* dst = a1_q8 + s * T_H1;
            float amax = 0.0f;
            for (int i = 0; i < T_H1; ++i) {
                float av = fabsf(src[i]);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            a1_sc[s] = sc;
            for (int i = 0; i < T_H1; ++i) dst[i] = quant_i8_sym(src[i] * inv);
        }
        grid.sync();

        // 2. Forward Layer 2 (__dp4a): A1_q8 [B,256] x W2_row [256,256] -> A2 [B,256]
        for (int idx = gid; idx < batch_size * T_H2; idx += gstride) {
            int o = idx / batch_size;
            int s = idx - o * batch_size;
            const int32_t* h32 = (const int32_t*)(a1_q8 + (size_t)s * T_H1);
            int32_t dot = dp4a_i2s_row(w2_row + (size_t)o * (T_H1 / 16), h32, T_H1);
            float val = __fadd_rn(__fmul_rn((float)dot, __fmul_rn(half_bits_to_float(rs2[o]), a1_sc[s])), b2[o]);
            a2_f[s * T_H2 + o] = (val > 0.0f) ? val : 0.0f;
        }
        grid.sync();

        // 2b. Requantizar A2 -> A2_q8 (por amostra)
        for (int s = gid; s < batch_size; s += gstride) {
            const float* src = a2_f + s * T_H2;
            int8_t* dst = a2_q8 + s * T_H2;
            float amax = 0.0f;
            for (int i = 0; i < T_H2; ++i) {
                float av = fabsf(src[i]);
                if (av > amax) amax = av;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            a2_sc[s] = sc;
            for (int i = 0; i < T_H2; ++i) dst[i] = quant_i8_sym(src[i] * inv);
        }
        grid.sync();

        // 3. Forward Layer 3 (__dp4a) + Softmax + CE + dZ3_q8_s (para backward __dp4a)
        for (int s = gid; s < batch_size; s += gstride) {
            const int32_t* h32 = (const int32_t*)(a2_q8 + (size_t)s * T_H2);
            float hsc = a2_sc[s];
            float logits[T_OUT];
            float max_l = -1e38f;
            for (int c = 0; c < T_OUT; ++c) {
                int32_t dot = dp4a_i2s_row(w3_row + (size_t)c * (T_H2 / 16), h32, T_H2);
                float lv = __fadd_rn(__fmul_rn((float)dot, __fmul_rn(half_bits_to_float(rs3[c]), hsc)), b3[c]);
                logits[c] = lv;
                if (lv > max_l) max_l = lv;
            }
            float sum_e = 0.0f;
            for (int c = 0; c < T_OUT; ++c) {
                logits[c] = expf(logits[c] - max_l);
                sum_e += logits[c];
            }
            float inv_e = 1.0f / sum_e;
            int tgt = train_y[(base_idx + s) % n_train];
            float pt = logits[tgt] * inv_e;
            if (pt < 1e-12f) pt = 1e-12f;
            sample_loss[s] = -logf(pt);
            float amax_s = 0.0f;
            float scaled_d[T_OUT];
            for (int c = 0; c < T_OUT; ++c) {
                float d = (logits[c] * inv_e - ((c == tgt) ? 1.0f : 0.0f)) * inv_b;
                dz3_f[s * T_OUT + c] = d;
                float sd = d * half_bits_to_float(rs3[c]);
                scaled_d[c] = sd;
                if (fabsf(sd) > amax_s) amax_s = fabsf(sd);
            }
            float dsc = (amax_s > 0.0f) ? (amax_s / 127.0f) : 0.0f;
            float dinv = (dsc > 0.0f) ? (1.0f / dsc) : 0.0f;
            dz3_s_sc[s] = dsc;
            for (int c = 0; c < T_OUT; ++c) {
                dz3_q8_s[s * T_OUT + c] = quant_i8_sym(scaled_d[c] * dinv);
            }
        }
        grid.sync();

        if (bid == 0 && (step == 0 || step == steps - 1)) {
            double ls = 0.0;
            for (int s = tid; s < batch_size; s += T_BLOCK_SIZE) ls += (double)sample_loss[s];
            double tot = block_reduce_sum_f64(ls, smem_d);
            if (tid == 0) loss_history[(step == 0) ? 0 : 1] = (float)(tot / (double)batch_size);
        }

        // 4. Backward Layer 2 (__dp4a com w3_col, SEM transpor!): [B,16] x [256,16] -> dZ2 [B,256]
        for (int idx = gid; idx < batch_size * T_H2; idx += gstride) {
            int i = idx / batch_size;
            int s = idx - i * batch_size;
            int pos = s * T_H2 + i;
            if (a2_f[pos] <= 0.0f) {
                dz2_f[pos] = 0.0f;
            } else {
                const int32_t* d32 = (const int32_t*)(dz3_q8_s + s * T_OUT);
                int32_t dot = dp4a_i2s_row(w3_col + (size_t)i * (T_OUT / 16), d32, T_OUT);
                dz2_f[pos] = (float)dot * dz3_s_sc[s];
            }
        }
        grid.sync();

        // 4b. Quantizar dZ2_scaled -> int8 (por amostra)
        for (int s = gid; s < batch_size; s += gstride) {
            float amax_s = 0.0f;
            for (int o = 0; o < T_H2; ++o) {
                float sd = dz2_f[s * T_H2 + o] * half_bits_to_float(rs2[o]);
                if (fabsf(sd) > amax_s) amax_s = fabsf(sd);
            }
            float dsc = (amax_s > 0.0f) ? (amax_s / 127.0f) : 0.0f;
            float dinv = (dsc > 0.0f) ? (1.0f / dsc) : 0.0f;
            dz2_s_sc[s] = dsc;
            for (int o = 0; o < T_H2; ++o) {
                float sd = dz2_f[s * T_H2 + o] * half_bits_to_float(rs2[o]);
                dz2_q8_s[s * T_H2 + o] = quant_i8_sym(sd * dinv);
            }
        }
        grid.sync();

        // 5. Backward Layer 1 (__dp4a com w2_col, SEM transpor!): [B,256] x [256,256] -> dZ1 [B,256]
        for (int idx = gid; idx < batch_size * T_H1; idx += gstride) {
            int i = idx / batch_size;
            int s = idx - i * batch_size;
            int pos = s * T_H1 + i;
            if (a1_f[pos] <= 0.0f) {
                dz1_f[pos] = 0.0f;
            } else {
                const int32_t* d32 = (const int32_t*)(dz2_q8_s + s * T_H2);
                int32_t dot = dp4a_i2s_row(w2_col + (size_t)i * (T_H2 / 16), d32, T_H2);
                dz1_f[pos] = (float)dot * dz2_s_sc[s];
            }
        }
        grid.sync();

        // 6. Transpor/quantizar ativacoes e deltas no eixo do batch para gradiente __dp4a!
        for (int idx = gid; idx < batch_size * T_IN; idx += gstride) {
            int s = idx / T_IN;
            int i = idx - s * T_IN;
            int di = (base_idx + s) % n_train;
            x_q8_T[i * batch_size + s] = train_x_q8[di * T_IN + i];
        }
        for (int idx = gid; idx < batch_size * T_H1; idx += gstride) {
            int s = idx / T_H1;
            int i = idx - s * T_H1;
            a1_q8_T[i * batch_size + s] = a1_q8[idx];
        }
        for (int idx = gid; idx < batch_size * T_H2; idx += gstride) {
            int s = idx / T_H2;
            int i = idx - s * T_H2;
            a2_q8_T[i * batch_size + s] = a2_q8[idx];
        }
        // Quantizacao por neuronio o across batch para dZ1, dZ2, dZ3
        for (int o = gid; o < T_H1; o += gstride) {
            float amax = 0.0f;
            for (int s = 0; s < batch_size; ++s) {
                float av = fabsf(dz1_f[s * T_H1 + o]);
                if (av > amax) amax = av;
            }
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int s = 0; s < batch_size; ++s) {
                dz1_q8_T[o * batch_size + s] = quant_i8_sym(dz1_f[s * T_H1 + o] * inv);
            }
        }
        for (int o = gid; o < T_H2; o += gstride) {
            float amax = 0.0f;
            for (int s = 0; s < batch_size; ++s) {
                float av = fabsf(dz2_f[s * T_H2 + o]);
                if (av > amax) amax = av;
            }
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int s = 0; s < batch_size; ++s) {
                dz2_q8_T[o * batch_size + s] = quant_i8_sym(dz2_f[s * T_H2 + o] * inv);
            }
        }
        for (int c = gid; c < T_OUT; c += gstride) {
            float amax = 0.0f;
            for (int s = 0; s < batch_size; ++s) {
                float av = fabsf(dz3_f[s * T_OUT + c]);
                if (av > amax) amax = av;
            }
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int s = 0; s < batch_size; ++s) {
                dz3_q8_T[c * batch_size + s] = quant_i8_sym(dz3_f[s * T_OUT + c] * inv);
            }
        }
        grid.sync();

        // 7. Media |g_i32| exata por camada para normalizacao deterministica (sem esmagamento por outlier)
        if (bid == 0) {
            double s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int idx = tid; idx < T_W1; idx += T_BLOCK_SIZE) {
                int o = idx / T_IN;
                int i = idx - o * T_IN;
                int32_t g = dp4a_batch64((const int32_t*)(dz1_q8_T + o * batch_size),
                                         (const int32_t*)(x_q8_T + i * batch_size), batch_i32);
                int32_t ag = (g < 0) ? -g : g;
                s1 += (double)ag;
            }
            for (int idx = tid; idx < T_W2; idx += T_BLOCK_SIZE) {
                int o = idx / T_H1;
                int i = idx - o * T_H1;
                int32_t g = dp4a_batch64((const int32_t*)(dz2_q8_T + o * batch_size),
                                         (const int32_t*)(a1_q8_T + i * batch_size), batch_i32);
                int32_t ag = (g < 0) ? -g : g;
                s2 += (double)ag;
            }
            for (int idx = tid; idx < T_W3; idx += T_BLOCK_SIZE) {
                int c = idx / T_H2;
                int i = idx - c * T_H2;
                int32_t g = dp4a_batch64((const int32_t*)(dz3_q8_T + c * batch_size),
                                         (const int32_t*)(a2_q8_T + i * batch_size), batch_i32);
                int32_t ag = (g < 0) ? -g : g;
                s3 += (double)ag;
            }
            double rs1_sum = block_reduce_sum_f64(s1, smem_d);
            double rs2_sum = block_reduce_sum_f64(s2, smem_d);
            double rs3_sum = block_reduce_sum_f64(s3, smem_d);
            if (tid == 0) {
                double m1 = rs1_sum / (double)T_W1;
                double m2 = rs2_sum / (double)T_W2;
                double m3 = rs3_sum / (double)T_W3;
                layer_scale_g[0] = (m1 > 1.0) ? (float)m1 : 1.0f;
                layer_scale_g[1] = (m2 > 1.0) ? (float)m2 : 1.0f;
                layer_scale_g[2] = (m3 > 1.0) ? (float)m3 : 1.0f;
            }
        }
        grid.sync();

        // 8. Atualizacao deterministica de biases e escalas FP16 (rs1, rs2, rs3) ANTES de virar trits!
        {
            int stage = (step * 10 < steps * 5) ? 0 : ((step * 10 < steps * 8) ? 1 : 2);
            float lr_b = (stage == 0) ? 0.04f : ((stage == 1) ? 0.025f : 0.015f);
            float lr_rs12 = (stage == 0) ? 0.006f : ((stage == 1) ? 0.004f : 0.002f);
            float lr_rs3 = (stage == 0) ? 0.03f : ((stage == 1) ? 0.02f : 0.01f);
            for (int o = gid; o < T_H1; o += gstride) {
                float g = 0.0f;
                float gs = 0.0f;
                const uint32_t* wo = w1_row + (size_t)o * (T_IN / 16);
                for (int s = 0; s < batch_size; ++s) {
                    float dz = dz1_f[s * T_H1 + o];
                    g = __fadd_rn(g, dz);
                    int di = (base_idx + s) % n_train;
                    int32_t dot = dp4a_i2s_row(wo, (const int32_t*)(train_x_q8 + (size_t)di * T_IN), T_IN);
                    gs = __fadd_rn(gs, __fmul_rn(dz, __fmul_rn((float)dot, train_x_scale[di])));
                }
                b1[o] = __fadd_rn(b1[o], __fmul_rn(-lr_b, g));
                float cur_s = __fadd_rn(half_bits_to_float(rs1[o]), __fmul_rn(-lr_rs12, gs));
                if (cur_s < 0.03f) cur_s = 0.03f;
                if (cur_s > 0.35f) cur_s = 0.35f;
                rs1[o] = float_to_half_bits(cur_s);
            }
            for (int o = gid; o < T_H2; o += gstride) {
                float g = 0.0f;
                float gs = 0.0f;
                const uint32_t* wo = w2_row + (size_t)o * (T_H1 / 16);
                for (int s = 0; s < batch_size; ++s) {
                    float dz = dz2_f[s * T_H2 + o];
                    g = __fadd_rn(g, dz);
                    int32_t dot = dp4a_i2s_row(wo, (const int32_t*)(a1_q8 + (size_t)s * T_H1), T_H1);
                    gs = __fadd_rn(gs, __fmul_rn(dz, __fmul_rn((float)dot, a1_sc[s])));
                }
                b2[o] = __fadd_rn(b2[o], __fmul_rn(-lr_b, g));
                float cur_s = __fadd_rn(half_bits_to_float(rs2[o]), __fmul_rn(-lr_rs12, gs));
                if (cur_s < 0.03f) cur_s = 0.03f;
                if (cur_s > 0.35f) cur_s = 0.35f;
                rs2[o] = float_to_half_bits(cur_s);
            }
            for (int c = gid; c < T_OUT; c += gstride) {
                float g = 0.0f;
                float gs = 0.0f;
                const uint32_t* wc = w3_row + (size_t)c * (T_H2 / 16);
                for (int s = 0; s < batch_size; ++s) {
                    float dz = dz3_f[s * T_OUT + c];
                    g = __fadd_rn(g, dz);
                    int32_t dot = dp4a_i2s_row(wc, (const int32_t*)(a2_q8 + (size_t)s * T_H2), T_H2);
                    gs = __fadd_rn(gs, __fmul_rn(dz, __fmul_rn((float)dot, a2_sc[s])));
                }
                b3[c] = __fadd_rn(b3[c], __fmul_rn(-lr_b, g));
                float cur_s = __fadd_rn(half_bits_to_float(rs3[c]), __fmul_rn(-lr_rs3, gs));
                if (cur_s < 0.03f) cur_s = 0.03f;
                if (cur_s > 0.85f) cur_s = 0.85f;
                rs3[c] = float_to_half_bits(cur_s);
            }
        }
        grid.sync();

        // 8b. Atualizacao discreta dos trits e acumuladores (zero sombra float!)
        float sg1 = *(volatile const float*)(layer_scale_g + 0);
        float sg2 = *(volatile const float*)(layer_scale_g + 1);
        float sg3 = *(volatile const float*)(layer_scale_g + 2);

        for (int u = gid; u < T_W1_U; u += gstride) {
            local_flips += (unsigned long long)update_i2s_word(
                variant, step, steps, 0, u, T_H1, T_IN, batch_i32, sg1,
                th_a, th_b, pgain_scale, w1_row, acc1_i8, acc1_i4, dz1_q8_T, x_q8_T);
        }
        for (int u = gid; u < T_W2_U; u += gstride) {
            local_flips += (unsigned long long)update_i2s_word(
                variant, step, steps, 1, u, T_H2, T_H1, batch_i32, sg2,
                th_a, th_b, pgain_scale, w2_row, acc2_i8, acc2_i4, dz2_q8_T, a1_q8_T);
        }
        for (int u = gid; u < T_W3_U; u += gstride) {
            local_flips += (unsigned long long)update_i2s_word(
                variant, step, steps, 2, u, T_OUT, T_H2, batch_i32, sg3,
                th_a, th_b, pgain_scale, w3_row, acc3_i8, acc3_i4, dz3_q8_T, a2_q8_T);
        }
        grid.sync();

        // 9. Sincronizar layouts por coluna (w2_col, w3_col) para o backward __dp4a do proximo passo
        for (int u = gid; u < T_W2_COL_U; u += gstride) {
            rebuild_wcol_word(w2_row, w2_col, T_H2, T_H1, u);
        }
        for (int u = gid; u < T_W3_COL_U; u += gstride) {
            rebuild_wcol_word(w3_row, w3_col, T_OUT, T_H2, u);
        }
        grid.sync();
    }

    if (local_flips > 0ULL) {
        atomicAdd(flip_counts, local_flips);
    }
}

// ============================================================================
// Inferencia W1.58A8 (I2_S_DP4A) usando escalas por linha FP16
// ============================================================================

__global__ void k_ternary_eval_dp4a(
    int n_samples,
    const float* __restrict__ x,
    const uint32_t* __restrict__ w1_row,
    const uint32_t* __restrict__ w2_row,
    const uint32_t* __restrict__ w3_row,
    const uint16_t* __restrict__ rs1,
    const uint16_t* __restrict__ rs2,
    const uint16_t* __restrict__ rs3,
    const float* __restrict__ b1,
    const float* __restrict__ b2,
    const float* __restrict__ b3,
    float* __restrict__ out_logits
) {
    int s = (int)blockIdx.x;
    if (s >= n_samples) return;
    int tid = (int)threadIdx.x;

    __shared__ float sf[T_H1];
    __shared__ int8_t sq[T_H1];
    __shared__ float s_amax[8];
    __shared__ float s_scale;

    const float* xr = x + (size_t)s * T_IN;
    float amax = 0.0f;
    if (tid < T_IN) {
        float v = xr[tid];
        sf[tid] = v;
        amax = fabsf(v);
    }
    {
        int lane = tid & 31; int wid = tid >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) { float o = __shfl_down_sync(0xFFFFFFFFu, amax, off); if (o > amax) amax = o; }
        if (lane == 0) s_amax[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) { float o = __shfl_down_sync(0xFFFFFFFFu, wv, off); if (o > wv) wv = o; }
            if (lane == 0) s_scale = (wv > 0.0f) ? (wv / 127.0f) : 0.0f;
        }
        __syncthreads();
    }
    float x_sc = s_scale;
    float x_inv = (x_sc > 0.0f) ? (1.0f / x_sc) : 0.0f;
    if (tid < T_IN) sq[tid] = quant_i8_sym(sf[tid] * x_inv);
    __syncthreads();

    int32_t dot1 = dp4a_i2s_row(w1_row + (size_t)tid * (T_IN / 16), (const int32_t*)sq, T_IN);
    float h1_v = __fadd_rn(__fmul_rn((float)dot1, __fmul_rn(half_bits_to_float(rs1[tid]), x_sc)), b1[tid]);
    if (h1_v < 0.0f) h1_v = 0.0f;
    __syncthreads();
    sf[tid] = h1_v;
    amax = fabsf(h1_v);
    {
        int lane = tid & 31; int wid = tid >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) { float o = __shfl_down_sync(0xFFFFFFFFu, amax, off); if (o > amax) amax = o; }
        if (lane == 0) s_amax[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) { float o = __shfl_down_sync(0xFFFFFFFFu, wv, off); if (o > wv) wv = o; }
            if (lane == 0) s_scale = (wv > 0.0f) ? (wv / 127.0f) : 0.0f;
        }
        __syncthreads();
    }
    float h1_sc = s_scale;
    float h1_inv = (h1_sc > 0.0f) ? (1.0f / h1_sc) : 0.0f;
    sq[tid] = quant_i8_sym(sf[tid] * h1_inv);
    __syncthreads();

    int32_t dot2 = dp4a_i2s_row(w2_row + (size_t)tid * (T_H1 / 16), (const int32_t*)sq, T_H1);
    float h2_v = __fadd_rn(__fmul_rn((float)dot2, __fmul_rn(half_bits_to_float(rs2[tid]), h1_sc)), b2[tid]);
    if (h2_v < 0.0f) h2_v = 0.0f;
    __syncthreads();
    sf[tid] = h2_v;
    amax = fabsf(h2_v);
    {
        int lane = tid & 31; int wid = tid >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) { float o = __shfl_down_sync(0xFFFFFFFFu, amax, off); if (o > amax) amax = o; }
        if (lane == 0) s_amax[wid] = amax;
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) { float o = __shfl_down_sync(0xFFFFFFFFu, wv, off); if (o > wv) wv = o; }
            if (lane == 0) s_scale = (wv > 0.0f) ? (wv / 127.0f) : 0.0f;
        }
        __syncthreads();
    }
    float h2_sc = s_scale;
    float h2_inv = (h2_sc > 0.0f) ? (1.0f / h2_sc) : 0.0f;
    sq[tid] = quant_i8_sym(sf[tid] * h2_inv);
    __syncthreads();

    if (tid < T_OUT) {
        int32_t dot3 = dp4a_i2s_row(w3_row + (size_t)tid * (T_H2 / 16), (const int32_t*)sq, T_H2);
        out_logits[(size_t)s * T_OUT + tid] = __fadd_rn(__fmul_rn((float)dot3, __fmul_rn(half_bits_to_float(rs3[tid]), h2_sc)), b3[tid]);
    }
}

// Reaproveitamento do kernel de streaming uncached I2_S_DP4A da v5 (559,9 GW/s)
__global__ void k_stream_i2s_dp4a(
    const uint32_t* __restrict__ w,
    const int32_t* __restrict__ x_q8_i32,
    float combined_scale,
    float* __restrict__ y,
    int rows,
    int cols
) {
    __shared__ int32_t sx4[2048];
    int n_i32 = cols / 4;
    for (int i = (int)threadIdx.x; i < n_i32; i += T_BLOCK_SIZE) sx4[i] = x_q8_i32[i];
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[r] = (float)acc * combined_scale;
}

static void compute_loss_acc(int n_samples, const float* logits, const int* y, double* out_loss, double* out_acc, int* out_bad) {
    double sum_loss = 0.0;
    int correct = 0;
    int bad = 0;
    for (int s = 0; s < n_samples; ++s) {
        const float* lr = logits + (size_t)s * T_OUT;
        float max_l = -1e38f;
        int best_c = 0;
        for (int c = 0; c < T_OUT; ++c) {
            float v = lr[c];
            if (!isfinite(v)) { bad++; continue; }
            if (v > max_l) { max_l = v; best_c = c; }
        }
        double sum_e = 0.0;
        for (int c = 0; c < T_OUT; ++c) sum_e += exp((double)lr[c] - (double)max_l);
        int tgt = y[s];
        double p = exp((double)lr[tgt] - (double)max_l) / sum_e;
        if (p < 1e-12) p = 1e-12;
        sum_loss += -log(p);
        if (best_c == tgt) correct++;
    }
    *out_loss = (n_samples > 0) ? (sum_loss / (double)n_samples) : 0.0;
    *out_acc = (n_samples > 0) ? ((double)correct / (double)n_samples) : 0.0;
    *out_bad = bad;
}

// ============================================================================
// API C Exportada
// ============================================================================

extern "C" {

int ternary_probe_device(TDeviceInfo* out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(TDeviceInfo));

    int dev_count = 0;
    cudaDeviceProp prop;
    int coop = 0;
    int t_bpsm = 0;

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

    CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0), out_info->last_cuda_error, fail);
    out_info->cooperative_launch_supported = coop;

    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&t_bpsm, k_persistent_ternary_train, T_BLOCK_SIZE, 0),
               out_info->last_cuda_error, fail);
    out_info->train_max_blocks_per_sm = t_bpsm;
    return 0;

fail:
    return -1;
}

int ternary_train_persistent(
    int variant,
    int steps,
    int batch_size,
    int n_train,
    const int8_t* train_x_q8,
    const float* train_x_scale,
    const int* train_y,
    uint32_t* w1_row,
    uint32_t* w2_row,
    uint32_t* w3_row,
    uint32_t* w2_col,
    uint32_t* w3_col,
    uint16_t* rs1,
    uint16_t* rs2,
    uint16_t* rs3,
    float* b1,
    float* b2,
    float* b3,
    int8_t* acc1_i8,
    int8_t* acc2_i8,
    int8_t* acc3_i8,
    uint8_t* acc1_i4,
    uint8_t* acc2_i4,
    uint8_t* acc3_i4,
    int th_a,
    int th_b,
    float pgain_scale,
    TTrainResult* out
) {
    if (!out || !train_x_q8 || !train_x_scale || !train_y ||
        !w1_row || !w2_row || !w3_row || !w2_col || !w3_col ||
        !rs1 || !rs2 || !rs3 || !b1 || !b2 || !b3) return -1;
    if (variant < VARIANT_INT8 || variant > VARIANT_STOCH) return -1;
    if (steps <= 0 || batch_size != T_MAX_BATCH || n_train < batch_size) return -1;
    if (th_a < 1 || th_a > 112 || th_b < 1 || th_b > 7) return -1;
    if (!(pgain_scale > 0.0f) || !isfinite(pgain_scale)) return -1;

    memset(out, 0, sizeof(TTrainResult));
    out->variant = variant;
    out->steps = steps;
    out->batch_size = batch_size;
    out->block_size = T_BLOCK_SIZE;

    TDeviceInfo info;
    int8_t *d_xq = NULL;
    float *d_xsc = NULL;
    int *d_y = NULL;
    uint32_t *d_w1r = NULL, *d_w2r = NULL, *d_w3r = NULL, *d_w2c = NULL, *d_w3c = NULL;
    uint16_t *d_rs1 = NULL, *d_rs2 = NULL, *d_rs3 = NULL;
    float *d_b1 = NULL, *d_b2 = NULL, *d_b3 = NULL;
    int8_t *d_a1_i8 = NULL, *d_a2_i8 = NULL, *d_a3_i8 = NULL;
    uint8_t *d_a1_i4 = NULL, *d_a2_i4 = NULL, *d_a3_i4 = NULL;
    float *d_a1f = NULL, *d_a2f = NULL, *d_a1sc = NULL, *d_a2sc = NULL;
    int8_t *d_a1q = NULL, *d_a2q = NULL;
    float *d_dz3f = NULL, *d_dz2f = NULL, *d_dz1f = NULL, *d_dz3sc = NULL, *d_dz2sc = NULL;
    int8_t *d_dz3qs = NULL, *d_dz2qs = NULL;
    int8_t *d_xqT = NULL, *d_a1qT = NULL, *d_a2qT = NULL;
    int8_t *d_dz1qT = NULL, *d_dz2qT = NULL, *d_dz3qT = NULL;
    float *d_sg = NULL;
    float *d_sloss = NULL, *d_lhist = NULL;
    unsigned long long *d_flips = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    int max_coop = 0, num_blocks = 0, bad = 0, rc = -1;
    float h_lhist[2] = {0.0f, 0.0f};
    unsigned long long h_flips = 0ULL;
    float ms = 0.0f;

    if (ternary_probe_device(&info) != 0) {
        out->last_cuda_error = info.last_cuda_error;
        return -1;
    }
    if (info.cooperative_launch_supported == 0 || info.train_max_blocks_per_sm < 1) {
        out->last_cuda_error = (int)cudaErrorCooperativeLaunchTooLarge;
        return -2;
    }
    max_coop = info.train_max_blocks_per_sm * info.sm_count;
    num_blocks = info.sm_count * 2;
    if (num_blocks > max_coop) num_blocks = max_coop;
    if (num_blocks < 1) num_blocks = 1;
    out->num_blocks = num_blocks;

    {
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b), out->last_cuda_error, cleanup);
        out->mem_free_before_alloc = (unsigned long long)free_b;
    }
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)n_train * T_IN * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_xsc, (size_t)n_train * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)n_train * sizeof(int)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w1r, T_W1_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w2r, T_W2_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w3r, T_W3_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w2c, T_W2_COL_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w3c, T_W3_COL_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rs1, T_H1 * sizeof(uint16_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rs2, T_H2 * sizeof(uint16_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rs3, T_OUT * sizeof(uint16_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_b1, T_H1 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_b2, T_H2 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_b3, T_OUT * sizeof(float)), out->last_cuda_error, cleanup);

    // Acumuladores (zero buffer de peso float!)
    CUDA_CHECK(cudaMalloc(&d_a1_i8, (variant == VARIANT_INT8) ? T_W1 : 16), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a2_i8, (variant == VARIANT_INT8) ? T_W2 : 16), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a3_i8, (variant == VARIANT_INT8) ? T_W3 : 16), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a1_i4, (variant == VARIANT_INT4) ? (T_W1 / 2) : 16), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a2_i4, (variant == VARIANT_INT4) ? (T_W2 / 2) : 16), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a3_i4, (variant == VARIANT_INT4) ? (T_W3 / 2) : 16), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaMalloc(&d_a1f, (size_t)batch_size * T_H1 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a2f, (size_t)batch_size * T_H2 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a1q, (size_t)batch_size * T_H1 * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a2q, (size_t)batch_size * T_H2 * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a1sc, (size_t)batch_size * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a2sc, (size_t)batch_size * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz3f, (size_t)batch_size * T_OUT * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz2f, (size_t)batch_size * T_H2 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz1f, (size_t)batch_size * T_H1 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz3qs, (size_t)batch_size * T_OUT * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz2qs, (size_t)batch_size * T_H2 * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz3sc, (size_t)batch_size * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz2sc, (size_t)batch_size * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_xqT, (size_t)T_IN * batch_size * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a1qT, (size_t)T_H1 * batch_size * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_a2qT, (size_t)T_H2 * batch_size * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz1qT, (size_t)T_H1 * batch_size * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz2qT, (size_t)T_H2 * batch_size * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_dz3qT, (size_t)T_OUT * batch_size * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_sg, 3 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_sloss, (size_t)batch_size * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_lhist, 2 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_flips, sizeof(unsigned long long)), out->last_cuda_error, cleanup);
    {
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b), out->last_cuda_error, cleanup);
        out->mem_free_after_alloc = (unsigned long long)free_b;
    }

    CUDA_CHECK(cudaMemcpy(d_xq, train_x_q8, (size_t)n_train * T_IN * sizeof(int8_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_xsc, train_x_scale, (size_t)n_train * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_y, train_y, (size_t)n_train * sizeof(int), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w1r, w1_row, T_W1_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w2r, w2_row, T_W2_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w3r, w3_row, T_W3_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w2c, w2_col, T_W2_COL_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w3c, w3_col, T_W3_COL_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rs1, rs1, T_H1 * sizeof(uint16_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rs2, rs2, T_H2 * sizeof(uint16_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rs3, rs3, T_OUT * sizeof(uint16_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_b1, b1, T_H1 * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_b2, b2, T_H2 * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_b3, b3, T_OUT * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);

    if (variant == VARIANT_INT8 && acc1_i8 && acc2_i8 && acc3_i8) {
        CUDA_CHECK(cudaMemcpy(d_a1_i8, acc1_i8, T_W1, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_a2_i8, acc2_i8, T_W2, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_a3_i8, acc3_i8, T_W3, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    } else if (variant == VARIANT_INT4 && acc1_i4 && acc2_i4 && acc3_i4) {
        CUDA_CHECK(cudaMemcpy(d_a1_i4, acc1_i4, T_W1 / 2, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_a2_i4, acc2_i4, T_W2 / 2, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_a3_i4, acc3_i4, T_W3 / 2, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    }
    CUDA_CHECK(cudaMemset(d_lhist, 0, 2 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemset(d_flips, 0, sizeof(unsigned long long)), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaEventCreate(&ev_start), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out->last_cuda_error, cleanup);

    {
        void* args[] = {
            &variant, &steps, &batch_size, &n_train,
            &d_xq, &d_xsc, &d_y,
            &d_w1r, &d_w2r, &d_w3r, &d_w2c, &d_w3c,
            &d_rs1, &d_rs2, &d_rs3, &d_b1, &d_b2, &d_b3,
            &d_a1_i8, &d_a2_i8, &d_a3_i8, &d_a1_i4, &d_a2_i4, &d_a3_i4,
            &d_a1f, &d_a2f, &d_a1q, &d_a2q, &d_a1sc, &d_a2sc,
            &d_dz3f, &d_dz2f, &d_dz1f, &d_dz3qs, &d_dz2qs, &d_dz3sc, &d_dz2sc,
            &d_xqT, &d_a1qT, &d_a2qT, &d_dz1qT, &d_dz2qT, &d_dz3qT,
            &d_sg, &d_sloss, &d_lhist, &d_flips, &th_a, &th_b, &pgain_scale
        };
        dim3 grid((unsigned int)num_blocks);
        dim3 block(T_BLOCK_SIZE);
        CUDA_CHECK(cudaEventRecord(ev_start, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaLaunchCooperativeKernel((void*)k_persistent_ternary_train, grid, block, args, 0, 0),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventRecord(ev_stop, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventSynchronize(ev_stop), out->last_cuda_error, cleanup);
    }

    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), out->last_cuda_error, cleanup);
    out->gpu_ms = (double)ms;
    out->steps_per_sec = (ms > 0.0f) ? ((double)steps * 1000.0 / (double)ms) : 0.0;
    out->samples_per_sec = out->steps_per_sec * (double)batch_size;

    CUDA_CHECK(cudaMemcpy(w1_row, d_w1r, T_W1_U * sizeof(uint32_t), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(w2_row, d_w2r, T_W2_U * sizeof(uint32_t), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(w3_row, d_w3r, T_W3_U * sizeof(uint32_t), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(rs1, d_rs1, T_H1 * sizeof(uint16_t), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(rs2, d_rs2, T_H2 * sizeof(uint16_t), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(rs3, d_rs3, T_OUT * sizeof(uint16_t), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(b1, d_b1, T_H1 * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(b2, d_b2, T_H2 * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(b3, d_b3, T_OUT * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    if (variant == VARIANT_INT8 && acc1_i8 && acc2_i8 && acc3_i8) {
        CUDA_CHECK(cudaMemcpy(acc1_i8, d_a1_i8, T_W1, cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(acc2_i8, d_a2_i8, T_W2, cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(acc3_i8, d_a3_i8, T_W3, cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    } else if (variant == VARIANT_INT4 && acc1_i4 && acc2_i4 && acc3_i4) {
        CUDA_CHECK(cudaMemcpy(acc1_i4, d_a1_i4, T_W1 / 2, cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(acc2_i4, d_a2_i4, T_W2 / 2, cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(acc3_i4, d_a3_i4, T_W3 / 2, cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    }
    CUDA_CHECK(cudaMemcpy(h_lhist, d_lhist, 2 * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(&h_flips, d_flips, sizeof(unsigned long long), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);

    for (int i = 0; i < T_H1; ++i) if (!isfinite(b1[i])) bad++;
    for (int i = 0; i < T_H2; ++i) if (!isfinite(b2[i])) bad++;
    for (int i = 0; i < T_OUT; ++i) if (!isfinite(b3[i])) bad++;

    out->initial_loss = (double)h_lhist[0];
    out->final_loss = (steps == 1) ? (double)h_lhist[0] : (double)h_lhist[1];
    out->trit_flips_total = h_flips;
    out->nan_or_inf_count = bad;
    out->launch_count = 1;
    out->ok = (bad == 0 && isfinite(out->initial_loss) && isfinite(out->final_loss)) ? 1 : 0;
    rc = out->ok ? 0 : -5;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (d_xq) cudaFree(d_xq);
    if (d_xsc) cudaFree(d_xsc);
    if (d_y) cudaFree(d_y);
    if (d_w1r) cudaFree(d_w1r);
    if (d_w2r) cudaFree(d_w2r);
    if (d_w3r) cudaFree(d_w3r);
    if (d_w2c) cudaFree(d_w2c);
    if (d_w3c) cudaFree(d_w3c);
    if (d_rs1) cudaFree(d_rs1);
    if (d_rs2) cudaFree(d_rs2);
    if (d_rs3) cudaFree(d_rs3);
    if (d_b1) cudaFree(d_b1);
    if (d_b2) cudaFree(d_b2);
    if (d_b3) cudaFree(d_b3);
    if (d_a1_i8) cudaFree(d_a1_i8);
    if (d_a2_i8) cudaFree(d_a2_i8);
    if (d_a3_i8) cudaFree(d_a3_i8);
    if (d_a1_i4) cudaFree(d_a1_i4);
    if (d_a2_i4) cudaFree(d_a2_i4);
    if (d_a3_i4) cudaFree(d_a3_i4);
    if (d_a1f) cudaFree(d_a1f);
    if (d_a2f) cudaFree(d_a2f);
    if (d_a1q) cudaFree(d_a1q);
    if (d_a2q) cudaFree(d_a2q);
    if (d_a1sc) cudaFree(d_a1sc);
    if (d_a2sc) cudaFree(d_a2sc);
    if (d_dz3f) cudaFree(d_dz3f);
    if (d_dz2f) cudaFree(d_dz2f);
    if (d_dz1f) cudaFree(d_dz1f);
    if (d_dz3qs) cudaFree(d_dz3qs);
    if (d_dz2qs) cudaFree(d_dz2qs);
    if (d_dz3sc) cudaFree(d_dz3sc);
    if (d_dz2sc) cudaFree(d_dz2sc);
    if (d_xqT) cudaFree(d_xqT);
    if (d_a1qT) cudaFree(d_a1qT);
    if (d_a2qT) cudaFree(d_a2qT);
    if (d_dz1qT) cudaFree(d_dz1qT);
    if (d_dz2qT) cudaFree(d_dz2qT);
    if (d_dz3qT) cudaFree(d_dz3qT);
    if (d_sg) cudaFree(d_sg);
    if (d_sloss) cudaFree(d_sloss);
    if (d_lhist) cudaFree(d_lhist);
    if (d_flips) cudaFree(d_flips);
    return rc;
}

int ternary_eval_i2s_dp4a(
    int n_samples,
    int bench_repeats,
    const float* x,
    const int* y,
    const uint32_t* w1_row,
    const uint32_t* w2_row,
    const uint32_t* w3_row,
    const uint16_t* rs1,
    const uint16_t* rs2,
    const uint16_t* rs3,
    const float* b1,
    const float* b2,
    const float* b3,
    float* out_logits,
    TEvalResult* out
) {
    if (!out || !x || !y || !w1_row || !w2_row || !w3_row ||
        !rs1 || !rs2 || !rs3 || !b1 || !b2 || !b3 || !out_logits ||
        n_samples <= 0 || bench_repeats <= 0) return -1;

    memset(out, 0, sizeof(TEvalResult));
    out->n_samples = n_samples;
    out->repeats = bench_repeats;

    float *d_x = NULL, *d_b1 = NULL, *d_b2 = NULL, *d_b3 = NULL, *d_logits = NULL;
    uint32_t *d_w1 = NULL, *d_w2 = NULL, *d_w3 = NULL;
    uint16_t *d_rs1 = NULL, *d_rs2 = NULL, *d_rs3 = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    double* samples = (double*)calloc((size_t)bench_repeats, sizeof(double));
    double sum = 0.0;
    int p99_idx = 0, rc = -1;
    if (!samples) return -3;

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)n_samples * T_IN * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w1, T_W1_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w2, T_W2_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_w3, T_W3_U * sizeof(uint32_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rs1, T_H1 * sizeof(uint16_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rs2, T_H2 * sizeof(uint16_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_rs3, T_OUT * sizeof(uint16_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_b1, T_H1 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_b2, T_H2 * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_b3, T_OUT * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)n_samples * T_OUT * sizeof(float)), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaMemcpy(d_x, x, (size_t)n_samples * T_IN * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w1, w1_row, T_W1_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w2, w2_row, T_W2_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_w3, w3_row, T_W3_U * sizeof(uint32_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rs1, rs1, T_H1 * sizeof(uint16_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rs2, rs2, T_H2 * sizeof(uint16_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_rs3, rs3, T_OUT * sizeof(uint16_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_b1, b1, T_H1 * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_b2, b2, T_H2 * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_b3, b3, T_OUT * sizeof(float), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);

    CUDA_CHECK(cudaEventCreate(&ev_start), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out->last_cuda_error, cleanup);

    k_ternary_eval_dp4a<<<n_samples, T_BLOCK_SIZE>>>(
        n_samples, d_x, d_w1, d_w2, d_w3, d_rs1, d_rs2, d_rs3, d_b1, d_b2, d_b3, d_logits);
    CUDA_CHECK(cudaGetLastError(), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaDeviceSynchronize(), out->last_cuda_error, cleanup);

    for (int r = 0; r < bench_repeats; ++r) {
        CUDA_CHECK(cudaEventRecord(ev_start, 0), out->last_cuda_error, cleanup);
        k_ternary_eval_dp4a<<<n_samples, T_BLOCK_SIZE>>>(
            n_samples, d_x, d_w1, d_w2, d_w3, d_rs1, d_rs2, d_rs3, d_b1, d_b2, d_b3, d_logits);
        CUDA_CHECK(cudaEventRecord(ev_stop, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventSynchronize(ev_stop), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaGetLastError(), out->last_cuda_error, cleanup);
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), out->last_cuda_error, cleanup);
        samples[r] = (double)ms * 1000.0;
    }
    qsort(samples, (size_t)bench_repeats, sizeof(double), cmp_double);
    sum = 0.0;
    for (int r = 0; r < bench_repeats; ++r) sum += samples[r];
    p99_idx = (int)(0.99 * (double)bench_repeats);
    if (p99_idx >= bench_repeats) p99_idx = bench_repeats - 1;

    CUDA_CHECK(cudaMemcpy(out_logits, d_logits, (size_t)n_samples * T_OUT * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    compute_loss_acc(n_samples, out_logits, y, &out->loss, &out->accuracy, &out->nan_or_inf_count);
    out->avg_us = sum / (double)bench_repeats;
    out->p99_us = samples[p99_idx];
    out->max_us = samples[bench_repeats - 1];
    out->inferences_per_sec = (out->avg_us > 0.0) ? ((double)n_samples * 1e6 / out->avg_us) : 0.0;
    out->ok = (out->nan_or_inf_count == 0) ? 1 : 0;
    rc = out->ok ? 0 : -4;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    if (d_x) cudaFree(d_x);
    if (d_w1) cudaFree(d_w1);
    if (d_w2) cudaFree(d_w2);
    if (d_w3) cudaFree(d_w3);
    if (d_rs1) cudaFree(d_rs1);
    if (d_rs2) cudaFree(d_rs2);
    if (d_rs3) cudaFree(d_rs3);
    if (d_b1) cudaFree(d_b1);
    if (d_b2) cudaFree(d_b2);
    if (d_b3) cudaFree(d_b3);
    if (d_logits) cudaFree(d_logits);
    free(samples);
    return rc;
}

int ternary_bench_stream_dp4a(int repeats, TStreamResult* out) {
    if (!out || repeats <= 0) return -1;
    memset(out, 0, sizeof(TStreamResult));
    const int rows = 8192;
    const int cols = 8192;
    const int n_bufs = 16;
    const size_t n_weights = (size_t)rows * (size_t)cols;
    const size_t bpb = (n_weights / 16) * sizeof(uint32_t);
    out->rows = rows;
    out->cols = cols;
    out->repeats = repeats;
    out->pool_bytes = (unsigned long long)bpb * (unsigned long long)n_bufs;

    uint32_t* h_w = (uint32_t*)calloc(n_weights / 16, sizeof(uint32_t));
    int8_t* h_xq = (int8_t*)malloc((size_t)cols * sizeof(int8_t));
    float* h_y = (float*)malloc((size_t)rows * sizeof(float));
    double* samples = (double*)calloc((size_t)repeats, sizeof(double));
    void* d_bufs[16] = {0};
    int8_t* d_xq = NULL;
    float* d_y = NULL;
    cudaEvent_t ev_start = NULL, ev_stop = NULL;
    uint32_t s = 0x158B17E1u;
    double sum = 0.0, sec = 0.0;
    int p99_idx = 0, bad = 0, rc = -1;

    if (!h_w || !h_xq || !h_y || !samples) goto cleanup;
    for (size_t i = 0; i < n_weights / 16; ++i) {
        s = mix32(s + (uint32_t)i);
        uint32_t w = 0u;
        for (int k = 0; k < 16; ++k) {
            uint32_t c = (s >> (k * 2)) & 3u;
            if (c == 3u) c = 0u;
            w |= (c << (k * 2));
        }
        h_w[i] = w;
    }
    for (int i = 0; i < cols; ++i) {
        s = mix32(s + (uint32_t)i);
        h_xq[i] = (int8_t)((int)(s & 0x7Fu) - 63);
    }

    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)cols * sizeof(int8_t)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)rows * sizeof(float)), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaMemcpy(d_xq, h_xq, (size_t)cols * sizeof(int8_t), cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    for (int bi = 0; bi < n_bufs; ++bi) {
        CUDA_CHECK(cudaMalloc(&d_bufs[bi], bpb), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_bufs[bi], h_w, bpb, cudaMemcpyHostToDevice), out->last_cuda_error, cleanup);
    }
    CUDA_CHECK(cudaEventCreate(&ev_start), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaEventCreate(&ev_stop), out->last_cuda_error, cleanup);

    k_stream_i2s_dp4a<<<rows / 8, T_BLOCK_SIZE>>>((const uint32_t*)d_bufs[0], (const int32_t*)d_xq, 0.001f, d_y, rows, cols);
    CUDA_CHECK(cudaGetLastError(), out->last_cuda_error, cleanup);
    CUDA_CHECK(cudaDeviceSynchronize(), out->last_cuda_error, cleanup);

    for (int r = 0; r < repeats; ++r) {
        int bi = r % n_bufs;
        CUDA_CHECK(cudaEventRecord(ev_start, 0), out->last_cuda_error, cleanup);
        k_stream_i2s_dp4a<<<rows / 8, T_BLOCK_SIZE>>>((const uint32_t*)d_bufs[bi], (const int32_t*)d_xq, 0.001f, d_y, rows, cols);
        CUDA_CHECK(cudaEventRecord(ev_stop, 0), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaEventSynchronize(ev_stop), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaGetLastError(), out->last_cuda_error, cleanup);
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop), out->last_cuda_error, cleanup);
        samples[r] = (double)ms * 1000.0;
    }
    CUDA_CHECK(cudaMemcpy(h_y, d_y, (size_t)rows * sizeof(float), cudaMemcpyDeviceToHost), out->last_cuda_error, cleanup);
    for (int i = 0; i < rows; ++i) if (!isfinite(h_y[i])) bad++;

    qsort(samples, (size_t)repeats, sizeof(double), cmp_double);
    sum = 0.0;
    for (int r = 0; r < repeats; ++r) sum += samples[r];
    p99_idx = (int)(0.99 * (double)repeats);
    if (p99_idx >= repeats) p99_idx = repeats - 1;
    out->avg_us = sum / (double)repeats;
    out->p99_us = samples[p99_idx];
    out->max_us = samples[repeats - 1];
    sec = out->avg_us * 1e-6;
    if (sec > 0.0) {
        out->gb_per_s = ((double)bpb / 1e9) / sec;
        out->gw_per_s = ((double)n_weights / 1e9) / sec;
    }
    out->nan_or_inf_count = bad;
    out->ok = (bad == 0) ? 1 : 0;
    rc = out->ok ? 0 : -4;

cleanup:
    if (ev_start) cudaEventDestroy(ev_start);
    if (ev_stop) cudaEventDestroy(ev_stop);
    for (int bi = 0; bi < n_bufs; ++bi) if (d_bufs[bi]) cudaFree(d_bufs[bi]);
    if (d_xq) cudaFree(d_xq);
    if (d_y) cudaFree(d_y);
    free(h_w);
    free(h_xq);
    free(h_y);
    free(samples);
    return rc;
}

} // extern "C"
