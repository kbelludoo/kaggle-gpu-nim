// ============================================================================
// tft_kernels.cu — Julgadora ternária de TFT nascendo ternária na GPU.
//
// Contratos P0 (mesmos do treinador residente):
//   - Pesos existem SOMENTE como trits I2_S (2 bits/peso, -1/0/+1).
//     Zero buffer de peso float, zero Adam FP32, sem rede float de
//     comparação.
//   - Variantes do residente: A = trit 2b + acumulador int8
//     (10 bits/peso no treino, thA = clamp(round(56*penalty),1,112));
//     B = trit 2b + acumulador int4 (6 bits/peso, thB =
//     clamp(round(6*penalty),1,7)). Na varredura sintética os picos
//     foram A penalty=1.5 e B penalty=0.75; no TFT a escolha é por
//     validação (--sweep do runner).
//   - Forward e backward via __dp4a (W1.58A8): ativações e deltas
//     quantizados int8, gradiente de peso via dp4a no eixo do lote.
//   - Escalas fixas declaradas (escala1=0.12, escala2=0.04) e biases
//     FP32 são os únicos floats por camada, declarados à parte dos
//     pesos. Bias treina por SGD sobre a média do lote.
//   - Loss par a par dentro do lobby (28 pares/partida, peso maior
//     quando o vencedor ficou no topo) + termo top4 (peso 0.25) sobre
//     a mesma força escalar. Rótulo = colocação real, sem professor.
//   - Validação a cada época com snapshot dos melhores trits e parada
//     antecipada por paciência (mesma régua do pipeline CPU).
//   - 100% dos retornos cudaError_t verificados e propagados.
// ============================================================================

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <vector>

#define TFT_ESCALA1 0.12f
#define TFT_ESCALA2 0.04f
#define TFT_TOP4_PESO 0.25f
#define TFT_BLOCK 256

#define CUDA_CHECK(expr, err_field, cleanup_label)                             \
    do {                                                                       \
        cudaError_t _err = (expr);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "[tft] CUDA erro %d (%s) em %s:%d: %s\n",          \
                    (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__,   \
                    #expr);                                                    \
            (err_field) = (int)_err;                                           \
            goto cleanup_label;                                                \
        }                                                                      \
    } while (0)

extern "C" {

typedef struct {
    int ok;
    int epochs_run;
    int best_epoch;
    int nan_or_inf_count;
    unsigned long long trit_flips_total;
    double best_val_pairs;
    double final_train_loss;
    double train_ms;
    int cc_major;
    int cc_minor;
    int sm_count;
    int last_cuda_error;
    char gpu_name[64];
} TftResult;

// xq: [nBoards * D] int8 (valor*16), placement: [nBoards] uint8.
// Tabuleiros na ordem treino, validação, teste; 8 por partida.
// w1Row/w2Row/b1/b2 entram com a inicialização e saem com os trits
// da melhor época de validação.
int tft_train(
    int D, int H,
    int n_train_matches, int n_val_matches, int n_boards,
    int epochs, int batch_matches, int patience,
    int variant, float penalty, unsigned int seed,
    const int8_t* xq, const uint8_t* placement,
    uint32_t* w1_row, uint32_t* w2_row,
    float* b1, float* b2,
    TftResult* out);

} // extern "C"

// ----------------------------------------------------------------------------
// Helpers (mesmos do ternary_train_kernels.cu)
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__ float round_half_away(float v) {
    return (v >= 0.0f) ? floorf(v + 0.5f) : ceilf(v - 0.5f);
}

__host__ __device__ __forceinline__ int8_t quant_i8_sym(float v) {
    int q = (int)round_half_away(v);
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

__host__ __device__ __forceinline__ int decode_trit(uint32_t word, int lane) {
    uint32_t c = (word >> (lane * 2)) & 3u;
    return (c == 1u) ? 1 : ((c == 2u) ? -1 : 0);
}

__host__ __device__ __forceinline__ uint32_t encode_trit(int t) {
    return (t > 0) ? 1u : ((t < 0) ? 2u : 0u);
}

__host__ __device__ __forceinline__ int get_int4(const uint8_t* packed, int idx) {
    uint8_t byte_v = packed[idx >> 1];
    uint32_t nib = (idx & 1) ? (byte_v >> 4) : (byte_v & 0x0Fu);
    return (nib & 8u) ? ((int)nib - 16) : (int)nib;
}

__device__ __forceinline__ int32_t dp4a_i2s_row(
    const uint32_t* __restrict__ w_u, const int8_t* __restrict__ x,
    int cols) {
    const int32_t* x_i32 = (const int32_t*)x;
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

__device__ __forceinline__ int32_t dp4a_batch(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b, int batch) {
    const int32_t* a32 = (const int32_t*)a;
    const int32_t* b32 = (const int32_t*)b;
    int32_t acc = 0;
    int n = batch / 4;
    #pragma unroll 4
    for (int k = 0; k < n; ++k) acc = __dp4a(a32[k], b32[k], acc);
    return acc;
}

__device__ __forceinline__ float sigmoidf_stable(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float softplusf_stable(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// Atualização variante B de 1 peso (espelho de atualizarAcumuladorB
// em tft_common.nim). Retorna 1 se o trit virou.
__device__ __forceinline__ int update_b_one(
    int* acc_io, int* trit_io, float g_norm, int stage, int step,
    int th_b) {
    float ganho = (stage == 0) ? 2.0f : ((stage == 1) ? 1.0f : 0.5f);
    int teto = (stage == 0) ? 3 : 2;
    int g_int = (int)round_half_away(g_norm * ganho);
    if (g_int > teto) g_int = teto;
    if (g_int < -teto) g_int = -teto;
    int a = *acc_io;
    int t = *trit_io;
    int old_t = t;
    if ((step & 3) == 0) {
        if (a > 0) a -= 1;
        else if (a < 0) a += 1;
    }
    a -= g_int;
    if (a >= th_b && t < 1) {
        t += 1;
        a -= th_b;
    } else if (a <= -th_b && t > -1) {
        t -= 1;
        a += th_b;
    }
    if (a > 7) a = 7;
    if (a < -7) a = -7;
    *acc_io = a;
    *trit_io = t;
    return (t != old_t) ? 1 : 0;
}

// Atualização variante A de 1 peso (mesma regra do residente:
// ganho 10/5/2 por estágio, teto 32, decaimento 31/32 por passo).
__device__ __forceinline__ int update_a_one(
    int* acc_io, int* trit_io, float g_norm, int stage, int th_a) {
    int ganho = (stage == 0) ? 10 : ((stage == 1) ? 5 : 2);
    int g_int = (int)round_half_away(g_norm * (float)ganho);
    if (g_int > 32) g_int = 32;
    if (g_int < -32) g_int = -32;
    int a = *acc_io;
    int t = *trit_io;
    int old_t = t;
    a = (a * 31) / 32 - g_int;
    if (a >= th_a && t < 1) {
        t += 1;
        a -= th_a;
    } else if (a <= -th_a && t > -1) {
        t -= 1;
        a += th_a;
    }
    if (a > 127) a = 127;
    if (a < -127) a = -127;
    *acc_io = a;
    *trit_io = t;
    return (t != old_t) ? 1 : 0;
}

// ----------------------------------------------------------------------------
// Kernels de um passo
// ----------------------------------------------------------------------------
__global__ void k_board_idx(const int* __restrict__ order, int n_train,
                            int step, int batch_matches,
                            int* __restrict__ board_idx) {
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= batch_matches) return;
    int m = order[(step * batch_matches + j) % n_train];
    for (int b = 0; b < 8; ++b) board_idx[j * 8 + b] = m * 8 + b;
}

__global__ void k_forward1(const int8_t* __restrict__ xq,
                           const int* __restrict__ board_idx,
                           const uint32_t* __restrict__ w1,
                           const float* __restrict__ b1,
                           int D, int H, int B,
                           int8_t* __restrict__ a1q,
                           int8_t* __restrict__ a1q_t) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= B * H) return;
    int b = tid / H;
    int h = tid - b * H;
    int board = board_idx[b];
    int32_t dot = dp4a_i2s_row(w1 + (size_t)h * (D / 16),
                               xq + (size_t)board * D, D);
    float pre = b1[h] + (float)dot * (TFT_ESCALA1 / 16.0f);
    float a = tanhf(pre);
    int8_t q = quant_i8_sym(a * 32.0f);
    a1q[tid] = q;
    a1q_t[h * B + b] = q;
}

__global__ void k_force(const int8_t* __restrict__ a1q,
                        const uint32_t* __restrict__ w2,
                        const float* __restrict__ b2,
                        int H, int B, float* __restrict__ force) {
    int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B) return;
    int32_t dot = dp4a_i2s_row(w2, a1q + (size_t)b * H, H);
    force[b] = b2[0] + (float)dot * (TFT_ESCALA2 / 32.0f);
}

__global__ void k_pair_grad(const float* __restrict__ force,
                            const uint8_t* __restrict__ placement,
                            const int* __restrict__ board_idx,
                            int batch_matches,
                            float* __restrict__ dz2,
                            int8_t* __restrict__ dz2q,
                            float* __restrict__ loss_match) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int B = batch_matches * 8;
    if (tid >= B) return;
    int j = tid / 8;
    int bb = tid - j * 8;
    float f[8];
    int p[8];
    for (int o = 0; o < 8; ++o) {
        f[o] = force[j * 8 + o];
        p[o] = (int)placement[board_idx[j * 8 + o]];
    }
    float dz = 0.0f;
    for (int o = 0; o < 8; ++o) {
        if (o == bb) continue;
        if (p[bb] < p[o]) {
            float w = 1.0f + 0.5f * (float)(8 - p[bb]) / 7.0f;
            dz -= (w / 28.0f) * sigmoidf_stable(-(f[bb] - f[o]));
        } else if (p[o] < p[bb]) {
            float w = 1.0f + 0.5f * (float)(8 - p[o]) / 7.0f;
            dz += (w / 28.0f) * sigmoidf_stable(-(f[o] - f[bb]));
        }
    }
    float y = (p[bb] <= 4) ? 1.0f : 0.0f;
    dz += TFT_TOP4_PESO * (sigmoidf_stable(f[bb]) - y) / 8.0f;
    dz2[tid] = dz;
    dz2q[tid] = quant_i8_sym(dz * 512.0f);
    if (bb == 0) {
        float loss = 0.0f;
        for (int a = 0; a < 8; ++a) {
            for (int o = 0; o < 8; ++o) {
                if (p[a] < p[o]) {
                    float w = 1.0f + 0.5f * (float)(8 - p[a]) / 7.0f;
                    loss += w * softplusf_stable(-(f[a] - f[o])) / 28.0f;
                }
            }
            float ya = (p[a] <= 4) ? 1.0f : 0.0f;
            float pa = sigmoidf_stable(f[a]);
            if (pa < 1e-7f) pa = 1e-7f;
            if (pa > 1.0f - 1e-7f) pa = 1.0f - 1e-7f;
            loss += TFT_TOP4_PESO *
                    (-(ya * logf(pa) + (1.0f - ya) * logf(1.0f - pa))) / 8.0f;
        }
        loss_match[j] = loss;
    }
}

__global__ void k_backward1(const float* __restrict__ dz2,
                            const uint32_t* __restrict__ w2,
                            const int8_t* __restrict__ a1q,
                            int H, int B,
                            float* __restrict__ dz1,
                            int8_t* __restrict__ dz1q_t) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= B * H) return;
    int b = tid / H;
    int h = tid - b * H;
    int trit2 = decode_trit(w2[h >> 4], h & 15);
    float a = (float)a1q[tid] / 32.0f;
    float dz = dz2[b] * TFT_ESCALA2 * (float)trit2 * (1.0f - a * a);
    dz1[tid] = dz;
    dz1q_t[h * B + b] = quant_i8_sym(dz * 8192.0f);
}

__global__ void k_transpose_x(const int8_t* __restrict__ xq,
                              const int* __restrict__ board_idx,
                              int D, int B, int8_t* __restrict__ xq_t) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= D * B) return;
    int b = tid / D;
    int i = tid - b * D;
    xq_t[i * B + b] = xq[(size_t)board_idx[b] * D + i];
}

__global__ void k_grad1(const int8_t* __restrict__ dz1q_t,
                        const int8_t* __restrict__ xq_t,
                        int H, int D, int B,
                        int32_t* __restrict__ g1,
                        float* __restrict__ mean_abs_acc) {
    __shared__ float sdata[TFT_BLOCK];
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    float local = 0.0f;
    if (tid < H * D) {
        int h = tid / D;
        int i = tid - h * D;
        int32_t g = dp4a_batch(dz1q_t + (size_t)h * B,
                               xq_t + (size_t)i * B, B);
        g1[tid] = g;
        local = (float)(g < 0 ? -g : g);
    }
    sdata[threadIdx.x] = local;
    __syncthreads();
    for (int off = TFT_BLOCK / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off)
            sdata[threadIdx.x] += sdata[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(mean_abs_acc, sdata[0]);
}

__global__ void k_grad2(const int8_t* __restrict__ dz2q,
                        const int8_t* __restrict__ a1q_t,
                        int H, int B,
                        int32_t* __restrict__ g2,
                        float* __restrict__ mean_abs_acc) {
    __shared__ float sdata[TFT_BLOCK];
    int h = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    float local = 0.0f;
    if (h < H) {
        int32_t g = dp4a_batch(dz2q, a1q_t + (size_t)h * B, B);
        g2[h] = g;
        local = (float)(g < 0 ? -g : g);
    }
    sdata[threadIdx.x] = local;
    __syncthreads();
    for (int off = TFT_BLOCK / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off)
            sdata[threadIdx.x] += sdata[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(mean_abs_acc, sdata[0]);
}

// Uma thread por word I2_S (16 pesos consecutivos, dono exclusivo
// dos bytes do acumulador: 16 bytes int8 na variante A, 8 bytes
// int4 empacotados na variante B).
__global__ void k_update(const int32_t* __restrict__ g,
                         const float* __restrict__ mean_abs_acc,
                         int n_weights, int stage, int step, int variant,
                         int th,
                         uint32_t* __restrict__ w_row,
                         int8_t* __restrict__ acc_i8,
                         uint8_t* __restrict__ acc_i4,
                         unsigned long long* __restrict__ flips) {
    __shared__ unsigned int sdata[TFT_BLOCK];
    int word = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    unsigned int local = 0;
    if (word * 16 < n_weights) {
        float mean_abs = *mean_abs_acc / (float)n_weights;
        float denom = (mean_abs > 1.0f) ? mean_abs : 1.0f;
        uint32_t old_w = w_row[word];
        uint32_t new_w = 0u;
        for (int k = 0; k < 16; ++k) {
            int flat = word * 16 + k;
            float g_norm = (float)g[flat] / denom;
            if (g_norm > 3.0f) g_norm = 3.0f;
            if (g_norm < -3.0f) g_norm = -3.0f;
            int trit = decode_trit(old_w, k);
            if (variant == 0) {
                int acc = (int)acc_i8[flat];
                local += (unsigned int)update_a_one(&acc, &trit, g_norm,
                                                    stage, th);
                acc_i8[flat] = (int8_t)acc;
            } else {
                int acc = get_int4(acc_i4, flat);
                local += (unsigned int)update_b_one(&acc, &trit, g_norm,
                                                    stage, step, th);
                if ((k & 1) == 0) {
                    acc_i4[flat >> 1] = (uint8_t)((uint32_t)acc & 0x0Fu);
                } else {
                    uint8_t prev = acc_i4[flat >> 1] & 0x0Fu;
                    acc_i4[flat >> 1] =
                        (uint8_t)(prev | (((uint32_t)acc & 0x0Fu) << 4));
                }
            }
            new_w |= (encode_trit(trit) << (k * 2));
        }
        w_row[word] = new_w;
    }
    sdata[threadIdx.x] = local;
    __syncthreads();
    for (int off = TFT_BLOCK / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off)
            sdata[threadIdx.x] += sdata[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0 && sdata[0] > 0)
        atomicAdd(flips, (unsigned long long)sdata[0]);
}

__global__ void k_bias(const float* __restrict__ dz1,
                       const float* __restrict__ dz2,
                       float* __restrict__ b1, float* __restrict__ b2,
                       int H, int B, int stage) {
    float lr_b = (stage == 0) ? 0.5f : ((stage == 1) ? 0.25f : 0.125f);
    int h = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (h < H) {
        float sum = 0.0f;
        for (int b = 0; b < B; ++b) sum += dz1[b * H + h];
        b1[h] -= lr_b * sum / (float)B;
    }
    if (h == 0) {
        float sum = 0.0f;
        for (int b = 0; b < B; ++b) sum += dz2[b];
        b2[0] -= 0.25f * sum / (float)B;
    }
}

// ----------------------------------------------------------------------------
// Avaliação (validação a cada época)
// ----------------------------------------------------------------------------
__global__ void k_eval_forward1(const int8_t* __restrict__ xq,
                                int board_offset, int n_boards,
                                const uint32_t* __restrict__ w1,
                                const float* __restrict__ b1,
                                int D, int H, int8_t* __restrict__ a1q) {
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= n_boards * H) return;
    int b = tid / H;
    int h = tid - b * H;
    int32_t dot = dp4a_i2s_row(w1 + (size_t)h * (D / 16),
                               xq + (size_t)(board_offset + b) * D, D);
    float pre = b1[h] + (float)dot * (TFT_ESCALA1 / 16.0f);
    a1q[tid] = quant_i8_sym(tanhf(pre) * 32.0f);
}

static int blocks_for(int n) {
    return (n + TFT_BLOCK - 1) / TFT_BLOCK;
}

static uint64_t rng_next(uint64_t* s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

extern "C" int tft_train(
    int D, int H,
    int n_train_matches, int n_val_matches, int n_boards,
    int epochs, int batch_matches, int patience,
    int variant, float penalty, unsigned int seed,
    const int8_t* xq, const uint8_t* placement,
    uint32_t* w1_row, uint32_t* w2_row,
    float* b1, float* b2,
    TftResult* out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (D <= 0 || D % 16 != 0 || H <= 0 || H % 16 != 0 ||
        n_train_matches <= 0 || n_val_matches <= 0 ||
        n_boards < (n_train_matches + n_val_matches) * 8 ||
        epochs <= 0 || batch_matches <= 0 || batch_matches > 64 ||
        patience <= 0 || (variant != 0 && variant != 1) ||
        !(penalty > 0.0f) || !isfinite(penalty) ||
        !xq || !placement || !w1_row || !w2_row || !b1 || !b2) {
        out->last_cuda_error = -2;
        return -2;
    }
    // variant 0 = A (int8), 1 = B (int4), como no residente.
    int th = (variant == 0)
                 ? (int)round_half_away(56.0f * penalty)
                 : (int)round_half_away(6.0f * penalty);
    int th_max = (variant == 0) ? 112 : 7;
    if (th < 1) th = 1;
    if (th > th_max) th = th_max;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0), out->last_cuda_error,
               fail_early);
    out->cc_major = prop.major;
    out->cc_minor = prop.minor;
    out->sm_count = prop.multiProcessorCount;
    strncpy(out->gpu_name, prop.name, sizeof(out->gpu_name) - 1);

    {
        const int B = batch_matches * 8;
        const int n_w1 = H * D;
        const int n_val_boards = n_val_matches * 8;
        const int val_offset = n_train_matches * 8;
        const int steps_per_epoch =
            (n_train_matches + batch_matches - 1) / batch_matches;

        int8_t* d_xq = NULL;
        uint8_t* d_place = NULL;
        uint32_t* d_w1 = NULL;
        uint32_t* d_w2 = NULL;
        float* d_b1 = NULL;
        float* d_b2 = NULL;
        uint8_t* d_acc1_i4 = NULL;
        uint8_t* d_acc2_i4 = NULL;
        int8_t* d_acc1_i8 = NULL;
        int8_t* d_acc2_i8 = NULL;
        int* d_order = NULL;
        int* d_board_idx = NULL;
        int8_t* d_a1q = NULL;
        int8_t* d_a1q_t = NULL;
        int8_t* d_xq_t = NULL;
        int8_t* d_dz1q_t = NULL;
        int8_t* d_dz2q = NULL;
        float* d_force = NULL;
        float* d_dz2 = NULL;
        float* d_dz1 = NULL;
        float* d_loss = NULL;
        int32_t* d_g1 = NULL;
        int32_t* d_g2 = NULL;
        float* d_mean_abs = NULL;
        unsigned long long* d_flips = NULL;
        int8_t* d_eval_a1q = NULL;
        float* d_eval_force = NULL;

        std::vector<int> order(n_train_matches);
        for (int i = 0; i < n_train_matches; ++i) order[i] = i;
        std::vector<float> val_force(n_val_boards);
        std::vector<float> epoch_loss(steps_per_epoch * batch_matches);
        std::vector<uint32_t> best_w1(w1_row, w1_row + n_w1 / 16);
        std::vector<uint32_t> best_w2(w2_row, w2_row + H / 16);
        std::vector<float> best_b1(b1, b1 + H);
        float best_b2 = b2[0];
        double best_val = -1.0;
        int best_epoch = 0;
        int sem_melhora = 0;
        int epochs_run = 0;
        double final_loss = 0.0;
        int nan_count = 0;
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)seed;

        CUDA_CHECK(cudaMalloc(&d_xq, (size_t)n_boards * D),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_place, n_boards),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_w1, (size_t)(n_w1 / 16) * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_w2, (size_t)(H / 16) * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_b1, (size_t)H * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_b2, 4), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_acc1_i4, (size_t)n_w1 / 2),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_acc2_i4, (size_t)H / 2),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_acc1_i8, (size_t)n_w1),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_acc2_i8, (size_t)H),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_order, (size_t)n_train_matches * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_board_idx, (size_t)B * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_a1q, (size_t)B * H),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_a1q_t, (size_t)H * B),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_xq_t, (size_t)D * B),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_dz1q_t, (size_t)H * B),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_dz2q, B), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_force, (size_t)B * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_dz2, (size_t)B * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_dz1, (size_t)B * H * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_loss,
                              (size_t)steps_per_epoch * batch_matches * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_g1, (size_t)n_w1 * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_g2, (size_t)H * 4),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_mean_abs, 8),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_flips, 8), out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_eval_a1q, (size_t)n_val_boards * H),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMalloc(&d_eval_force, (size_t)n_val_boards * 4),
                   out->last_cuda_error, cleanup);

        CUDA_CHECK(cudaMemcpy(d_xq, xq, (size_t)n_boards * D,
                              cudaMemcpyHostToDevice),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_place, placement, n_boards,
                              cudaMemcpyHostToDevice),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_w1, w1_row, (size_t)(n_w1 / 16) * 4,
                              cudaMemcpyHostToDevice),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_w2, w2_row, (size_t)(H / 16) * 4,
                              cudaMemcpyHostToDevice),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_b1, b1, (size_t)H * 4,
                              cudaMemcpyHostToDevice),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemcpy(d_b2, b2, 4, cudaMemcpyHostToDevice),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemset(d_acc1_i4, 0, (size_t)n_w1 / 2),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemset(d_acc2_i4, 0, (size_t)H / 2),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemset(d_acc1_i8, 0, (size_t)n_w1),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemset(d_acc2_i8, 0, (size_t)H),
                   out->last_cuda_error, cleanup);
        CUDA_CHECK(cudaMemset(d_flips, 0, 8),
                   out->last_cuda_error, cleanup);

        {
            auto t0 = std::chrono::steady_clock::now();
            int global_step = 0;
            for (int epoch = 1; epoch <= epochs; ++epoch) {
                epochs_run = epoch;
                int stage = (epoch * 10 < epochs * 5)
                                ? 0
                                : ((epoch * 10 < epochs * 8) ? 1 : 2);
                for (int i = n_train_matches - 1; i > 0; --i) {
                    int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
                    int tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
                CUDA_CHECK(cudaMemcpy(d_order, order.data(),
                                      (size_t)n_train_matches * 4,
                                      cudaMemcpyHostToDevice),
                           out->last_cuda_error, cleanup);
                for (int step = 0; step < steps_per_epoch; ++step) {
                    k_board_idx<<<blocks_for(batch_matches), TFT_BLOCK>>>(
                        d_order, n_train_matches, step, batch_matches,
                        d_board_idx);
                    k_forward1<<<blocks_for(B * H), TFT_BLOCK>>>(
                        d_xq, d_board_idx, d_w1, d_b1, D, H, B, d_a1q,
                        d_a1q_t);
                    k_force<<<blocks_for(B), TFT_BLOCK>>>(d_a1q, d_w2, d_b2,
                                                          H, B, d_force);
                    k_pair_grad<<<blocks_for(B), TFT_BLOCK>>>(
                        d_force, d_place, d_board_idx, batch_matches, d_dz2,
                        d_dz2q, d_loss + step * batch_matches);
                    k_backward1<<<blocks_for(B * H), TFT_BLOCK>>>(
                        d_dz2, d_w2, d_a1q, H, B, d_dz1, d_dz1q_t);
                    k_transpose_x<<<blocks_for(D * B), TFT_BLOCK>>>(
                        d_xq, d_board_idx, D, B, d_xq_t);
                    CUDA_CHECK(cudaMemset(d_mean_abs, 0, 8),
                               out->last_cuda_error, cleanup);
                    k_grad1<<<blocks_for(n_w1), TFT_BLOCK>>>(
                        d_dz1q_t, d_xq_t, H, D, B, d_g1, d_mean_abs);
                    k_grad2<<<blocks_for(H), TFT_BLOCK>>>(
                        d_dz2q, d_a1q_t, H, B, d_g2, d_mean_abs + 1);
                    k_update<<<blocks_for(n_w1 / 16), TFT_BLOCK>>>(
                        d_g1, d_mean_abs, n_w1, stage, global_step,
                        variant, th, d_w1, d_acc1_i8, d_acc1_i4, d_flips);
                    k_update<<<blocks_for(H / 16), TFT_BLOCK>>>(
                        d_g2, d_mean_abs + 1, H, stage, global_step,
                        variant, th, d_w2, d_acc2_i8, d_acc2_i4, d_flips);
                    k_bias<<<blocks_for(H), TFT_BLOCK>>>(d_dz1, d_dz2, d_b1,
                                                         d_b2, H, B, stage);
                    ++global_step;
                }
                CUDA_CHECK(cudaGetLastError(), out->last_cuda_error,
                           cleanup);
                CUDA_CHECK(cudaMemcpy(epoch_loss.data(), d_loss,
                                      epoch_loss.size() * 4,
                                      cudaMemcpyDeviceToHost),
                           out->last_cuda_error, cleanup);
                double loss_sum = 0.0;
                for (float v : epoch_loss) loss_sum += (double)v;
                final_loss = loss_sum / (double)epoch_loss.size();

                // Validação: pares do mesmo lobby.
                k_eval_forward1<<<blocks_for(n_val_boards * H),
                                  TFT_BLOCK>>>(
                    d_xq, val_offset, n_val_boards, d_w1, d_b1, D, H,
                    d_eval_a1q);
                k_force<<<blocks_for(n_val_boards), TFT_BLOCK>>>(
                    d_eval_a1q, d_w2, d_b2, H, n_val_boards, d_eval_force);
                CUDA_CHECK(cudaGetLastError(), out->last_cuda_error,
                           cleanup);
                CUDA_CHECK(cudaMemcpy(val_force.data(), d_eval_force,
                                      (size_t)n_val_boards * 4,
                                      cudaMemcpyDeviceToHost),
                           out->last_cuda_error, cleanup);
                double acertos = 0.0;
                double pares = 0.0;
                for (int m = 0; m < n_val_matches; ++m) {
                    for (int a = 0; a < 8; ++a) {
                        float fa = val_force[m * 8 + a];
                        if (!isfinite(fa)) ++nan_count;
                        int pa = placement[val_offset + m * 8 + a];
                        for (int b = 0; b < 8; ++b) {
                            int pb = placement[val_offset + m * 8 + b];
                            if (pa < pb) {
                                pares += 1.0;
                                float fb = val_force[m * 8 + b];
                                if (fa > fb) acertos += 1.0;
                                else if (fa == fb) acertos += 0.5;
                            }
                        }
                    }
                }
                double val_pairs = (pares > 0.0) ? acertos / pares : 0.0;
                printf("[tft] epoca %d/%d stage=%d loss=%.4f "
                       "val_pares=%.1f%%\n",
                       epoch, epochs, stage, final_loss,
                       val_pairs * 100.0);
                fflush(stdout);
                if (val_pairs > best_val + 1e-9) {
                    best_val = val_pairs;
                    best_epoch = epoch;
                    sem_melhora = 0;
                    CUDA_CHECK(cudaMemcpy(best_w1.data(), d_w1,
                                          (size_t)(n_w1 / 16) * 4,
                                          cudaMemcpyDeviceToHost),
                               out->last_cuda_error, cleanup);
                    CUDA_CHECK(cudaMemcpy(best_w2.data(), d_w2,
                                          (size_t)(H / 16) * 4,
                                          cudaMemcpyDeviceToHost),
                               out->last_cuda_error, cleanup);
                    CUDA_CHECK(cudaMemcpy(best_b1.data(), d_b1,
                                          (size_t)H * 4,
                                          cudaMemcpyDeviceToHost),
                               out->last_cuda_error, cleanup);
                    CUDA_CHECK(cudaMemcpy(&best_b2, d_b2, 4,
                                          cudaMemcpyDeviceToHost),
                               out->last_cuda_error, cleanup);
                } else {
                    ++sem_melhora;
                    if (sem_melhora >= patience) break;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            out->train_ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        memcpy(w1_row, best_w1.data(), (size_t)(n_w1 / 16) * 4);
        memcpy(w2_row, best_w2.data(), (size_t)(H / 16) * 4);
        memcpy(b1, best_b1.data(), (size_t)H * 4);
        b2[0] = best_b2;
        out->epochs_run = epochs_run;
        out->best_epoch = best_epoch;
        out->best_val_pairs = (best_val < 0.0) ? 0.0 : best_val;
        out->final_train_loss = final_loss;
        out->nan_or_inf_count = nan_count;
        CUDA_CHECK(cudaMemcpy(&out->trit_flips_total, d_flips, 8,
                              cudaMemcpyDeviceToHost),
                   out->last_cuda_error, cleanup);
        out->ok = (nan_count == 0 && best_epoch > 0) ? 1 : 0;

    cleanup:
        if (d_xq) cudaFree(d_xq);
        if (d_place) cudaFree(d_place);
        if (d_w1) cudaFree(d_w1);
        if (d_w2) cudaFree(d_w2);
        if (d_b1) cudaFree(d_b1);
        if (d_b2) cudaFree(d_b2);
        if (d_acc1_i4) cudaFree(d_acc1_i4);
        if (d_acc2_i4) cudaFree(d_acc2_i4);
        if (d_acc1_i8) cudaFree(d_acc1_i8);
        if (d_acc2_i8) cudaFree(d_acc2_i8);
        if (d_order) cudaFree(d_order);
        if (d_board_idx) cudaFree(d_board_idx);
        if (d_a1q) cudaFree(d_a1q);
        if (d_a1q_t) cudaFree(d_a1q_t);
        if (d_xq_t) cudaFree(d_xq_t);
        if (d_dz1q_t) cudaFree(d_dz1q_t);
        if (d_dz2q) cudaFree(d_dz2q);
        if (d_force) cudaFree(d_force);
        if (d_dz2) cudaFree(d_dz2);
        if (d_dz1) cudaFree(d_dz1);
        if (d_loss) cudaFree(d_loss);
        if (d_g1) cudaFree(d_g1);
        if (d_g2) cudaFree(d_g2);
        if (d_mean_abs) cudaFree(d_mean_abs);
        if (d_flips) cudaFree(d_flips);
        if (d_eval_a1q) cudaFree(d_eval_a1q);
        if (d_eval_force) cudaFree(d_eval_force);
        return out->ok ? 0 : (out->last_cuda_error != 0
                                  ? out->last_cuda_error
                                  : -3);
    }

fail_early:
    return out->last_cuda_error != 0 ? out->last_cuda_error : -3;
}
