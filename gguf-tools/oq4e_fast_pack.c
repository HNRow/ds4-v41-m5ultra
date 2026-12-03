/*
 * Fast multi-threaded C11 packer for converting local MLX oQ4e-mtp safetensors
 * directly into DwarfStar DeepSeek-V4.1-Flash MXFP4 / Q8_0 / F16 / Engram GGUF
 * payloads without network downloads or full-tensor Python allocations.
 */

#include "quants.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float g_e4m3_lut[256];
static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;

/*
 * 功能说明: 将单个 OCP FP8 E4M3 字节解码为 IEEE754 float32（与 ds4_engram.c 保持逐位一致）。
 * 关键参数:
 *   byte - 输入的 8-bit E4M3 编码字节（0x7F 与 0xFF 视为非有限值）。
 * 返回值:
 *   对应的 float32 数值；若输入为 NaN 编码则返回 NAN。
 */
static float decode_e4m3_byte(uint8_t byte) {
    if ((byte & 0x7Fu) == 0x7Fu) {
        return NAN;
    }
    int exponent = (byte >> 3) & 0x0F;
    int mantissa = byte & 0x07;
    float value = exponent ? ldexpf((float)(8 + mantissa), exponent - 10)
                           : ldexpf((float)mantissa, -9);
    return (byte & 0x80u) ? -value : value;
}

/*
 * 功能说明: 初始化全局 E4M3 解码查找表（线程安全单次初始化）。
 * 关键参数: 无。
 * 返回值: 无。
 */
static void init_e4m3_lut(void) {
    for (int i = 0; i < 256; i++) {
        g_e4m3_lut[i] = decode_e4m3_byte((uint8_t)i);
    }
}

/*
 * 功能说明: 将已按 E8M0 缩放至 [-448, 448] 区间的有限 float32 编码为最近邻有限 E4M3 字节。
 * 关键参数:
 *   value - 缩放后的 float32 数值（绝对值不超过 448.0f）。
 * 返回值:
 *   有限 E4M3 字节（范围 0x00..0x7E 或 0x80..0xFE，绝不产生 0x7F/0xFF）。
 */
static inline uint8_t encode_e4m3_finite(float value) {
    float ax = fabsf(value);
    int ucode = 0;
    if (ax < 0.015625f) {
        /* Subnormal (exp=0) 与 exp=1 区间步长均为 2^-9 = 1/512 */
        float scaled = ax * 512.0f;
        int q = (int)floorf(scaled);
        float frac = scaled - (float)q;
        if (frac > 0.5f || (frac == 0.5f && (q & 1))) {
            q++;
        }
        ucode = q;
    } else if (ax >= 448.0f) {
        ucode = 0x7E;
    } else {
        uint32_t bits;
        memcpy(&bits, &ax, sizeof(bits));
        uint32_t round_bias = 0x7FFFFu + ((bits >> 20) & 1u);
        uint32_t rounded = bits + round_bias;
        int e4 = (int)((rounded >> 23) & 0xFFu) - 127 + 7;
        int m3 = (int)((rounded >> 20) & 0x07u);
        ucode = (e4 << 3) | m3;
        if (ucode > 0x7E) {
            ucode = 0x7E;
        }
    }
    if (ucode == 0) {
        return 0u;
    }
    return (value < 0.0f) ? (uint8_t)(0x80u | (uint8_t)ucode) : (uint8_t)ucode;
}

typedef struct {
    int thread_id;
    int n_threads;
    size_t count;
    const void *src_a;
    const void *src_b;
    const void *src_c;
    void *dst;
    size_t cols;
    int qtype;
    int error;
} worker_ctx;

/*
 * 功能说明: 线程工作函数，将 oQ4e 连续 E2M1 对重排为 GGUF 17 字节 MXFP4 块。
 * 关键参数:
 *   arg - worker_ctx 指针，包含输入 codes/scales 与输出缓冲区。
 * 返回值:
 *   NULL（错误码写入 ctx->error）。
 */
static void *worker_pack_mxfp4(void *arg) {
    worker_ctx *ctx = (worker_ctx *)arg;
    const size_t begin = ctx->count * (size_t)ctx->thread_id / (size_t)ctx->n_threads;
    const size_t end = ctx->count * (size_t)(ctx->thread_id + 1) / (size_t)ctx->n_threads;
    const uint8_t *codes = (const uint8_t *)ctx->src_a;
    const uint8_t *scales = (const uint8_t *)ctx->src_b;
    uint8_t *dst = (uint8_t *)ctx->dst;

    for (size_t b = begin; b < end; b++) {
        uint8_t sc = scales[b];
        if (sc == 255u) {
            ctx->error = 1;
            return NULL;
        }
        const uint8_t *c = codes + b * 16u;
        uint8_t *d = dst + b * 17u;
        d[0] = sc;
        for (int k = 0; k < 8; k++) {
            uint8_t lo = c[k];
            uint8_t hi = c[8 + k];
            d[1 + 2 * k]     = (uint8_t)((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            d[1 + 2 * k + 1] = (uint8_t)((lo >> 4)    | (hi & 0xF0u));
        }
    }
    return NULL;
}

/*
 * 功能说明: 多线程无损重排 oQ4e MXFP4 专家权重到 GGUF QTYPE_MXFP4 布局。
 * 关键参数:
 *   codes     - 输入 E2M1 字节数组（每块 16 字节）。
 *   scales    - 输入 E8M0 缩放数组（每块 1 字节）。
 *   dst       - 输出 GGUF MXFP4 缓冲区（每块 17 字节）。
 *   n_blocks  - 32 元素块总数。
 *   n_threads - 并行线程数（1..32）。
 * 返回值:
 *   0 表示成功；非 0 表示检测到非有限缩放因子。
 */
int oq4e_pack_mxfp4_blocks(const uint8_t *codes, const uint8_t *scales,
                           uint8_t *dst, size_t n_blocks, int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_blocks < 4096) n_threads = 1;

    pthread_t tids[32];
    worker_ctx ctxs[32];
    for (int t = 0; t < n_threads; t++) {
        ctxs[t] = (worker_ctx){
            .thread_id = t, .n_threads = n_threads, .count = n_blocks,
            .src_a = codes, .src_b = scales, .dst = dst, .error = 0,
        };
        if (t > 0) {
            pthread_create(&tids[t], NULL, worker_pack_mxfp4, &ctxs[t]);
        }
    }
    worker_pack_mxfp4(&ctxs[0]);
    int err = ctxs[0].error;
    for (int t = 1; t < n_threads; t++) {
        pthread_join(tids[t], NULL);
        if (ctxs[t].error) err = ctxs[t].error;
    }
    return err;
}

/*
 * 功能说明: 线程工作函数，将 oQ4e MXFP8 行解包并直接编码为目标 GGUF 类型（Q8_0 / F16 / F32）。
 * 关键参数:
 *   arg - worker_ctx 指针，count 为行数，cols 为列数（32 的整数倍）。
 * 返回值:
 *   NULL（错误码写入 ctx->error）。
 */
static void *worker_mxfp8_encode(void *arg) {
    worker_ctx *ctx = (worker_ctx *)arg;
    const size_t row_begin = ctx->count * (size_t)ctx->thread_id / (size_t)ctx->n_threads;
    const size_t row_end = ctx->count * (size_t)(ctx->thread_id + 1) / (size_t)ctx->n_threads;
    if (row_begin >= row_end) return NULL;

    const size_t cols = ctx->cols;
    const size_t blocks_per_row = cols / 32u;
    const uint8_t *codes = (const uint8_t *)ctx->src_a;
    const uint8_t *scales = (const uint8_t *)ctx->src_b;
    uint8_t *dst = (uint8_t *)ctx->dst;
    const size_t dst_row_bytes = ds4q_row_size((ds4q_type)ctx->qtype, (int64_t)cols);

    float *row_buf = (float *)malloc(cols * sizeof(float));
    if (!row_buf) {
        ctx->error = 2;
        return NULL;
    }

    for (size_t r = row_begin; r < row_end; r++) {
        const uint8_t *rc = codes + r * cols;
        const uint8_t *rs = scales + r * blocks_per_row;
        for (size_t b = 0; b < blocks_per_row; b++) {
            uint8_t sc = rs[b];
            if (sc == 255u) {
                free(row_buf);
                ctx->error = 1;
                return NULL;
            }
            float scale = ldexpf(1.0f, (int)sc - 127);
            const uint8_t *bc = rc + b * 32u;
            float *bd = row_buf + b * 32u;
            for (int j = 0; j < 32; j++) {
                uint8_t code = bc[j];
                if ((code & 0x7Fu) == 0x7Fu) {
                    free(row_buf);
                    ctx->error = 1;
                    return NULL;
                }
                float v = g_e4m3_lut[code] * scale;
                if (!isfinite(v)) {
                    free(row_buf);
                    ctx->error = 1;
                    return NULL;
                }
                bd[j] = v;
            }
        }
        uint8_t *out_row = dst + r * dst_row_bytes;
        if (ctx->qtype == DS4Q_TYPE_F16) {
            for (size_t j = 0; j < cols; j++) {
                if (fabsf(row_buf[j]) > 65504.0f) {
                    free(row_buf);
                    ctx->error = 3;
                    return NULL;
                }
            }
            ds4q_f32_to_f16_row(row_buf, (uint16_t *)out_row, (int64_t)cols);
        } else if (ctx->qtype == DS4Q_TYPE_F32) {
            memcpy(out_row, row_buf, cols * sizeof(float));
        } else {
            size_t written = ds4q_quantize_chunk((ds4q_type)ctx->qtype, row_buf, out_row,
                                                 0, 1, (int64_t)cols, NULL);
            if (written != dst_row_bytes) {
                free(row_buf);
                ctx->error = 4;
                return NULL;
            }
        }
    }
    free(row_buf);
    return NULL;
}

/*
 * 功能说明: 多线程将 oQ4e MXFP8 矩阵一步解包并量化为目标 GGUF 类型（避免整张 float32 中间分配）。
 * 关键参数:
 *   codes     - 输入 E4M3 字节矩阵 [n_rows, n_cols]。
 *   scales    - 输入 E8M0 缩放矩阵 [n_rows, n_cols / 32]。
 *   dst       - 输出 GGUF 字节缓冲区。
 *   n_rows    - 矩阵行数。
 *   n_cols    - 矩阵列数（须为 32 的倍数）。
 *   qtype     - 目标 GGUF 类型（DS4Q_TYPE_Q8_0 / DS4Q_TYPE_F16 / DS4Q_TYPE_F32）。
 *   n_threads - 并行线程数。
 * 返回值:
 *   0 表示成功；非 0 表示数值或参数异常。
 */
int oq4e_encode_mxfp8_matrix(const uint8_t *codes, const uint8_t *scales,
                             uint8_t *dst, size_t n_rows, size_t n_cols,
                             int qtype, int n_threads) {
    if (n_cols == 0 || (n_cols % 32u) != 0) return 5;
    pthread_once(&g_lut_once, init_e4m3_lut);
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_rows < 64) n_threads = 1;

    pthread_t tids[32];
    worker_ctx ctxs[32];
    for (int t = 0; t < n_threads; t++) {
        ctxs[t] = (worker_ctx){
            .thread_id = t, .n_threads = n_threads, .count = n_rows,
            .src_a = codes, .src_b = scales, .dst = dst,
            .cols = n_cols, .qtype = qtype, .error = 0,
        };
        if (t > 0) {
            pthread_create(&tids[t], NULL, worker_mxfp8_encode, &ctxs[t]);
        }
    }
    worker_mxfp8_encode(&ctxs[0]);
    int err = ctxs[0].error;
    for (int t = 1; t < n_threads; t++) {
        pthread_join(tids[t], NULL);
        if (ctxs[t].error) err = ctxs[t].error;
    }
    return err;
}

/*
 * 功能说明: 线程工作函数，将 BF16 张量行转换为目标 GGUF 类型（Q8_0 / F16 / F32）。
 * 关键参数:
 *   arg - worker_ctx 指针，src_a 为 uint16_t BF16 数组。
 * 返回值:
 *   NULL（错误码写入 ctx->error）。
 */
static void *worker_bf16_encode(void *arg) {
    worker_ctx *ctx = (worker_ctx *)arg;
    const size_t row_begin = ctx->count * (size_t)ctx->thread_id / (size_t)ctx->n_threads;
    const size_t row_end = ctx->count * (size_t)(ctx->thread_id + 1) / (size_t)ctx->n_threads;
    if (row_begin >= row_end) return NULL;

    const size_t cols = ctx->cols;
    const uint16_t *src = (const uint16_t *)ctx->src_a;
    uint8_t *dst = (uint8_t *)ctx->dst;
    const size_t dst_row_bytes = ds4q_row_size((ds4q_type)ctx->qtype, (int64_t)cols);

    float *row_buf = (float *)malloc(cols * sizeof(float));
    if (!row_buf) {
        ctx->error = 2;
        return NULL;
    }

    for (size_t r = row_begin; r < row_end; r++) {
        const uint16_t *sr = src + r * cols;
        for (size_t j = 0; j < cols; j++) {
            uint32_t bits = (uint32_t)sr[j] << 16;
            float v;
            memcpy(&v, &bits, sizeof(v));
            if (!isfinite(v)) {
                free(row_buf);
                ctx->error = 1;
                return NULL;
            }
            row_buf[j] = v;
        }
        uint8_t *out_row = dst + r * dst_row_bytes;
        if (ctx->qtype == DS4Q_TYPE_F16) {
            for (size_t j = 0; j < cols; j++) {
                if (fabsf(row_buf[j]) > 65504.0f) {
                    free(row_buf);
                    ctx->error = 3;
                    return NULL;
                }
            }
            ds4q_f32_to_f16_row(row_buf, (uint16_t *)out_row, (int64_t)cols);
        } else if (ctx->qtype == DS4Q_TYPE_F32) {
            memcpy(out_row, row_buf, cols * sizeof(float));
        } else {
            size_t written = ds4q_quantize_chunk((ds4q_type)ctx->qtype, row_buf, out_row,
                                                 0, 1, (int64_t)cols, NULL);
            if (written != dst_row_bytes) {
                free(row_buf);
                ctx->error = 4;
                return NULL;
            }
        }
    }
    free(row_buf);
    return NULL;
}

/*
 * 功能说明: 多线程将 BF16 矩阵/向量直接转换为目标 GGUF 类型（Q8_0 / F16 / F32）。
 * 关键参数:
 *   src       - 输入 BF16 数组 [n_rows, n_cols]。
 *   dst       - 输出 GGUF 字节缓冲区。
 *   n_rows    - 行数（对于一维向量可传 1）。
 *   n_cols    - 列数。
 *   qtype     - 目标 GGUF 类型。
 *   n_threads - 并行线程数。
 * 返回值:
 *   0 表示成功；非 0 表示数值溢出或非有限值。
 */
int oq4e_encode_bf16_matrix(const uint16_t *src, uint8_t *dst,
                            size_t n_rows, size_t n_cols,
                            int qtype, int n_threads) {
    if (n_cols == 0) return 5;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_rows < 64) n_threads = 1;

    pthread_t tids[32];
    worker_ctx ctxs[32];
    for (int t = 0; t < n_threads; t++) {
        ctxs[t] = (worker_ctx){
            .thread_id = t, .n_threads = n_threads, .count = n_rows,
            .src_a = src, .dst = dst, .cols = n_cols, .qtype = qtype, .error = 0,
        };
        if (t > 0) {
            pthread_create(&tids[t], NULL, worker_bf16_encode, &ctxs[t]);
        }
    }
    worker_bf16_encode(&ctxs[0]);
    int err = ctxs[0].error;
    for (int t = 1; t < n_threads; t++) {
        pthread_join(tids[t], NULL);
        if (ctxs[t].error) err = ctxs[t].error;
    }
    return err;
}

/*
 * 功能说明: 线程工作函数，将 oQ4e 4-bit affine Engram 分块转换为 DS4 e4m3_e8m0_32_row264 行格式。
 * 关键参数:
 *   arg - worker_ctx 指针，src_a=w_u8(128B/行)，src_b=s_bf16(8×u16/行)，src_c=b_bf16(8×u16/行)。
 * 返回值:
 *   NULL（错误码写入 ctx->error）。
 */
static void *worker_pack_engram(void *arg) {
    worker_ctx *ctx = (worker_ctx *)arg;
    const size_t begin = ctx->count * (size_t)ctx->thread_id / (size_t)ctx->n_threads;
    const size_t end = ctx->count * (size_t)(ctx->thread_id + 1) / (size_t)ctx->n_threads;
    const uint8_t *w_u8 = (const uint8_t *)ctx->src_a;
    const uint16_t *s_bf16 = (const uint16_t *)ctx->src_b;
    const uint16_t *b_bf16 = (const uint16_t *)ctx->src_c;
    uint8_t *dst = (uint8_t *)ctx->dst;

    for (size_t r = begin; r < end; r++) {
        const uint8_t *rw = w_u8 + r * 128u;
        const uint16_t *rs = s_bf16 + r * 8u;
        const uint16_t *rb = b_bf16 + r * 8u;
        uint8_t *out = dst + r * 264u;

        for (int g = 0; g < 8; g++) {
            uint32_t s_bits = (uint32_t)rs[g] << 16;
            uint32_t b_bits = (uint32_t)rb[g] << 16;
            float scale_f, bias_f;
            memcpy(&scale_f, &s_bits, sizeof(scale_f));
            memcpy(&bias_f, &b_bits, sizeof(bias_f));
            if (!isfinite(scale_f) || !isfinite(bias_f)) {
                ctx->error = 1;
                return NULL;
            }

            float vals[32];
            float amax = 0.0f;
            const uint8_t *gw = rw + g * 16u;
            for (int k = 0; k < 16; k++) {
                uint8_t byte = gw[k];
                float v0 = (float)(byte & 0x0Fu) * scale_f + bias_f;
                float v1 = (float)(byte >> 4)    * scale_f + bias_f;
                vals[2 * k]     = v0;
                vals[2 * k + 1] = v1;
                float a0 = fabsf(v0);
                float a1 = fabsf(v1);
                if (a0 > amax) amax = a0;
                if (a1 > amax) amax = a1;
            }
            if (!isfinite(amax)) {
                ctx->error = 1;
                return NULL;
            }
            if (amax == 0.0f) {
                memset(out + g * 32u, 0, 32u);
                out[256 + g] = 127u;
                continue;
            }
            int exp_scale = ilogbf(amax / 448.0f);
            while (ldexpf(448.0f, exp_scale) < amax) {
                exp_scale++;
            }
            if (exp_scale < -127) exp_scale = -127;
            if (exp_scale > 119) {
                ctx->error = 3;
                return NULL;
            }
            uint8_t e8m0 = (uint8_t)(exp_scale + 127);
            float inv_scale = ldexpf(1.0f, -exp_scale);
            uint8_t *g_out = out + g * 32u;
            for (int i = 0; i < 32; i++) {
                g_out[i] = encode_e4m3_finite(vals[i] * inv_scale);
            }
            out[256 + g] = e8m0;
        }
    }
    return NULL;
}

/*
 * 功能说明: 多线程流式转换 oQ4e 4-bit affine Engram 行到 DS4 原生 264 字节 FP8+E8M0 行格式。
 * 关键参数:
 *   w_u8      - 输入 4-bit 打包权重 [n_rows, 128]。
 *   s_bf16    - 输入 BF16 缩放因子 [n_rows, 8]。
 *   b_bf16    - 输入 BF16 偏置 [n_rows, 8]。
 *   dst       - 输出 row264 缓冲区 [n_rows, 264]。
 *   n_rows    - 当前分块行数。
 *   n_threads - 并行线程数。
 * 返回值:
 *   0 表示成功；非 0 表示数值异常。
 */
int oq4e_pack_engram_chunk(const uint8_t *w_u8, const uint16_t *s_bf16,
                           const uint16_t *b_bf16, uint8_t *dst,
                           size_t n_rows, int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if (n_rows < 1024) n_threads = 1;

    pthread_t tids[32];
    worker_ctx ctxs[32];
    for (int t = 0; t < n_threads; t++) {
        ctxs[t] = (worker_ctx){
            .thread_id = t, .n_threads = n_threads, .count = n_rows,
            .src_a = w_u8, .src_b = s_bf16, .src_c = b_bf16,
            .dst = dst, .error = 0,
        };
        if (t > 0) {
            pthread_create(&tids[t], NULL, worker_pack_engram, &ctxs[t]);
        }
    }
    worker_pack_engram(&ctxs[0]);
    int err = ctxs[0].error;
    for (int t = 1; t < n_threads; t++) {
        pthread_join(tids[t], NULL);
        if (ctxs[t].error) err = ctxs[t].error;
    }
    return err;
}

/*
 * 功能说明: 运行编码器自检，校验全部 254 个有限 E4M3 码点往返一致性及最近邻舍入正确性。
 * 关键参数: 无。
 * 返回值:
 *   0 表示全部自检通过；非 0 表示发现偏差。
 */
int oq4e_self_test(void) {
    pthread_once(&g_lut_once, init_e4m3_lut);
    /* 1. 全部有限非零码点精确往返 */
    for (int c = 1; c < 256; c++) {
        if ((c & 0x7F) == 0x7F || c == 0x80) continue;
        float v = g_e4m3_lut[c];
        uint8_t rt = encode_e4m3_finite(v);
        if (rt != (uint8_t)c) {
            return 1000 + c;
        }
    }
    if (encode_e4m3_finite(0.0f) != 0u || encode_e4m3_finite(-0.0f) != 0u) {
        return 2000;
    }
    /* 2. 抽样测试任意 [-448, 448] 浮点最近邻误差不超过暴力枚举最优误差 */
    for (int i = -4480; i <= 4480; i++) {
        float x = (float)i * 0.1f;
        uint8_t got = encode_e4m3_finite(x);
        if ((got & 0x7Fu) == 0x7Fu) return 3000;
        float got_err = fabsf(g_e4m3_lut[got] - x);
        float best_err = 1e30f;
        for (int c = 0; c < 256; c++) {
            if ((c & 0x7F) == 0x7F) continue;
            float e = fabsf(g_e4m3_lut[c] - x);
            if (e < best_err) best_err = e;
        }
        if (got_err > best_err + 1e-6f) {
            return 4000;
        }
    }
    return 0;
}
