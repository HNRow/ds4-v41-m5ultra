# `ds4-v41-m5ultra`：Apple M5 Ultra（Metal 4 / NAX）专属优化说明

本分支基于 [`IngeniousIdiocy/ds4-v41-m3ultra`](https://github.com/IngeniousIdiocy/ds4-v41-m3ultra) 与 [`antirez/ds4`](https://github.com/antirez/ds4)，针对 **Mac Studio Apple M5 Ultra（36 核 CPU、80 核 GPU、Metal 4 Neural Accelerators / TensorOps、512 GiB 统一内存）** 单机运行 **DeepSeek-V4.1-Flash（1017 MXFP4）** 进行了全链路内核适配、预填充矩阵加速、零下载本地权重无损转封装及局域网鉴权支持。

---

## 一、核心优化项

### 1. Metal 4 / NAX 与 80 核 GPU V4.1 专属内核优化（`ds4_metal.m`、`metal/moe.metal`）

原版 `ds4-v41-m3ultra` 中大量 V4.1 快速路径硬编码了 `ds4_gpu_device_is_pre_m5_apple_silicon()` 或 `"M3 Ultra"` 设备名字符串，导致单机 M5 Ultra 在多条核心路径上退回通用慢速核：

1. **预填充路由 MoE 开启双缓冲打包 Metal 4 NAX TensorOps（`packed_mpp` + `m32n128`）**
   - 解除 `use_packed_mpp` 对 MXFP4 硬编码 `g_tp_split_world == 2` 的限制，允许单机 M5 Ultra（`tp_world == 1`，`5120 / 2304 / 384`）在 `512..8192` 行预填充上启用双缓冲打包 NAX 内核 `kernel_mul_mm_id_mxfp4_mpp_packed`。
   - 在 `metal/moe.metal` 新增 8K 分块模板特化 `kernel_mul_mm_id_mxfp4_mpp_packed_m32n128`（`TileM=32, TileN=128`）。
   - 修复 `use_mm_id_pair_swiglu` 未排除 `use_packed_mpp` 导致 M5 NAX 管线被遮蔽的问题；同时在 `9..511` 行短预填充及 `--exact` 模式下开启 `compact_tile`、`map_scatter`、`pair/down_tail_cull`、`down_half_lut`、`pair_half_scale` 与 `MOE_HALF_X`（`kernel_mul_mm_id_mxfp4_pair_swiglu_f16_compact_tail_cull_half_scale_hx`）。
2. **单 token 与 DSpark 验证解码固定路由 MXFP4 MoE（`nsg=1 + static_no_table`）**
   - 在 M5 Ultra 上开启 `ds4_gpu_mxfp4_moe_decode_nsg1_enabled` 与 `use_mxfp4_moe_decode_tg_multiple`，命中 V4.1 编译期固定步数免查表内核 `kernel_mul_mv_id_mxfp4_pair_swiglu_fixed_route_static_no_table_v41_f32` 与 `kernel_mul_mv_id_mxfp4_sum6_fixed_route_full_rows_static_no_table_f32`。
3. **V4.1 预填充 32 头矩阵注意力（`prefill_mma`）与优先级修复**
   - 修复 M5 上 `ds4_gpu_mpp_available() == 1` 触发旧版 16 头标量核 `prefill_dual_heads` 提前截流 `prefill_rb16` 的缺陷，并在 M5 Ultra 上开启单线程组 32 头矩阵核 `kernel_dsv41_prefill_attention_mma`。
4. **Q8_0 预填充与短批矩阵核（`PREFILL_MATMUL`、`SHORT_MMA`）及融合算子**
   - 在 M5 Ultra 上启用 `ds4_gpu_dsv41_matmul_q8_0_prefill`（对齐块优先走 M5 NAX 直读核 `kernel_mul_mm_q8_0_f32_nax_direct_rhs_n128`，非对齐尾块走一次性 F16 解包）、`ds4_gpu_v41_short_mma`（8 行短预填充与 5–7 行跨会话解码走 `mma8_exact`）、静态 `head_rms_norm_rope_tail` PSO、压缩器 `ratio=4` 融合及路由器权重批融合。
   - 所有新增 M5 路径均保留独立环境变量开关（如 `DS4_METAL_DISABLE_M5_V41_PACKED_MPP=1`、`DS4_METAL_DISABLE_M5_MXFP4_MOE_DECODE_NSG1=1`、`DS4_METAL_DISABLE_M5_V41_PREFILL_MMA=1` 等），便于随时做同进程 A/B 对照。

### 2. 本地 `oMLX`（`oQ4e-mtp`）零下载转 DS4 GGUF 工具（`gguf-tools/`）

针对本机已存有 `oMLX` `oQ4e-mtp` 检查点的机器，新增 C 多线程加速转换器（`gguf-tools/oq4e_fast_pack.c` + `gguf-tools/deepseek41_from_oq4e.py`），**无需联网下载任何字节**：
- 129 个路由专家 `MXFP4` 张量 **100% 原生无损转排**（`E8M0` + 高低半块重排为 GGUF `TYPE_MXFP4 = 39`）。
- 312 个 `MXFP8` 线性层精确重重量化为 `Q8_0`（含 3 阶 DSpark/MTP 头），266 个 `BF16` 视觉编码器张量无损写出（自动兼容 1017 `.ffn.` → `.mlp.` 命名）。
- 2 张 Engram 表重打包为 DS4 `e4m3_e8m0_32_row264` 尾部磁盘区（启动时 `ds4` 自动 `munmap` 尾部 `190.6 GiB` Engram 走 `F_NOCACHE` NVMe `pread`，GPU 常驻仅约 `276.5 GiB`，安全适配 512 GiB 机型 `iogpu.wired_limit_mb=458752`）。
- 全程启用 `F_NOCACHE` 与分块读写（规避 macOS 单次 `pread`/`write` 2 GiB 上限），在 M5 Ultra NVMe 上约 **272 秒**即可生成完整 `467 GiB` 主模型 + `7.4 GiB` DSpark + `926 MiB` Vision 三个 GGUF 文件。

```bash
make -C gguf-tools shared oq4e-shared
python3 gguf-tools/deepseek41_from_oq4e.py \
  --src /path/to/deepseek-v4.1-flash-oq4e-mtp \
  --out-dir /path/to/ds4-models \
  --threads 16
```

### 3. `ds4-server` 原生局域网鉴权与健康检查（`ds4_server.c`）

- 新增 `--api-key KEY`、`--api-key-file FILE`（以及环境变量 `DS4_API_KEY`、`DS4_API_KEY_FILE`）。
- 同时支持 OpenAI `Authorization: Bearer <key>` 与 Anthropic `x-api-key: <key>` 请求头，采用常量时间比对防计时侧信道；未授权请求返回标准 HTTP `401 Unauthorized`。
- 新增免鉴权 `GET /health` → `200 {"status":"ok"}`，便于局域网存活探针与路由器健康检查。

---

## 二、M5 Ultra 真机同题 A/B 实测结果

测试环境：**Mac Studio Apple M5 Ultra（36 核 CPU、80 核 GPU、512 GiB RAM，macOS 27.2）**，单模型独占内存（测试前卸载 `oMLX` 至 `RSS 1.12 GiB`），权重固定为同一套 `DeepSeek-V4.1-Flash-1017-MXFP4-uncensored.gguf` + `DSpark` + `Vision`。

| 测试场景 | `ds4-v41-m3ultra` 原版基线 | `ds4-v41-m5ultra`（本分支） | 提升幅度 |
|---|---:|---:|---:|
| **8,192 冷预填充**（`ds4-bench`） | `1,326.47 tok/s` | **`1,752.83 tok/s`**（`packed_mpp` ON；关则 `1,506.65`） | **`+32.1%`** |
| **32,768 冷预填充**（`ds4-bench`） | `1,468.89 tok/s` | **`1,930.79 tok/s`**（`packed_mpp` ON；关则 `1,644.35`） | **`+31.4%`** |
| **1× 串行贪婪解码**（8K 上下文，关 DSpark） | `54.47 tok/s`（首字 `49.6 ms`） | **`57.11 tok/s`**（稳态 `57.27`，首字 `21.8 ms`） | **`+4.8%`** |
| **1× DSpark 混合长文解码**（8K 上下文，`ds4-bench --dspark`） | `50.74 tok/s` | **`61.47 tok/s`**（稳态 `61.65 tok/s`） | **`+21.1%`** |
| **1×256 代码生成**（`ds4-server --dspark`，非思考） | `69.80 tok/s` | **`79.35 tok/s`** | **`+13.7%`** |
| **4×256 并发代码生成**（`--batched-session 8`） | — | **`87.80 tok/s`**（聚合） | — |
| **8×256 并发代码生成**（`--batched-session 8`） | `90.33 tok/s`（聚合） | **`100.13 tok/s`**（聚合） | **`+10.8%`** |

### 功能与测试套件验证
- **单元测试全通过**：`tests/test_mxfp4_metal`、`tests/test_metal_dense_mpp`、`tests/test_metal_moe_prefill`（含 `--v41`）、`tests/test_deepseek41_metal`、`./ds4_test --server` 全部返回 `0`。
- **局域网双协议与视觉实测**：监听 `0.0.0.0:18080` 时，免鉴权 `/health` 返回 `200`，未带密钥或错误密钥访问 `/v1/models` 返回 `401`；带密钥访问 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 真实生成 `17 * 19` 均准确返回 `323`，64×64 纯红 PNG 视觉输入准确返回 `Red`。

---

## 三、构建与启动示例

```bash
# 编译（若未签署完整 Xcode 许可，可指定 CommandLineTools）
DEVELOPER_DIR=/Library/Developer/CommandLineTools make -j12

# 启动带局域网鉴权、DSpark 投机解码、视觉编码器与 8 并发会话的推理服务
./ds4-server \
  -m /Users/ai/llm/ds4-models/DeepSeek-V4.1-Flash-1017-MXFP4-uncensored.gguf \
  --mtp-model /Users/ai/llm/ds4-models/DeepSeek-V4.1-Flash-1017-DSpark-MXFP4-uncensored.gguf \
  --dspark \
  --vision /Users/ai/llm/ds4-models/DeepSeek-V4.1-Flash-1017-Vision-uncensored.gguf \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key-file /Users/ai/llm/secrets/api-key \
  --ctx 65536 \
  --batched-session 8
```
