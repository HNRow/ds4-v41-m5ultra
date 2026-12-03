#!/usr/bin/env python3
"""从本地 MLX oQ4e-mtp 目录零外网下载直转 DwarfStar DeepSeek-V4.1-Flash GGUF。

支持一次或分步写出：
  1. 主语言模型 MXFP4 GGUF（含 16 KiB 页对齐的磁盘流式 Engram 表）
  2. DSpark 投机草稿 MXFP4 GGUF
  3. 视觉编码器 BF16 GGUF（266 张量逐字节直拷）

所有读写均启用 macOS F_NOCACHE，避免污染统一内存页缓存、干扰在线推理进程。
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time

from deepseek41_metadata import GGUF_ALIGNMENT, metadata
from deepseek41_quantize import QUANTIZATION, dspark_records
from deepseek41_vision import build_plan as build_vision_plan
from deepseek41_vision import sidecar_metadata as vision_metadata
from deepseek4_vision import create_gguf as write_vision_gguf
from deepseek4_vision import validate_gguf as validate_vision_gguf
from glm53_quantize import (
    QTYPE_BF16,
    QTYPE_F16,
    QTYPE_F32,
    QTYPE_I8,
    QTYPE_MXFP4,
    QTYPE_Q8_0,
    SourceDB,
    TensorPlan,
    align,
    conversion_signature,
    kv_string,
    kv_u32,
    load_resume_state,
    print_plan,
    qtype_nbytes,
    save_resume_state,
    tensor_header,
)

DEFAULT_REVISION = "f07d8148c7432ba5b713af890892fac0d4ae4379"
LM_PREFIX = "language_model."


def enable_nocache(fd: int) -> None:
    """对打开的文件描述符启用 F_NOCACHE，防止大文件转换占满系统统一内存缓存。

    关键参数:
        fd: 操作系统文件描述符。

    返回值:
        无。
    """
    if hasattr(fcntl, "F_NOCACHE"):
        try:
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        except OSError:
            pass


def write_all_chunked(fp, data: bytes | memoryview, chunk_bytes: int = 256 << 20) -> None:
    """分块写入大缓冲区，规避 macOS/Darwin 单次 write 系统调用 2 GiB (INT32_MAX) 上限。

    关键参数:
        fp: 已打开的可写二进制文件对象。
        data: 待写入的字节或 memoryview。
        chunk_bytes: 单次写入最大字节数（默认 256 MiB）。

    返回值:
        无。
    """
    view = memoryview(data).cast("B")
    total = len(view)
    offset = 0
    while offset < total:
        end = min(offset + chunk_bytes, total)
        fp.write(view[offset:end])
        offset = end


class NocacheSourceDB(SourceDB):
    """带 F_NOCACHE 支持与 >2GiB 分块 pread 支持的 safetensors 只读数据源封装。"""

    def _fd(self, shard: str) -> int:
        """获取并缓存指定分片的文件描述符（首次打开时自动设置 F_NOCACHE）。

        关键参数:
            shard: safetensors 分片文件名。

        返回值:
            已启用 F_NOCACHE 的只读文件描述符。
        """
        fd = super()._fd(shard)
        enable_nocache(fd)
        return fd

    def read_into_uint8(self, name: str, np_mod):
        """分块读取任意大小（含 >2GiB）的源张量到连续 uint8 NumPy 数组，规避 Darwin pread 2GiB 限制。

        关键参数:
            name: 源张量名称。
            np_mod: numpy 模块引用。

        返回值:
            包含完整张量原始字节的 uint8 NumPy 数组。
        """
        info = self.info(name)
        nbytes = info["nbytes"]
        fd = self._fd(info["shard"])
        base_off = info["offset"]
        buf = np_mod.empty(nbytes, dtype=np_mod.uint8)
        mv = memoryview(buf)
        chunk = 512 << 20
        pos = 0
        while pos < nbytes:
            want = min(chunk, nbytes - pos)
            part = os.pread(fd, want, base_off + pos)
            if len(part) != want:
                raise ValueError(f"short payload read for {name} at {pos}")
            mv[pos : pos + want] = part
            pos += want
        return buf


class FastPacker:
    """封装 liboq4epack 动态库的多线程 C11 打包与量化接口。"""

    def __init__(self, oq4e_lib_path: str) -> None:
        """加载并自检 liboq4epack 动态库。

        关键参数:
            oq4e_lib_path: liboq4epack.dylib / .so 的文件路径。

        返回值:
            无（自检失败时抛出 ValueError）。
        """
        import numpy as np

        self.np = np
        self.lib = ctypes.CDLL(oq4e_lib_path)
        self.lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ds4q_quantize_init(QTYPE_Q8_0)

        self.lib.oq4e_self_test.argtypes = []
        self.lib.oq4e_self_test.restype = ctypes.c_int
        rc = self.lib.oq4e_self_test()
        if rc != 0:
            raise ValueError(f"liboq4epack self-test failed with code {rc}")

        self.lib.oq4e_pack_mxfp4_blocks.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.lib.oq4e_pack_mxfp4_blocks.restype = ctypes.c_int

        self.lib.oq4e_encode_mxfp8_matrix.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.oq4e_encode_mxfp8_matrix.restype = ctypes.c_int

        self.lib.oq4e_encode_bf16_matrix.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.oq4e_encode_bf16_matrix.restype = ctypes.c_int

        self.lib.oq4e_pack_engram_chunk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.lib.oq4e_pack_engram_chunk.restype = ctypes.c_int

    def pack_mxfp4_experts(self, db: NocacheSourceDB, weight_key: str, nbytes_out: int, threads: int) -> memoryview:
        """将 oQ4e 堆叠 MXFP4 专家张量无损重排为 GGUF MXFP4 字节序列。

        关键参数:
            db: safetensors 数据源。
            weight_key: 专家权重键名（如 language_model.layers.0.ffn.experts.w1.weight）。
            nbytes_out: 期望输出的字节长度。
            threads: 并行线程数。

        返回值:
            打包完成的只读 memoryview。
        """
        np = self.np
        scale_key = weight_key.removesuffix(".weight") + ".scales"
        w_arr = db.read_into_uint8(weight_key, np)
        s_arr = db.read_into_uint8(scale_key, np)
        n_blocks = int(s_arr.size)
        if int(w_arr.size) != n_blocks * 16 or nbytes_out != n_blocks * 17:
            raise ValueError(f"{weight_key}: unexpected MXFP4 byte lengths ({w_arr.size}, {s_arr.size}, {nbytes_out})")
        out = np.empty(nbytes_out, dtype=np.uint8)
        rc = self.lib.oq4e_pack_mxfp4_blocks(
            w_arr.ctypes.data, s_arr.ctypes.data, out.ctypes.data, n_blocks, threads
        )
        if rc != 0:
            raise ValueError(f"{weight_key}: oq4e_pack_mxfp4_blocks failed with code {rc}")
        return memoryview(out)

    def encode_regular(self, db: NocacheSourceDB, source_key: str, qtype: int, nbytes_out: int, threads: int) -> memoryview:
        """将常规张量（MXFP8 / BF16 / F32 / F16）编码为目标 GGUF 类型。

        关键参数:
            db: safetensors 数据源。
            source_key: 源张量键名。
            qtype: 目标 GGUF 类型枚举。
            nbytes_out: 期望输出的字节数。
            threads: 并行线程数。

        返回值:
            编码后的字节 memoryview。
        """
        np = self.np
        info = db.info(source_key)
        dtype = info["dtype"]
        shape = info["shape"]

        if dtype == "U32":
            scale_key = source_key.removesuffix(".weight") + ".scales"
            if len(shape) != 2:
                raise ValueError(f"{source_key}: expected 2D MXFP8 tensor, got {shape}")
            n_rows = shape[0]
            n_cols = shape[1] * 4
            s_info = db.info(scale_key)
            if s_info["dtype"] != "U8" or s_info["shape"] != [n_rows, n_cols // 32]:
                raise ValueError(f"{scale_key}: unexpected MXFP8 scale info {s_info}")
            w_arr = np.frombuffer(db.read(source_key), dtype=np.uint8)
            s_arr = np.frombuffer(db.read(scale_key), dtype=np.uint8)
            out = np.empty(nbytes_out, dtype=np.uint8)
            rc = self.lib.oq4e_encode_mxfp8_matrix(
                w_arr.ctypes.data, s_arr.ctypes.data, out.ctypes.data, n_rows, n_cols, qtype, threads
            )
            if rc != 0:
                raise ValueError(f"{source_key}: oq4e_encode_mxfp8_matrix failed with code {rc}")
            return memoryview(out)

        if dtype == "BF16":
            n_cols = shape[-1]
            n_rows = 1
            for dim in shape[:-1]:
                n_rows *= dim
            w_arr = np.frombuffer(db.read(source_key), dtype="<u2")
            out = np.empty(nbytes_out, dtype=np.uint8)
            rc = self.lib.oq4e_encode_bf16_matrix(
                w_arr.ctypes.data, out.ctypes.data, n_rows, n_cols, qtype, threads
            )
            if rc != 0:
                raise ValueError(f"{source_key}: oq4e_encode_bf16_matrix failed with code {rc}")
            return memoryview(out)

        if dtype == "F32":
            arr = np.frombuffer(db.read(source_key), dtype="<f4")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{source_key}: nonfinite F32 weight")
            if qtype == QTYPE_F32:
                if arr.nbytes != nbytes_out:
                    raise ValueError(f"{source_key}: F32 byte mismatch")
                return memoryview(arr.view(np.uint8))
            if qtype == QTYPE_F16:
                if np.any(np.abs(arr) > 65504.0):
                    raise ValueError(f"{source_key}: F16 overflow")
                out = np.empty(arr.size, dtype=np.uint16)
                self.lib.ds4q_f32_to_f16_row.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
                self.lib.ds4q_f32_to_f16_row(arr.ctypes.data, out.ctypes.data, arr.size)
                return memoryview(out.view(np.uint8))

        raise ValueError(f"{source_key}: unsupported source dtype {dtype} -> qtype {qtype}")


def build_oq4e_plan(db: NocacheSourceDB, config: dict, dspark: str = "none", trunk: bool = True) -> tuple[list[TensorPlan], list[TensorPlan]]:
    """根据 oQ4e-mtp 索引构建与官方 deepseek41_quantize 完全对齐的主模型与 DSpark 张量计划。

    关键参数:
        db: safetensors 数据源。
        config: 模型 config.json 字典。
        dspark: 'separate' 或 'none'。
        trunk: 是否包含 40 层主干与 Engram 张量。

    返回值:
        (main_plan, draft_plan) 元组。
    """
    c = config["text_config"]
    dim, inter = c["hidden_size"], c["moe_intermediate_size"]
    heads, hd = c["num_attention_heads"], c["head_dim"]
    qrank, orank, groups = c["q_lora_rank"], c["o_lora_rank"], c["o_groups"]
    hc, experts, vocab = c["hc_mult"], c["n_routed_experts"], c["vocab_size"]
    ih, idim = c["index_n_heads"], c["index_head_dim"]
    plan, disk, consumed = [], [], set()

    def claim_regular(source: str, expected_logical_shape: tuple[int, ...]) -> None:
        """校验常规张量逻辑形状（兼容 BF16/F32 原生形状与 U32 MXFP8 打包形状）并登记已消费张量。

        关键参数:
            source: safetensors 内的完整张量名。
            expected_logical_shape: 逻辑浮点形状。

        返回值:
            无。
        """
        info = db.info(source)
        dt, sh = info["dtype"], info["shape"]
        if dt in ("BF16", "F32", "F16"):
            if sh != list(expected_logical_shape):
                raise ValueError(f"{source}: shape {sh} != expected {list(expected_logical_shape)}")
            consumed.add(source)
        elif dt == "U32":
            if len(expected_logical_shape) != 2 or expected_logical_shape[1] % 32 != 0:
                raise ValueError(f"{source}: invalid logical shape {expected_logical_shape} for MXFP8")
            exp_u32 = [expected_logical_shape[0], expected_logical_shape[1] // 4]
            if sh != exp_u32:
                raise ValueError(f"{source}: MXFP8 shape {sh} != expected {exp_u32}")
            s_key = source.removesuffix(".weight") + ".scales"
            s_info = db.info(s_key)
            exp_s = [expected_logical_shape[0], expected_logical_shape[1] // 32]
            if s_info["dtype"] != "U8" or s_info["shape"] != exp_s:
                raise ValueError(f"{s_key}: unexpected scale {s_info}")
            consumed.add(source)
            consumed.add(s_key)
        else:
            raise ValueError(f"{source}: unsupported dtype {dt}")

    def regular(name: str, rel_source: str, shape: tuple[int, ...], qtype: int, role: str) -> None:
        """向当前计划添加单个常规张量。

        关键参数:
            name: 目标 GGUF 张量名。
            rel_source: 相对 language_model. 的源键名。
            shape: 逻辑二维/一维形状。
            qtype: 目标 GGUF 类型。
            role: 角色标签。

        返回值:
            无。
        """
        full_source = LM_PREFIX + rel_source
        claim_regular(full_source, shape)
        plan.append(TensorPlan(name, tuple(reversed(shape)), qtype, role, source=full_source))

    def block(src: str, dst: str, n_exp: int, layer: int, middle=None) -> None:
        """添加一层 Transformer/MTP 块（HC、注意力、压缩/索引器、路由及专家）。

        关键参数:
            src: 源层前缀（如 layers.0 或 mtp.0）。
            dst: 目标 GGUF 层前缀（如 blk.0 或 mtp.0）。
            n_exp: 路由专家总数（主干 384，MTP 128）。
            layer: 层序号。
            middle: 可选的压缩器/索引器回调。

        返回值:
            无。
        """
        for site in ("attn", "ffn"):
            for part, shape, qt in (
                ("fn", (hc * (hc + 2), hc * dim), QTYPE_F16),
                ("base", (hc * (hc + 2),), QTYPE_F32),
                ("scale", (3,), QTYPE_F32),
            ):
                regular(f"{dst}.hc_{site}_{part}.weight", f"{src}.hc_{site}_{part}", shape, qt, "mhc")
            regular(f"{dst}.{site}_norm.weight", f"{src}.{site}_norm.weight", (dim,), QTYPE_F32, "norm")
        for target, source, shape, qt in (
            ("attn_sinks.weight", "attn_sink", (heads,), QTYPE_F32),
            ("attn_q_a.weight", "wq_a.weight", (qrank, dim), QTYPE_Q8_0),
            ("attn_q_b.weight", "wq_b.weight", (heads * hd, qrank), QTYPE_Q8_0),
            ("attn_q_a_norm.weight", "q_norm.weight", (qrank,), QTYPE_F32),
            ("attn_kv.weight", "wkv.weight", (hd, dim), QTYPE_Q8_0),
            ("attn_kv_a_norm.weight", "kv_norm.weight", (hd,), QTYPE_F32),
            ("attn_output_a.weight", "wo_a.weight", (groups * orank, heads * hd // groups), QTYPE_Q8_0),
            ("attn_output_b.weight", "wo_b.weight", (dim, groups * orank), QTYPE_Q8_0),
        ):
            regular(f"{dst}.{target}", f"{src}.attn.{source}", shape, qt, "attention")
        if middle:
            middle()
        regular(f"{dst}.ffn_gate_inp.weight", f"{src}.ffn.gate.weight", (n_exp, dim), QTYPE_F32, "router")
        for suffix, target in (("bias", "exp_probs_b.bias"), ("bias_vl", "exp_probs_b_vl.bias")):
            regular(f"{dst}.{target}", f"{src}.ffn.gate.{suffix}", (n_exp,), QTYPE_F32, "router")
        for part, source, shape in (
            ("gate", "w1", (inter, dim)),
            ("up", "w3", (inter, dim)),
            ("down", "w2", (dim, inter)),
        ):
            regular(f"{dst}.ffn_{part}_shexp.weight", f"{src}.ffn.shared_experts.{source}.weight", shape, QTYPE_Q8_0, "shared")
            exp_w = f"{LM_PREFIX}{src}.ffn.experts.{source}.weight"
            exp_s = f"{LM_PREFIX}{src}.ffn.experts.{source}.scales"
            w_info = db.info(exp_w)
            s_info = db.info(exp_s)
            if w_info["dtype"] != "U32" or w_info["shape"] != [n_exp, shape[0], shape[1] // 8]:
                raise ValueError(f"{exp_w}: unexpected MXFP4 expert shape {w_info}")
            if s_info["dtype"] != "U8" or s_info["shape"] != [n_exp, shape[0], shape[1] // 32]:
                raise ValueError(f"{exp_s}: unexpected MXFP4 scale shape {s_info}")
            consumed.add(exp_w)
            consumed.add(exp_s)
            plan.append(
                TensorPlan(
                    f"{dst}.ffn_{part}_exps.weight",
                    (*reversed(shape), n_exp),
                    QTYPE_MXFP4,
                    "experts",
                    source=exp_w,
                    expert_layer=layer,
                    expert_part=part,
                    expert_count=n_exp,
                )
            )

    if trunk:
        regular("token_embd.weight", "embed.weight", (vocab, dim), QTYPE_F16, "embedding")
        regular("output_norm.weight", "norm.weight", (dim,), QTYPE_F32, "norm")
        regular("output.weight", "head.weight", (vocab, dim), QTYPE_Q8_0, "output")

    for layer in range(c["num_hidden_layers"] if trunk else 0):
        src, dst = f"layers.{layer}", f"blk.{layer}"

        def middle(src=src, dst=dst, layer=layer):
            if layer in c["kv_source_layer_ids"]:
                for target, source, shape, qt in (
                    ("attn_compressor_kv.weight", "compressor.wkv.weight", (hd, dim), QTYPE_F16),
                    ("attn_compressor_norm.weight", "compressor.norm.weight", (hd,), QTYPE_F32),
                    ("indexer.attn_k.weight", "indexer.wk.weight", (idim, hd), QTYPE_F16),
                    ("indexer.k_norm.weight", "indexer.k_norm.weight", (idim,), QTYPE_F32),
                ):
                    regular(f"{dst}.{target}", f"{src}.attn.{source}", shape, qt, "compressor")
                if c["compress_ratios"][layer] > 1:
                    regular(f"{dst}.attn_compressor_gate.weight", f"{src}.attn.compressor.wgate.weight", (hd, dim), QTYPE_F16, "compressor")
            if layer in c["index_source_layer_ids"]:
                regular(f"{dst}.indexer.attn_q_b.weight", f"{src}.attn.indexer.wq_b.weight", (ih * idim, qrank), QTYPE_F16, "indexer")
                regular(f"{dst}.indexer.proj.weight", f"{src}.attn.indexer.weights_proj.weight", (ih, dim), QTYPE_F16, "indexer")

        block(src, dst, experts, layer, middle)
        if layer in c["engram_layer_ids"]:
            index = c["engram_layer_ids"].index(layer)
            rows = c["engram_num_embeddings"][index]
            eng_prefix = f"{LM_PREFIX}{src}.engram.embed"
            w_info = db.info(f"{eng_prefix}.weight")
            s_info = db.info(f"{eng_prefix}.scales")
            b_info = db.info(f"{eng_prefix}.biases")
            if w_info["dtype"] != "U32" or w_info["shape"] != [rows, 32]:
                raise ValueError(f"{eng_prefix}.weight: unexpected shape {w_info}")
            if s_info["dtype"] != "BF16" or s_info["shape"] != [rows, 8]:
                raise ValueError(f"{eng_prefix}.scales: unexpected shape {s_info}")
            if b_info["dtype"] != "BF16" or b_info["shape"] != [rows, 8]:
                raise ValueError(f"{eng_prefix}.biases: unexpected shape {b_info}")
            consumed.update((f"{eng_prefix}.weight", f"{eng_prefix}.scales", f"{eng_prefix}.biases"))
            disk.append(
                TensorPlan(
                    f"{dst}.engram_embd.weight",
                    (264, rows),
                    QTYPE_I8,
                    "engram_disk",
                    source=f"{eng_prefix}.weight",
                    raw_copy=True,
                )
            )
            for part in ("q", "k"):
                regular(f"{dst}.engram_{part}_norm.weight", f"{src}.engram.{part}_weight", (hc, dim), QTYPE_F32, "engram")
            regular(f"{dst}.engram_kv.weight", f"{src}.engram.wkv.weight", ((hc + 1) * dim, 24 * 256), QTYPE_F16, "engram")

    trunk_plan, plan = plan, []
    stages = c["num_nextn_predict_layers"] if dspark != "none" else 0
    for stage in range(stages):
        src, dst, layer = f"mtp.{stage}", f"mtp.{stage}", c["num_hidden_layers"] + stage
        if stage == 0:
            regular(f"{dst}.main_proj.weight", f"{src}.main_proj.weight", (dim, len(c["dspark_target_layer_ids"]) * dim), QTYPE_Q8_0, "dspark")
            regular(f"{dst}.main_norm.weight", f"{src}.main_norm.weight", (dim,), QTYPE_F32, "dspark")
        block(src, dst, c["dspark_n_routed_experts"], layer)
        if stage + 1 == stages:
            rank = c["dspark_markov_rank"]
            regular(f"{dst}.norm.weight", f"{src}.norm.weight", (dim,), QTYPE_F32, "dspark")
            regular(f"{dst}.markov_head.markov_w1.weight", f"{src}.markov_head.embed.weight", (vocab, rank), QTYPE_F16, "dspark")
            regular(f"{dst}.markov_head.markov_w2.weight", f"{src}.markov_head.head.weight", (vocab, rank), QTYPE_F16, "dspark")
            regular(f"{dst}.confidence_head.proj.weight", f"{src}.confidence_head.proj.weight", (1, dim + rank), QTYPE_F32, "dspark")

    draft_plan = plan
    omitted = {name for name in db.tensors if name.startswith(("vision.", "aligner.", "image_"))}
    if not stages:
        omitted |= {name for name in db.tensors if name.startswith(f"{LM_PREFIX}mtp.")}
    if not trunk:
        omitted |= {name for name in db.tensors if name.startswith(LM_PREFIX) and not name.startswith(f"{LM_PREFIX}mtp.")}
    if consumed | omitted != set(db.tensors):
        diff = sorted((set(db.tensors) - consumed - omitted) | (consumed - set(db.tensors)))
        raise ValueError(f"unclaimed or mismatched source tensors: {diff[:10]}")

    main_plan = trunk_plan + disk
    for items in (main_plan, draft_plan if dspark == "separate" else []):
        offset = 0
        for item in items:
            item.offset = offset
            item.nbytes = qtype_nbytes(item.qtype, item.shape)
            offset += align(item.nbytes, GGUF_ALIGNMENT)
    return main_plan, draft_plan if dspark == "separate" else []


def write_engram_streaming(fp, item: TensorPlan, db: NocacheSourceDB, packer: FastPacker, threads: int) -> None:
    """以固定 65,536 行分块流式解包 oQ4e 4-bit affine Engram 并写入 DS4 264B/行格式。

    关键参数:
        fp: 输出 GGUF 文件对象。
        item: Engram 张量计划项。
        db: safetensors 数据源。
        packer: FastPacker C 加速实例。
        threads: 并行线程数。

    返回值:
        无。
    """
    np = packer.np
    w_key = item.source
    s_key = w_key.removesuffix(".weight") + ".scales"
    b_key = w_key.removesuffix(".weight") + ".biases"
    total_rows = item.shape[1]
    chunk_rows = 65536
    out_buf = np.empty(chunk_rows * 264, dtype=np.uint8)

    w_info = db.info(w_key)
    s_info = db.info(s_key)
    b_info = db.info(b_key)
    w_fd = db._fd(w_info["shard"])
    s_fd = db._fd(s_info["shard"])
    b_fd = db._fd(b_info["shard"])

    last_report = time.monotonic()
    for start in range(0, total_rows, chunk_rows):
        count = min(chunk_rows, total_rows - start)
        w_bytes = os.pread(w_fd, count * 128, w_info["offset"] + start * 128)
        s_bytes = os.pread(s_fd, count * 16, s_info["offset"] + start * 16)
        b_bytes = os.pread(b_fd, count * 16, b_info["offset"] + start * 16)
        if len(w_bytes) != count * 128 or len(s_bytes) != count * 16 or len(b_bytes) != count * 16:
            raise ValueError(f"{item.name}: short read near row {start}")
        w_arr = np.frombuffer(w_bytes, dtype=np.uint8)
        s_arr = np.frombuffer(s_bytes, dtype="<u2")
        b_arr = np.frombuffer(b_bytes, dtype="<u2")
        rc = packer.lib.oq4e_pack_engram_chunk(
            w_arr.ctypes.data, s_arr.ctypes.data, b_arr.ctypes.data, out_buf.ctypes.data, count, threads
        )
        if rc != 0:
            raise ValueError(f"{item.name}: oq4e_pack_engram_chunk failed at row {start} (rc={rc})")
        fp.write(memoryview(out_buf)[: count * 264])
        now = time.monotonic()
        if now - last_report >= 10.0:
            pct = (start + count) * 100.0 / total_rows
            print(f"  {item.name}: {start + count}/{total_rows} rows ({pct:.1f}%)", flush=True)
            last_report = now


def write_gguf_fast(args, plan: list[TensorPlan], records: list[bytes], db: NocacheSourceDB, packer: FastPacker, out: str) -> None:
    """写出单个 GGUF 文件（支持断点续传、F_NOCACHE 以及批量持久化日志）。

    关键参数:
        args: 命令行参数对象。
        plan: 张量计划列表。
        records: GGUF 元数据 KV 记录字节列表。
        db: safetensors 数据源。
        packer: FastPacker 实例。
        out: 目标 GGUF 文件路径。

    返回值:
        无。
    """
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    data_start, data_bytes = print_plan(plan, records, [], GGUF_ALIGNMENT)
    partial, journal = out + ".partial", out + ".partial.json"
    signature = conversion_signature(plan, records, [], None)
    source_identity = [(name, db.info(name)) for name in sorted(db.tensors)]
    signature = hashlib.sha256((signature + json.dumps(source_identity, sort_keys=True)).encode()).hexdigest()

    if os.path.exists(out):
        raise ValueError(f"refusing to overwrite {out}")
    completed = 0
    if os.path.exists(partial) or os.path.exists(journal):
        if not args.resume or not (os.path.exists(partial) and os.path.exists(journal)):
            raise ValueError("partial file and journal require --resume")
        completed = load_resume_state(journal, signature, plan)

    end = data_start + (plan[completed - 1].offset + align(plan[completed - 1].nbytes, GGUF_ALIGNMENT) if completed else 0)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free
    if free < data_start + data_bytes - end + (32 << 30):
        raise ValueError("insufficient disk space for remaining output plus 32 GiB reserve")

    header = b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(records))
    header += b"".join(records) + b"".join(tensor_header(item) for item in plan)
    header += bytes(data_start - len(header))

    if os.path.exists(partial):
        with open(partial, "rb") as check_fp:
            enable_nocache(check_fp.fileno())
            if check_fp.read(data_start) != header or os.fstat(check_fp.fileno()).st_size < end:
                raise ValueError("partial GGUF is truncated or has a different header")
    else:
        with open(partial, "xb") as init_fp:
            enable_nocache(init_fp.fileno())
            init_fp.write(header)
            init_fp.flush()
            os.fsync(init_fp.fileno())
        save_resume_state(journal, signature, 0)

    t0 = time.monotonic()
    bytes_since_sync = 0
    with open(partial, "r+b", buffering=8 << 20) as fp:
        enable_nocache(fp.fileno())
        fp.truncate(end)
        fp.seek(end)
        for index in range(completed, len(plan)):
            item = plan[index]
            started = time.monotonic()
            if fp.tell() != data_start + item.offset:
                raise ValueError(f"incorrect offset for {item.name}: {fp.tell()} != {data_start + item.offset}")
            if item.role == "engram_disk":
                write_engram_streaming(fp, item, db, packer, args.threads)
            elif item.is_expert:
                write_all_chunked(fp, packer.pack_mxfp4_experts(db, item.source, item.nbytes, args.threads))
            else:
                write_all_chunked(fp, packer.encode_regular(db, item.source, item.qtype, item.nbytes, args.threads))
            if fp.tell() != data_start + item.offset + item.nbytes:
                raise ValueError(f"incorrect payload size for {item.name}")
            pad_len = align(item.nbytes, GGUF_ALIGNMENT) - item.nbytes
            if pad_len:
                fp.write(bytes(pad_len))
            bytes_since_sync += align(item.nbytes, GGUF_ALIGNMENT)
            if bytes_since_sync >= (8 << 30) or index + 1 == len(plan):
                fp.flush()
                os.fsync(fp.fileno())
                save_resume_state(journal, signature, index + 1)
                bytes_since_sync = 0
            if item.nbytes >= (256 << 20) or (index + 1) % 50 == 0 or index + 1 == len(plan):
                elapsed = time.monotonic() - t0
                print(
                    f"[{index + 1}/{len(plan)}] {item.name}: {item.nbytes / (1 << 30):.3f} GiB "
                    f"in {time.monotonic() - started:.2f}s (total {elapsed:.1f}s)",
                    flush=True,
                )
    os.rename(partial, out)
    if os.path.exists(journal):
        os.unlink(journal)


def main() -> None:
    """命令行主入口：解析参数并执行 dry-run 或本地 GGUF 转换。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oq4e", required=True, help="local MLX oQ4e-mtp checkpoint directory")
    parser.add_argument("--out", help="output path for main MXFP4 language GGUF")
    parser.add_argument("--dspark-out", help="output path for DSpark MXFP4 support GGUF")
    parser.add_argument("--vision-out", help="output path for Vision BF16 encoder GGUF")
    parser.add_argument("--source-revision", default=DEFAULT_REVISION)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    suffix = "dylib" if sys.platform == "darwin" else "so"
    parser.add_argument(
        "--oq4e-library",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), f"liboq4epack.{suffix}"),
    )
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("source revision must be a 40-char hex hash")
    if not 1 <= args.threads <= 32:
        parser.error("threads must be between 1 and 32")
    if not (args.out or args.dspark_out or args.vision_out):
        parser.error("at least one of --out, --dspark-out, or --vision-out is required")

    packer = FastPacker(args.oq4e_library)
    db = NocacheSourceDB(args.oq4e, index_validator=lambda _: None, scale_validator=lambda _: None)
    try:
        if args.out or args.dspark_out:
            dspark_mode = "separate" if args.dspark_out else "none"
            config, records = metadata(args.oq4e, args.source_revision)
            plan, draft = build_oq4e_plan(db, config, dspark=dspark_mode, trunk=bool(args.out))
            quant_kv = [
                kv_string("deepseek41.quantization", QUANTIZATION["mxfp4"]),
                kv_string("deepseek41.calibration", "weight-energy bootstrap"),
            ]
            records += quant_kv
            support_kv = (
                [
                    kv_string("general.architecture", "deepseek41-dspark"),
                    kv_string("dspark.target_architecture", "deepseek41"),
                    kv_string("general.name", "DeepSeek V4.1 Flash DSpark"),
                    kv_string("general.source.revision", args.source_revision),
                    kv_u32("general.alignment", GGUF_ALIGNMENT),
                ]
                + dspark_records(config)
                + quant_kv
            )
            outputs = ([(args.out, plan, records)] if args.out else []) + (
                [(args.dspark_out, draft, support_kv)] if args.dspark_out else []
            )
            for out_path, items, kv in outputs:
                if args.dry_run:
                    print_plan(items, kv, [], GGUF_ALIGNMENT)
                else:
                    write_gguf_fast(args, items, kv, db, packer, out_path)

        if args.vision_out:
            vis_records = vision_metadata(args.oq4e, args.source_revision)
            vis_plan = build_vision_plan(db)
            if args.dry_run:
                print_plan(vis_plan, vis_records, [])
            else:
                os.makedirs(os.path.dirname(os.path.abspath(args.vision_out)), exist_ok=True)
                write_vision_gguf(args.vision_out, vis_plan, vis_records, db, overwrite=False)
                validate_vision_gguf(args.vision_out, vis_plan, vis_records, db, True, None)
                print(f"Vision GGUF written and validated: {args.vision_out}", flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"deepseek41-from-oq4e: {exc}")
