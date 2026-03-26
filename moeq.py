#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoeQun (萌えキュン) - MoEモデルのエキスパートをメモリ階層に自動最適配置

"Your experts go where they belong — kyun!"

MoEモデルの常時アクティブ部分 (Attention, Dense FFN, Shared Expert) を
VRAM (高速側) に、ルーティングエキスパート (大部分の重み) をシステムRAM
(低速側) に自動配置し、llama.cpp を最適な設定で起動するラッパーツール。

NVIDIA (CUDA) / AMD (ROCm) 自動検出対応。

License: MIT
"""

__version__ = "0.1.0"
__app_name__ = "MoeQun"

import argparse
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ============================================================
# アスキーアートバナー
# ============================================================

BANNER = r"""
  ╔══════════════════════════════════════════════════╗
  ║                                                  ║
  ║    ╔╦╗╔═╗╔═╗╔═╗ ╦ ╦╔╗╔                         ║
  ║    ║║║║ ║║╣ ║═╬╗║ ║║║║   v{version}             ║
  ║    ╩ ╩╚═╝╚═╝╚═╝╚╚═╝╝╚╝                         ║
  ║                                                  ║
  ║    萌えキュン - MoE Smart Expert Placement        ║
  ║    "Your experts go where they belong — kyun!"   ║
  ║                                                  ║
  ╚══════════════════════════════════════════════════╝
""".format(version=__version__)


# ============================================================
# GGUF パーサー
# ============================================================

GGUF_MAGIC = 0x46475547  # "GGUF"

GGUF_METADATA_VALUE_TYPE = {
    0: ("uint8", "B", 1),
    1: ("int8", "b", 1),
    2: ("uint16", "H", 2),
    3: ("int16", "h", 2),
    4: ("uint32", "I", 4),
    5: ("int32", "i", 4),
    6: ("float32", "f", 4),
    7: ("bool", "?", 1),
    8: ("string", None, None),
    9: ("array", None, None),
    10: ("uint64", "Q", 8),
    11: ("int64", "q", 8),
    12: ("float64", "d", 8),
}

# GGML量子化タイプごとのバイト/要素 (概算)
GGML_TYPE_BPE = {
    0: 4.0,      # F32
    1: 2.0,      # F16
    2: 0.5625,   # Q4_0   (18 bytes / 32 elements)
    3: 0.625,    # Q4_1   (20 / 32)
    6: 0.6875,   # Q5_0   (22 / 32)
    7: 0.75,     # Q5_1   (24 / 32)
    8: 1.0625,   # Q8_0   (34 / 32)
    9: 1.125,    # Q8_1   (36 / 32)
    10: 0.5625,  # Q2_K   (18 / 32)  概算
    11: 0.6875,  # Q3_K   (22 / 32)  概算
    12: 0.5625,  # Q4_K   (18 / 32)  概算
    13: 0.6875,  # Q5_K   (22 / 32)  概算
    14: 1.0625,  # Q6_K   (34 / 32)  概算
    15: 0.5,     # IQ2_XXS
    16: 0.5625,  # IQ2_XS
    17: 0.625,   # IQ3_XXS
    18: 0.5,     # IQ1_S
    19: 0.5625,  # IQ4_NL
    20: 0.6875,  # IQ3_S
    21: 0.75,    # IQ2_S
    22: 0.5625,  # IQ4_XS
    28: 1.0,     # BF16
    30: 1.0,     # Q8_0_X2  概算
}


def _read_string(f) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def _read_value(f, vtype: int):
    if vtype == 8:  # string
        return _read_string(f)
    elif vtype == 9:  # array
        atype = struct.unpack("<I", f.read(4))[0]
        alen = struct.unpack("<Q", f.read(8))[0]
        return [_read_value(f, atype) for _ in range(alen)]
    else:
        info = GGUF_METADATA_VALUE_TYPE.get(vtype)
        if info is None:
            raise ValueError(f"Unknown GGUF metadata type: {vtype}")
        _, fmt, size = info
        return struct.unpack(f"<{fmt}", f.read(size))[0]


@dataclass
class TensorEntry:
    name: str
    n_dims: int
    dims: list[int]
    dtype: int
    offset: int
    size_bytes: int


@dataclass
class GGUFModelInfo:
    """GGUFファイルから抽出したモデル情報"""
    path: str
    architecture: str = ""
    num_layers: int = 0
    num_experts: int = 0
    num_experts_used: int = 0
    num_attention_heads: int = 0
    num_kv_heads: int = 0
    embedding_length: int = 0
    has_shared_experts: bool = False
    num_shared_experts: int = 0
    total_size_bytes: int = 0
    tensors: list[TensorEntry] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    @property
    def expert_sparsity(self) -> float:
        """スパース率: 1トークンあたり使われないエキスパートの割合"""
        if self.num_experts <= 0:
            return 0.0
        return 1.0 - (self.num_experts_used / self.num_experts)

    def tensor_size_map(self) -> dict[str, int]:
        """テンソル名 → サイズ"""
        return {t.name: t.size_bytes for t in self.tensors}

    def always_active_size(self) -> int:
        """常時アクティブなテンソルの合計サイズ"""
        return sum(t.size_bytes for t in self.tensors
                   if not _is_routed_expert(t.name))

    def routed_expert_size(self) -> int:
        """ルーティングエキスパートの合計サイズ"""
        return sum(t.size_bytes for t in self.tensors
                   if _is_routed_expert(t.name))

    def expert_size_per_layer(self) -> dict[int, int]:
        """レイヤーID → そのレイヤーのルーティングエキスパートサイズ"""
        result: dict[int, int] = {}
        for t in self.tensors:
            if _is_routed_expert(t.name):
                m = re.search(r"blk\.(\d+)\.", t.name)
                if m:
                    lid = int(m.group(1))
                    result[lid] = result.get(lid, 0) + t.size_bytes
        return result

    def dense_layer_ids(self) -> list[int]:
        """MoEエキスパートを持たない (Dense) レイヤーのID一覧"""
        expert_layers = set(self.expert_size_per_layer().keys())
        return [i for i in range(self.num_layers) if i not in expert_layers]


# ルーティングエキスパート判定パターン
_ROUTED_EXPERT_PATTERNS = [
    re.compile(r"ffn_(up|gate|down)_exps"),
    re.compile(r"\.experts\.\d+\."),
    re.compile(r"\.moe\.experts\."),
    re.compile(r"ffn_exp_"),
]


def _is_routed_expert(name: str) -> bool:
    return any(p.search(name) for p in _ROUTED_EXPERT_PATTERNS)


def parse_gguf(filepath: str) -> GGUFModelInfo:
    """GGUFファイルを解析"""
    info = GGUFModelInfo(path=filepath)

    with open(filepath, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"GGUFファイルではありません (magic: {hex(magic)})")

        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_metadata = struct.unpack("<Q", f.read(8))[0]

        # メタデータ
        metadata = {}
        for _ in range(n_metadata):
            key = _read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            value = _read_value(f, vtype)
            metadata[key] = value

        info.metadata = metadata

        arch = metadata.get("general.architecture", "unknown")
        info.architecture = arch
        p = f"{arch}."

        info.num_layers = metadata.get(f"{p}block_count", 0)
        info.num_experts = metadata.get(f"{p}expert_count", 0)
        info.num_experts_used = metadata.get(f"{p}expert_used_count", 0)
        info.num_attention_heads = metadata.get(f"{p}attention.head_count", 0)
        info.num_kv_heads = metadata.get(
            f"{p}attention.head_count_kv",
            info.num_attention_heads
        )
        info.embedding_length = metadata.get(f"{p}embedding_length", 0)

        n_shared = metadata.get(f"{p}expert_shared_count", 0)
        info.num_shared_experts = n_shared
        info.has_shared_experts = n_shared > 0

        # テンソル
        tensors = []
        for _ in range(n_tensors):
            tname = _read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ttype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]

            n_elements = math.prod(dims) if dims else 0
            bpe = GGML_TYPE_BPE.get(ttype, 2.0)
            size_bytes = int(n_elements * bpe)

            tensors.append(TensorEntry(
                name=tname,
                n_dims=n_dims,
                dims=dims,
                dtype=ttype,
                offset=offset,
                size_bytes=size_bytes,
            ))

        info.tensors = tensors
        info.total_size_bytes = sum(t.size_bytes for t in tensors)

    return info


# ============================================================
# ハードウェア検出
# ============================================================

@dataclass
class GPUInfo:
    index: int
    name: str
    vram_total_bytes: int
    vram_free_bytes: int
    backend: str  # "cuda" | "rocm" | "metal"

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_bytes / (1024**3)

    @property
    def vram_free_gb(self) -> float:
        return self.vram_free_bytes / (1024**3)

    @property
    def device_tag(self) -> str:
        """llama.cppの -ot で使うデバイス名"""
        if self.backend == "cuda":
            return f"CUDA{self.index}"
        elif self.backend == "rocm":
            return f"HIP{self.index}"
        elif self.backend == "metal":
            return "Metal"
        return f"CUDA{self.index}"


def detect_gpus() -> list[GPUInfo]:
    gpus: list[GPUInfo] = []

    # NVIDIA
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,name,memory.total,memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10
            )
            for line in r.stdout.strip().split("\n"):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                gpus.append(GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    vram_total_bytes=int(parts[2]) * 1024 * 1024,
                    vram_free_bytes=int(parts[3]) * 1024 * 1024,
                    backend="cuda",
                ))
        except Exception:
            pass

    # AMD
    if not gpus and shutil.which("rocm-smi"):
        try:
            r = subprocess.run(
                ["rocm-smi", "--showmeminfo", "vram", "--json"],
                capture_output=True, text=True, timeout=10
            )
            data = json.loads(r.stdout)
            for key, val in data.items():
                if not key.startswith("card"):
                    continue
                idx = int(re.sub(r"[^0-9]", "", key))
                total = int(val.get("VRAM Total Memory (B)", 0))
                used = int(val.get("VRAM Total Used Memory (B)", 0))

                # GPU名の取得
                gpu_name = f"AMD Radeon (card{idx})"
                try:
                    r2 = subprocess.run(
                        ["rocm-smi", "--showproductname", "--json"],
                        capture_output=True, text=True, timeout=5
                    )
                    name_data = json.loads(r2.stdout)
                    card_key = f"card{idx}"
                    if card_key in name_data:
                        gpu_name = name_data[card_key].get(
                            "Card SKU", gpu_name
                        )
                except Exception:
                    pass

                gpus.append(GPUInfo(
                    index=idx,
                    name=gpu_name,
                    vram_total_bytes=total,
                    vram_free_bytes=total - used,
                    backend="rocm",
                ))
        except Exception:
            pass

    # macOS Metal (簡易)
    if not gpus and platform.system() == "Darwin":
        try:
            r = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True, text=True, timeout=10
            )
            data = json.loads(r.stdout)
            displays = data.get("SPDisplaysDataType", [])
            for i, d in enumerate(displays):
                vram_str = d.get("sppci_vram", "0")
                vram_mb = int(re.sub(r"[^0-9]", "", vram_str) or "0")
                gpus.append(GPUInfo(
                    index=i,
                    name=d.get("sppci_model", "Apple GPU"),
                    vram_total_bytes=vram_mb * 1024 * 1024,
                    vram_free_bytes=vram_mb * 1024 * 1024,  # macOSは動的
                    backend="metal",
                ))
        except Exception:
            pass

    return gpus


def get_available_ram_bytes() -> int:
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif platform.system() == "Darwin":
            # macOS: vm_stat から空きページ数を概算
            r = subprocess.run(
                ["vm_stat"], capture_output=True, text=True
            )
            free = 0
            for line in r.stdout.split("\n"):
                if "Pages free" in line or "Pages inactive" in line:
                    m = re.search(r"(\d+)", line.split(":")[1])
                    if m:
                        free += int(m.group(1)) * 4096
            return free
    except Exception:
        pass
    return 32 * 1024**3  # フォールバック 32GB


# ============================================================
# オフロード戦略
# ============================================================

VRAM_SAFETY_MARGIN = 0.85  # VRAMの85%を使用上限とする


@dataclass
class OffloadPlan:
    """最適化されたオフロード配置計画"""
    model_name: str = ""
    gpu_layers: int = 0
    override_tensor_expr: str = ""

    expert_layers_on_gpu: list[int] = field(default_factory=list)
    expert_layers_on_cpu: list[int] = field(default_factory=list)
    dense_layers: list[int] = field(default_factory=list)

    vram_usage_bytes: int = 0
    ram_usage_bytes: int = 0
    kv_cache_bytes: int = 0

    context_size: int = 8192
    batch_size: int = 4096
    threads: int = 0

    backend: str = "cuda"
    device_tag: str = "CUDA0"
    multi_gpu: bool = False

    warnings: list[str] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)

    def to_llama_args(self) -> list[str]:
        args = [
            "-ngl", str(self.gpu_layers),
            "-c", str(self.context_size),
            "-fa", "on",
            "-b", str(self.batch_size),
            "-ub", str(self.batch_size),
            "--no-mmap",
        ]
        if self.threads > 0:
            args.extend(["-t", str(self.threads)])
        if self.override_tensor_expr:
            args.extend(["-ot", self.override_tensor_expr])
        return args


def compute_plan(
    model: GGUFModelInfo,
    gpus: list[GPUInfo],
    context_size: int = 8192,
    ram_limit_gb: Optional[float] = None,
    threads: Optional[int] = None,
) -> OffloadPlan:
    """モデルとハードウェアから最適配置を計算"""

    plan = OffloadPlan(
        model_name=Path(model.path).stem,
        gpu_layers=model.num_layers + 1,
        context_size=context_size,
        batch_size=4096,
    )

    # スレッド数
    if threads:
        plan.threads = threads
    else:
        cpu_count = os.cpu_count() or 8
        plan.threads = max(4, cpu_count - 2)  # OS用に2コア残す

    if not gpus:
        # GPU無し: 全CPUモード
        plan.gpu_layers = 0
        plan.ram_usage_bytes = model.total_size_bytes
        plan.tips.append("GPUが検出されませんでした。CPU専用モードで動作します。")
        return plan

    primary = gpus[0]
    plan.backend = primary.backend
    plan.device_tag = primary.device_tag
    plan.multi_gpu = len(gpus) > 1

    total_vram_free = sum(g.vram_free_bytes for g in gpus)
    usable_vram = int(total_vram_free * VRAM_SAFETY_MARGIN)

    # KVキャッシュ推定
    head_dim = model.embedding_length // max(model.num_attention_heads, 1)
    kv_heads = model.num_kv_heads or model.num_attention_heads
    # KV: 2 (K+V) * num_layers * kv_heads * head_dim * context * 2bytes (FP16)
    kv_estimate = 2 * model.num_layers * kv_heads * head_dim * context_size * 2
    # DeepSeek MLA ではもっと小さいが安全側で推定
    kv_estimate = min(kv_estimate, usable_vram // 3)
    plan.kv_cache_bytes = kv_estimate

    # 計算バッファ推定
    compute_buf = plan.batch_size * model.embedding_length * 8
    available = usable_vram - kv_estimate - compute_buf

    if not model.is_moe:
        # --- Dense モデル ---
        if model.total_size_bytes <= available:
            plan.vram_usage_bytes = model.total_size_bytes
        else:
            bpl = model.total_size_bytes / max(model.num_layers, 1)
            fit = int(available / bpl)
            plan.gpu_layers = min(fit, model.num_layers)
            plan.vram_usage_bytes = int(fit * bpl)
            plan.ram_usage_bytes = model.total_size_bytes - plan.vram_usage_bytes
            plan.warnings.append(
                f"Denseモデル: VRAM不足 → {plan.gpu_layers}/{model.num_layers}層のみGPU"
            )
        return plan

    # --- MoE モデル: 核心ロジック ---
    always_active = model.always_active_size()
    expert_per_layer = model.expert_size_per_layer()
    dense_layers = model.dense_layer_ids()
    plan.dense_layers = dense_layers

    if always_active > available:
        plan.warnings.append(
            f"常時アクティブ部分 ({always_active / 1e9:.1f}GB) が "
            f"利用可能VRAM ({available / 1e9:.1f}GB) を超えています"
        )
        bpl = model.total_size_bytes / max(model.num_layers, 1)
        fit = int(available / bpl)
        plan.gpu_layers = min(fit, model.num_layers)
        plan.vram_usage_bytes = int(fit * bpl)
        plan.ram_usage_bytes = model.total_size_bytes - plan.vram_usage_bytes
        return plan

    # エキスパートをレイヤー順にVRAMに詰める
    remaining = available - always_active
    gpu_exp_layers = []
    cpu_exp_layers = []

    sorted_layer_ids = sorted(expert_per_layer.keys())
    for lid in sorted_layer_ids:
        layer_size = expert_per_layer[lid]
        if remaining >= layer_size:
            gpu_exp_layers.append(lid)
            remaining -= layer_size
        else:
            cpu_exp_layers.append(lid)

    plan.expert_layers_on_gpu = gpu_exp_layers
    plan.expert_layers_on_cpu = cpu_exp_layers
    plan.vram_usage_bytes = (
        always_active +
        sum(expert_per_layer[l] for l in gpu_exp_layers) +
        kv_estimate + compute_buf
    )
    plan.ram_usage_bytes = sum(expert_per_layer[l] for l in cpu_exp_layers)

    # RAM容量チェック
    available_ram = get_available_ram_bytes()
    if ram_limit_gb:
        available_ram = min(available_ram, int(ram_limit_gb * 1e9))
    if plan.ram_usage_bytes > available_ram * 0.8:
        plan.warnings.append(
            f"CPU側 ({plan.ram_usage_bytes / 1e9:.1f}GB) が "
            f"利用可能RAM ({available_ram / 1e9:.1f}GB) の80%超"
        )

    # -ot 式の生成
    plan.override_tensor_expr = _build_ot(
        gpu_exp_layers, plan.device_tag, gpus
    )

    # Tips
    if cpu_exp_layers:
        pct = len(cpu_exp_layers) / (len(gpu_exp_layers) + len(cpu_exp_layers))
        plan.tips.append(
            f"エキスパートの {pct*100:.0f}% がCPU配置。"
            f"スパース率 {model.expert_sparsity*100:.0f}% のため、"
            f"各トークンで実際にCPUから読む量は限定的です。"
        )
    if plan.multi_gpu:
        plan.tips.append(
            "複数GPU検出。ik_llama.cpp の -sm graph で"
            "テンソル並列も検討してください。"
        )

    return plan


def _build_ot(
    gpu_layers: list[int],
    device: str,
    gpus: list[GPUInfo],
) -> str:
    """-ot (override-tensor) 引数を生成"""
    parts = []

    if gpu_layers:
        if len(gpus) == 1:
            regex = _layers_to_regex(gpu_layers)
            parts.append(f"blk\\.({regex})\\.={device}")
        else:
            # マルチGPU: レイヤーを均等分割
            chunk_size = max(1, len(gpu_layers) // len(gpus))
            for i, gpu in enumerate(gpus):
                start = i * chunk_size
                end = start + chunk_size if i < len(gpus) - 1 else len(gpu_layers)
                chunk = gpu_layers[start:end]
                if chunk:
                    regex = _layers_to_regex(chunk)
                    parts.append(f"blk\\.({regex})\\.={gpu.device_tag}")

    parts.append("exps=CPU")
    return ",".join(parts)


def _layers_to_regex(layers: list[int]) -> str:
    return "|".join(str(l) for l in sorted(layers))


def _format_ranges(layers: list[int]) -> str:
    if not layers:
        return "(なし)"
    ranges = []
    s = layers[0]
    e = s
    for l in sorted(layers)[1:]:
        if l == e + 1:
            e = l
        else:
            ranges.append(f"{s}-{e}" if s != e else str(s))
            s = e = l
    ranges.append(f"{s}-{e}" if s != e else str(s))
    return ", ".join(ranges)


# ============================================================
# レポート表示
# ============================================================

def _bar(ratio: float, width: int = 30) -> str:
    filled = int(ratio * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {ratio*100:.1f}%"


def print_report(model: GGUFModelInfo, plan: OffloadPlan, gpus: list[GPUInfo]):
    print(BANNER)

    # --- モデル ---
    print("  📦 モデル")
    print(f"     ファイル       : {Path(model.path).name}")
    print(f"     アーキテクチャ : {model.architecture}")
    print(f"     総サイズ       : {model.total_size_bytes / 1e9:.2f} GB")
    print(f"     レイヤー数     : {model.num_layers}")

    if model.is_moe:
        print(f"     MoE            : {model.num_experts} experts "
              f"(Active: {model.num_experts_used})")
        if model.has_shared_experts:
            print(f"     Shared Experts : {model.num_shared_experts}")
        print(f"     スパース率     : {model.expert_sparsity * 100:.1f}%")
        print(f"     常時アクティブ : {model.always_active_size() / 1e9:.2f} GB  "
              f"← VRAM優先")
        print(f"     ルーティングExp: {model.routed_expert_size() / 1e9:.2f} GB  "
              f"← CPU配置候補")
        if model.dense_layer_ids():
            print(f"     Denseレイヤー  : {_format_ranges(model.dense_layer_ids())}")
    else:
        print(f"     MoE            : いいえ (Denseモデル)")

    # --- ハードウェア ---
    print(f"\n  🖥️  ハードウェア")
    for gpu in gpus:
        used = gpu.vram_total_bytes - gpu.vram_free_bytes
        ratio = used / max(gpu.vram_total_bytes, 1)
        print(f"     GPU {gpu.index}: {gpu.name} ({gpu.backend.upper()})")
        print(f"       VRAM {_bar(ratio)} "
              f" {gpu.vram_free_gb:.1f} / {gpu.vram_total_gb:.1f} GB 空き")

    ram_bytes = get_available_ram_bytes()
    print(f"     RAM (利用可能) : {ram_bytes / 1e9:.1f} GB")
    print(f"     CPUスレッド    : {plan.threads}")

    # --- 配置戦略 ---
    print(f"\n  🎯 配置戦略")
    if model.is_moe:
        n_gpu = len(plan.expert_layers_on_gpu)
        n_cpu = len(plan.expert_layers_on_cpu)
        total = n_gpu + n_cpu

        print(f"     ┌─ VRAM (高速) ─────────────────────────┐")
        print(f"     │  Attention + Dense FFN + Shared Expert │")
        print(f"     │  = 全 {model.num_layers} レイヤー (常時アクティブ)       │")
        if n_gpu > 0:
            print(f"     │  + Routed Expert: {n_gpu}/{total} レイヤー       │")
            print(f"     │    Layers: {_format_ranges(plan.expert_layers_on_gpu):<24s} │")
        print(f"     │  KVキャッシュ: {plan.kv_cache_bytes / 1e9:.2f} GB              │")
        print(f"     │  合計: ~{plan.vram_usage_bytes / 1e9:.1f} GB"
              f"{' ' * max(0, 27 - len(f'{plan.vram_usage_bytes/1e9:.1f}'))}│")
        print(f"     └───────────────────────────────────────┘")
        print(f"            │ PCIe (選ばれたExpertのみ転送)")
        print(f"     ┌─ RAM (大容量) ────────────────────────┐")
        if n_cpu > 0:
            print(f"     │  Routed Expert: {n_cpu}/{total} レイヤー          │")
            print(f"     │    Layers: {_format_ranges(plan.expert_layers_on_cpu):<24s} │")
        else:
            print(f"     │  (全エキスパートがVRAMに収まりました!)   │")
        print(f"     │  合計: ~{plan.ram_usage_bytes / 1e9:.1f} GB"
              f"{' ' * max(0, 27 - len(f'{plan.ram_usage_bytes/1e9:.1f}'))}│")
        print(f"     └───────────────────────────────────────┘")
    else:
        print(f"     Denseモデル: {plan.gpu_layers}/{model.num_layers} レイヤー → GPU")

    # --- 警告 ---
    if plan.warnings:
        print(f"\n  ⚠️  警告")
        for w in plan.warnings:
            print(f"     {w}")

    # --- Tips ---
    if plan.tips:
        print(f"\n  💡 Tips")
        for t in plan.tips:
            print(f"     {t}")

    # --- コマンド ---
    print(f"\n  🚀 生成コマンド")
    args = plan.to_llama_args()
    print(f"     llama-server -m {Path(model.path).name} \\")
    for i, arg in enumerate(args):
        if arg.startswith("-"):
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                print(f"       {arg} {args[i + 1]} \\")
            else:
                print(f"       {arg} \\")
    print()


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        prog="moeq",
        description=f"{__app_name__} v{__version__} - "
                    f"MoEモデルのエキスパート自動最適配置ツール",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  moeq plan -m DeepSeek-V3-Q4_K_M.gguf          # 最適配置レポート
  moeq serve -m DeepSeek-V3-Q4_K_M.gguf         # llama-server起動
  moeq serve -m Qwen3-MoE-235B.gguf -c 32768    # コンテキスト指定
  moeq args -m model.gguf                        # 引数のみ出力
        """
    )
    sub = parser.add_subparsers(dest="command", help="コマンド")

    # 共通引数
    def add_common(p):
        p.add_argument("-m", "--model", required=True,
                       help="GGUFモデルファイルのパス")
        p.add_argument("-c", "--context-size", type=int, default=8192)
        p.add_argument("--ram-limit", type=float, default=None,
                       help="RAM使用上限 (GB)")
        p.add_argument("-t", "--threads", type=int, default=None)

    # plan
    p_plan = sub.add_parser("plan", help="最適配置をレポート表示")
    add_common(p_plan)

    # serve
    p_serve = sub.add_parser("serve", help="llama-serverを起動")
    add_common(p_serve)
    p_serve.add_argument("--llama-path", default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("extra", nargs=argparse.REMAINDER, default=[])

    # cli
    p_cli = sub.add_parser("cli", help="llama-cliを対話モードで起動")
    add_common(p_cli)
    p_cli.add_argument("--llama-path", default=None)
    p_cli.add_argument("extra", nargs=argparse.REMAINDER, default=[])

    # args
    p_args = sub.add_parser("args", help="llama.cpp引数のみ出力")
    add_common(p_args)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # 実行
    model = parse_gguf(args.model)
    gpus = detect_gpus()
    plan = compute_plan(
        model, gpus,
        context_size=args.context_size,
        ram_limit_gb=args.ram_limit,
        threads=args.threads,
    )

    if args.command == "args":
        print(" ".join(plan.to_llama_args()))
        return

    print_report(model, plan, gpus)

    if args.command == "plan":
        return

    # serve / cli
    binary_name = "llama-server" if args.command == "serve" else "llama-cli"
    llama_path = getattr(args, "llama_path", None)
    if llama_path:
        binary = os.path.join(llama_path, binary_name)
    else:
        binary = shutil.which(binary_name)

    if not binary:
        print(f"\n  ❌ {binary_name} が見つかりません。")
        print(f"     --llama-path で指定するか、PATHに追加してください。")
        sys.exit(1)

    cmd = [binary, "-m", args.model] + plan.to_llama_args()

    if args.command == "serve":
        cmd.extend(["--host", args.host, "--port", str(args.port)])

    extra = getattr(args, "extra", [])
    if extra:
        cmd.extend(extra)

    print(f"  🚀 起動中...\n")
    print(f"  $ {' '.join(cmd)}\n")
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
