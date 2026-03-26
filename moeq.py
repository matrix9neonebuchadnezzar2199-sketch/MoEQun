#!/usr/bin/env python3
"""
MoeQun (萌えキュン) v0.2.0 — MoE Smart Expert Placement
https://github.com/matrix9neonebuchadnezzar2199-sketch/MoEQun

llama.cpp の自動取得 → GGUF 解析 → MoE 最適配置 → 推論起動
Python 3.10+ 標準ライブラリのみ。pip 不要。
"""

__version__ = "0.2.0"

import argparse
import io
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ────────────────────────────────────────────
# 定数
# ────────────────────────────────────────────
VRAM_SAFETY = 0.85          # VRAM の 85% まで使う
KV_MB_PER_1K_TOKENS = 0.5   # MiB per 1k tokens (概算、モデル依存)
LLAMA_CPP_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
BIN_DIR_NAME = "bin"

BANNER = r"""
  __  __            ___
 |  \/  | ___   ___/ _ \ _   _ _ __
 | |\/| |/ _ \ / _ \ | | | | | | '_ \
 | |  | | (_) |  __/ |_| | |_| | | | |
 |_|  |_|\___/ \___|\__\_\\__,_|_| |_|
          萌えキュン  v{ver}
  MoE Smart Expert Placement for llama.cpp
"""

# ────────────────────────────────────────────
# GGUF パーサー (最小実装)
# ────────────────────────────────────────────
GGUF_MAGIC = 0x46554747  # "GGUF"

GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12


def _read_string(f) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def _read_value(f, vtype: int):
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    elif vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    elif vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    elif vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    elif vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    elif vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    elif vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    elif vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    elif vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    elif vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    elif vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    elif vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        return [_read_value(f, elem_type) for _ in range(count)]
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


@dataclass
class GGUFModelInfo:
    file_path: str = ""
    file_size_gb: float = 0.0
    arch: str = "unknown"
    n_layers: int = 0
    n_experts: int = 0
    n_experts_used: int = 0
    n_embd: int = 0
    n_head: int = 0
    n_head_kv: int = 0
    vocab_size: int = 0
    context_length: int = 0
    is_moe: bool = False
    sparsity: float = 0.0
    metadata: dict = field(default_factory=dict)
    tensor_names: list = field(default_factory=list)
    tensor_sizes: dict = field(default_factory=dict)  # name -> bytes
    # 推定サイズ (GB)
    est_attention_gb: float = 0.0
    est_expert_per_layer_gb: float = 0.0
    est_total_experts_gb: float = 0.0
    est_non_expert_gb: float = 0.0


def parse_gguf(path: str) -> GGUFModelInfo:
    """GGUF ファイルのヘッダ+メタデータを読み取り ModelInfo を返す"""
    info = GGUFModelInfo()
    info.file_path = path
    info.file_size_gb = os.path.getsize(path) / (1024 ** 3)

    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic: {hex(magic)})")

        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        # メタデータ読み取り
        meta = {}
        for _ in range(n_kv):
            key = _read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _read_value(f, vtype)
            meta[key] = val

        info.metadata = meta

        # テンソル情報読み取り
        tensor_info_list = []
        for _ in range(n_tensors):
            tname = _read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ttype = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            info.tensor_names.append(tname)
            tensor_info_list.append((tname, dims, ttype, offset))

    # メタデータから情報抽出
    def _get(key_suffix, default=0):
        for k, v in meta.items():
            if k.endswith(key_suffix):
                return v
        return default

    info.arch = _get(".architecture", _get("general.architecture", "unknown"))
    info.n_layers = int(_get(".block_count", _get("block_count", 0)))
    info.n_experts = int(_get(".expert_count", 0))
    info.n_experts_used = int(_get(".expert_used_count", 0))
    info.n_embd = int(_get(".embedding_length", 0))
    info.n_head = int(_get(".attention.head_count", 0))
    info.n_head_kv = int(_get(".attention.head_count_kv", 0))
    info.vocab_size = int(_get(".vocab_size", 0))
    info.context_length = int(_get(".context_length", 0))

    info.is_moe = info.n_experts > 1
    if info.is_moe and info.n_experts > 0 and info.n_experts_used > 0:
        info.sparsity = 1.0 - (info.n_experts_used / info.n_experts)
    else:
        info.sparsity = 0.0

    # テンソルサイズ推定 (ファイルサイズベース近似)
    # ヘッダ以降のデータ領域を n_tensors で割った概算
    expert_tensors = [t for t in info.tensor_names
                      if re.search(r"(ffn_(gate|down|up)_exps|experts?\.\d+\.|expert_gate|ffn_moe)", t)]
    if not expert_tensors:
        # フォールバック: "exp" を含むテンソル (embedding/output 除く)
        expert_tensors = [t for t in info.tensor_names
                          if "exp" in t.lower()
                          and not t.startswith("token_")
                          and not t.startswith("output")]

    non_expert_tensors = [t for t in info.tensor_names if t not in expert_tensors]

    total_tensors = len(info.tensor_names)
    if total_tensors > 0:
        avg_tensor_gb = info.file_size_gb / total_tensors
        info.est_total_experts_gb = len(expert_tensors) * avg_tensor_gb
        info.est_non_expert_gb = len(non_expert_tensors) * avg_tensor_gb

        if info.n_layers > 0 and len(expert_tensors) > 0:
            info.est_expert_per_layer_gb = info.est_total_experts_gb / info.n_layers
    else:
        info.est_non_expert_gb = info.file_size_gb

    # Attention 層推定 (非エキスパートの ~60% がアテンション)
    attn_tensors = [t for t in non_expert_tensors
                    if any(k in t for k in ["attn_", "self_attn", "attention"])]
    if attn_tensors:
        info.est_attention_gb = len(attn_tensors) * avg_tensor_gb if total_tensors > 0 else 0
    else:
        info.est_attention_gb = info.est_non_expert_gb * 0.6

    return info


# ────────────────────────────────────────────
# GPU 検出
# ────────────────────────────────────────────
@dataclass
class GPUInfo:
    name: str = "Unknown"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    backend: str = "cpu"      # cuda, rocm, metal, vulkan, cpu
    cuda_version: str = ""
    index: int = 0


def _detect_nvidia() -> list[GPUInfo]:
    gpus = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=10
        )
        for line in out.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append(GPUInfo(
                    name=parts[1],
                    vram_total_mb=int(float(parts[2])),
                    vram_free_mb=int(float(parts[3])),
                    backend="cuda",
                    index=int(parts[0]),
                ))
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        pass
    return gpus


def _detect_amd() -> list[GPUInfo]:
    gpus = []
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            text=True, stderr=subprocess.DEVNULL, timeout=10
        )
        data = json.loads(out)
        idx = 0
        for card_key, card_val in data.items():
            if not isinstance(card_val, dict):
                continue
            total = 0
            used = 0
            for k, v in card_val.items():
                kl = k.lower()
                if "total" in kl and "vram" in kl:
                    total = int(v) // (1024 * 1024)
                if "used" in kl and "vram" in kl:
                    used = int(v) // (1024 * 1024)
            if total > 0:
                gpus.append(GPUInfo(
                    name=card_key,
                    vram_total_mb=total,
                    vram_free_mb=total - used,
                    backend="rocm",
                    index=idx,
                ))
                idx += 1
    except (FileNotFoundError, subprocess.TimeoutExpired,
            subprocess.CalledProcessError, json.JSONDecodeError):
        pass

    # rocm-smi --json が使えなかった場合のフォールバック
    if not gpus:
        try:
            out = subprocess.check_output(
                ["rocm-smi"], text=True, stderr=subprocess.DEVNULL, timeout=10
            )
            # 簡易パース: "GPU[0]" 行があれば検出
            for line in out.split("\n"):
                m = re.search(r"GPU\[(\d+)\]", line)
                if m:
                    gpus.append(GPUInfo(
                        name=f"AMD GPU {m.group(1)}",
                        vram_total_mb=0,
                        vram_free_mb=0,
                        backend="rocm",
                        index=int(m.group(1)),
                    ))
        except (FileNotFoundError, subprocess.TimeoutExpired,
                subprocess.CalledProcessError):
            pass

    return gpus


def _detect_metal() -> list[GPUInfo]:
    if platform.system() != "Darwin":
        return []
    gpus = []
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            text=True, stderr=subprocess.DEVNULL, timeout=10
        )
        data = json.loads(out)
        for item in data.get("SPDisplaysDataType", []):
            name = item.get("sppci_model", "Apple GPU")
            # macOS は unified memory → システム RAM を報告
            vram_str = item.get("spdisplays_vram", "0")
            m = re.search(r"(\d+)", str(vram_str))
            vram_mb = int(m.group(1)) * 1024 if m else 0  # GB→MB
            gpus.append(GPUInfo(
                name=name,
                vram_total_mb=vram_mb,
                vram_free_mb=vram_mb,
                backend="metal",
                index=0,
            ))
    except (FileNotFoundError, subprocess.TimeoutExpired,
            subprocess.CalledProcessError, json.JSONDecodeError):
        pass
    return gpus

# ────────────────────────────────────────────
# Windows WMI フォールバック検出
# ────────────────────────────────────────────
def _detect_wmi_windows() -> list[GPUInfo]:
    """nvidia-smi / rocm-smi が無い環境で WMI から GPU を検出"""
    if platform.system() != "Windows":
        return []
    gpus = []
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | "
             "Select-Object Name, AdapterRAM, DriverVersion, "
             "VideoModeDescription, PNPDeviceID | ConvertTo-Json"],
            text=True, stderr=subprocess.DEVNULL, timeout=15
        )
        data = json.loads(out)
        if isinstance(data, dict):
            data = [data]

        idx = 0
        for item in data:
            name = item.get("Name", "")
            adapter_ram = item.get("AdapterRAM", 0) or 0
            pnp_id = item.get("PNPDeviceID", "").upper()

            # 内蔵 GPU (Microsoft Basic, Intel UHD 等) はスキップ
            if "MICROSOFT BASIC" in name.upper():
                continue

            # VRAM 推定: WMI の AdapterRAM は 4GB 以上で不正確なことが多い
            vram_mb = int(adapter_ram) // (1024 * 1024) if adapter_ram else 0

            # 既知の GPU の VRAM を補正
            vram_override = _lookup_known_vram(name)
            if vram_override > 0:
                vram_mb = vram_override

            # バックエンド判定
            name_upper = name.upper()
            if any(k in name_upper for k in ["RADEON", "AMD", "RX "]):
                backend = "rocm"
            elif any(k in name_upper for k in ["NVIDIA", "GEFORCE", "RTX", "GTX", "QUADRO"]):
                backend = "cuda"
            elif "INTEL" in name_upper:
                backend = "vulkan"
            else:
                backend = "vulkan"

            gpus.append(GPUInfo(
                name=name,
                vram_total_mb=vram_mb,
                vram_free_mb=int(vram_mb * 0.90),  # 空きは90%推定
                backend=backend,
                index=idx,
            ))
            idx += 1

    except (FileNotFoundError, subprocess.TimeoutExpired,
            subprocess.CalledProcessError, json.JSONDecodeError):
        pass
    return gpus


def _lookup_known_vram(name: str) -> int:
    """既知の GPU 名から正確な VRAM (MB) を返す"""
    table = {
        "7900 XTX": 24576,
        "7900 XT":  20480,
        "7900 GRE": 16384,
        "7800 XT":  16384,
        "7700 XT":  12288,
        "7600 XT":  16384,
        "7600":     8192,
        "9070 XT":  16384,
        "9070":     16384,
        "RTX 5090": 32768,
        "RTX 5080": 16384,
        "RTX 5070 TI": 16384,
        "RTX 5070": 12288,
        "RTX 4090": 24576,
        "RTX 4080": 16384,
        "RTX 4070 TI SUPER": 16384,
        "RTX 4070 TI": 12288,
        "RTX 4070 SUPER": 12288,
        "RTX 4070": 12288,
        "RTX 4060 TI": 16384,  # 16GB版
        "RTX 4060": 8192,
        "RTX 3090 TI": 24576,
        "RTX 3090": 24576,
        "RTX 3080 TI": 12288,
        "RTX 3080": 12288,
        "RTX 3070 TI": 8192,
        "RTX 3070": 8192,
    }
    name_upper = name.upper()
    # 長い名前から順にマッチ (TI SUPER → TI → 無印)
    for key in sorted(table.keys(), key=len, reverse=True):
        if key.upper() in name_upper:
            return table[key]
    return 0


def detect_gpus() -> list[GPUInfo]:
    """すべてのバックエンドを試行して GPU リストを返す"""
    # 1) nvidia-smi
    gpus = _detect_nvidia()
    if gpus:
        return gpus

    # 2) rocm-smi
    gpus = _detect_amd()
    if gpus:
        return gpus

    # 3) macOS Metal
    gpus = _detect_metal()
    if gpus:
        return gpus

    # 4) Windows WMI フォールバック
    gpus = _detect_wmi_windows()
    if gpus:
        return gpus

    return []

def get_system_ram_mb() -> int:
    """システム RAM (MB) を返す"""
    if platform.system() == "Windows":
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            return 0
    elif platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"],
                                          text=True, timeout=5)
            return int(out.strip()) // (1024 * 1024)
        except Exception:
            return 0
    else:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) // 1024
            return 0
        except Exception:
            return 0


# ────────────────────────────────────────────
# オフロード計画
# ────────────────────────────────────────────
@dataclass
class OffloadPlan:
    backend: str = "cpu"
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_usable_mb: int = 0
    ram_available_mb: int = 0
    ngl: int = 0                       # -ngl に渡す値
    n_gpu_expert_layers: int = 0       # GPU に載るエキスパート層数
    n_cpu_expert_layers: int = 0       # CPU に置くエキスパート層数
    use_cpu_moe: bool = False
    override_tensor_expr: str = ""
    est_vram_usage_mb: float = 0
    est_ram_usage_mb: float = 0
    warnings: list = field(default_factory=list)
    tips: list = field(default_factory=list)
    fits_entirely: bool = False


def compute_plan(model: GGUFModelInfo, gpus: list[GPUInfo],
                 context_size: int = 8192, ram_limit_mb: int = 0) -> OffloadPlan:
    plan = OffloadPlan()

    # GPU 選択 (VRAM 最大のもの)
    if gpus:
        gpu = max(gpus, key=lambda g: g.vram_free_mb)
        plan.backend = gpu.backend
        plan.gpu_name = gpu.name
        plan.vram_total_mb = gpu.vram_total_mb
        plan.vram_usable_mb = int(gpu.vram_free_mb * VRAM_SAFETY)
    else:
        plan.backend = "cpu"
        plan.warnings.append("GPU が検出されませんでした。CPU のみで実行します。")

    plan.ram_available_mb = get_system_ram_mb()
    if ram_limit_mb > 0:
        plan.ram_available_mb = min(plan.ram_available_mb, ram_limit_mb)

    # KV キャッシュ推定
    if model.n_head_kv > 0 and model.n_embd > 0 and model.n_layers > 0:
        head_dim = model.n_embd // model.n_head if model.n_head > 0 else 128
        kv_mb = (2 * model.n_layers * model.n_head_kv * head_dim * context_size * 2) / (1024 * 1024)
    else:
        kv_mb = (context_size / 1000) * KV_MB_PER_1K_TOKENS

    # モデル全体が VRAM に載る場合
    model_total_mb = model.file_size_gb * 1024
    if model_total_mb + kv_mb < plan.vram_usable_mb:
        plan.fits_entirely = True
        plan.ngl = 999
        plan.use_cpu_moe = False
        plan.est_vram_usage_mb = model_total_mb + kv_mb
        plan.tips.append("モデル全体が VRAM に収まります。MoE オフロードは不要です。")
        return plan

    if not model.is_moe:
        if model.n_layers > 0:
            per_layer_mb = model_total_mb / model.n_layers
            available_for_layers = plan.vram_usable_mb - kv_mb
            if available_for_layers > 0:
                plan.ngl = min(model.n_layers, int(available_for_layers / per_layer_mb))
            else:
                plan.ngl = 0
            plan.est_vram_usage_mb = plan.ngl * per_layer_mb + kv_mb
            plan.est_ram_usage_mb = (model.n_layers - plan.ngl) * per_layer_mb
        else:
            plan.ngl = 0
        plan.tips.append("Dense モデルです。MoE オフロードは適用されません。")
        return plan

    # ── MoE モデルの配置計算 ──
    non_expert_mb = model.est_non_expert_gb * 1024
    expert_total_mb = model.est_total_experts_gb * 1024
    expert_per_layer_mb = model.est_expert_per_layer_gb * 1024

    # まず非エキスパート部 + KV を GPU に置く
    vram_after_base = plan.vram_usable_mb - non_expert_mb - kv_mb

    if vram_after_base < 0:
        per_layer_mb = model_total_mb / model.n_layers
        available = plan.vram_usable_mb - kv_mb
        plan.ngl = max(0, int(available / per_layer_mb)) if available > 0 else 0
        plan.est_vram_usage_mb = plan.ngl * per_layer_mb + kv_mb
        plan.est_ram_usage_mb = model_total_mb - plan.ngl * per_layer_mb
        plan.warnings.append(
            f"VRAM 不足: 非エキスパート部({non_expert_mb:.0f} MB) + KV({kv_mb:.0f} MB) が"
            f" VRAM({plan.vram_usable_mb:.0f} MB) を超えています。"
            f" 層単位分割で {plan.ngl}/{model.n_layers} 層を GPU に配置します。"
        )
        return plan

    # エキスパートを層ごとに GPU に入れられるだけ入れる
    if expert_per_layer_mb > 0:
        plan.n_gpu_expert_layers = min(
            model.n_layers,
            int(vram_after_base / expert_per_layer_mb)
        )
    else:
        plan.n_gpu_expert_layers = 0

    plan.n_cpu_expert_layers = model.n_layers - plan.n_gpu_expert_layers
    plan.ngl = 999
    plan.use_cpu_moe = plan.n_cpu_expert_layers > 0

    plan.est_vram_usage_mb = (
        non_expert_mb
        + plan.n_gpu_expert_layers * expert_per_layer_mb
        + kv_mb
    )
    plan.est_ram_usage_mb = plan.n_cpu_expert_layers * expert_per_layer_mb

    # -ot 式生成
    if plan.use_cpu_moe:
        plan.override_tensor_expr = "exps=CPU"

    # Tips
    if plan.n_cpu_expert_layers > 0:
        plan.tips.append(
            f"MoE スパース率 {model.sparsity * 100:.0f}% — "
            f"各トークンで {model.n_experts_used}/{model.n_experts} エキスパートのみ使用。"
            f" CPU にあるエキスパートが呼ばれた場合のみ PCIe 転送が発生します。"
        )
    if plan.est_ram_usage_mb > plan.ram_available_mb:
        plan.warnings.append(
            f"CPU RAM 不足の可能性: 推定 {plan.est_ram_usage_mb:.0f} MB 必要 "
            f"vs 空き {plan.ram_available_mb:.0f} MB"
        )

    return plan


    # ── MoE モデルの配置計算 ──
    non_expert_mb = model.est_non_expert_gb * 1024
    expert_total_mb = model.est_total_experts_gb * 1024
    expert_per_layer_mb = model.est_expert_per_layer_gb * 1024

    # まず非エキスパート部(Attention + Dense + Shared Expert)を GPU に置く
    vram_after_base = plan.vram_usable_mb - non_expert_mb - kv_mb

    if vram_after_base < 0:
        # 非エキスパート部すら VRAM に入らない → 層単位分割
        per_layer_mb = model_total_mb / model.n_layers
        available = plan.vram_usable_mb - kv_mb
        plan.ngl = max(0, int(available / per_layer_mb)) if available > 0 else 0
        plan.est_vram_usage_mb = plan.ngl * per_layer_mb + kv_mb
        plan.est_ram_usage_mb = model_total_mb - plan.ngl * per_layer_mb
        plan.warnings.append(
            f"VRAM 不足: 非エキスパート部({non_expert_mb:.0f} MB)すら収まりません。"
            f" 層単位分割で {plan.ngl}/{model.n_layers} 層を GPU に配置します。"
        )
        return plan

    # エキスパートを層ごとに GPU に入れられるだけ入れる
    if expert_per_layer_mb > 0:
        plan.n_gpu_expert_layers = min(
            model.n_layers,
            int(vram_after_base / expert_per_layer_mb)
        )
    else:
        plan.n_gpu_expert_layers = 0

    plan.n_cpu_expert_layers = model.n_layers - plan.n_gpu_expert_layers
    plan.ngl = 999  # 全層を GPU に送るが、エキスパートだけ CPU に逃がす
    plan.use_cpu_moe = plan.n_cpu_expert_layers > 0

    plan.est_vram_usage_mb = (
        non_expert_mb
        + plan.n_gpu_expert_layers * expert_per_layer_mb
        + kv_mb
    )
    plan.est_ram_usage_mb = plan.n_cpu_expert_layers * expert_per_layer_mb

    # -ot 式生成
    if plan.use_cpu_moe:
        if plan.n_gpu_expert_layers == 0:
            # 全エキスパートを CPU へ
            plan.override_tensor_expr = "exps=CPU"
        else:
            # GPU に載せる層を列挙
            gpu_layers = list(range(plan.n_gpu_expert_layers))
            # 正規表現を生成
            if len(gpu_layers) <= 10:
                nums = "|".join(str(n) for n in gpu_layers)
                gpu_device = "CUDA0" if plan.backend == "cuda" else "Hip0" if plan.backend == "rocm" else "Metal"
                plan.override_tensor_expr = (
                    f"blk\\.({nums})\\.=={gpu_device},exps=CPU"
                )
            else:
                gpu_device = "CUDA0" if plan.backend == "cuda" else "Hip0" if plan.backend == "rocm" else "Metal"
                # 範囲が連続なので簡略化
                max_gpu = plan.n_gpu_expert_layers - 1
                if max_gpu < 10:
                    regex_part = f"[0-{max_gpu}]"
                else:
                    parts = []
                    if max_gpu >= 10:
                        parts.append("[0-9]")
                    tens = max_gpu // 10
                    ones = max_gpu % 10
                    for t in range(1, tens):
                        parts.append(f"{t}[0-9]")
                    if tens >= 1:
                        parts.append(f"{tens}[0-{ones}]")
                    regex_part = "|".join(parts)
                plan.override_tensor_expr = f"exps=CPU"

    # Tips
    if plan.n_cpu_expert_layers > 0:
        active_pct = (model.n_experts_used / model.n_experts * 100) if model.n_experts > 0 else 0
        plan.tips.append(
            f"MoE スパース率 {model.sparsity * 100:.0f}% — "
            f"各トークンで {model.n_experts_used}/{model.n_experts} エキスパートのみ使用。"
            f" CPU にあるエキスパートが呼ばれた場合のみ PCIe 転送が発生します。"
        )
    if plan.est_ram_usage_mb > plan.ram_available_mb:
        plan.warnings.append(
            f"CPU RAM 不足の可能性: 推定 {plan.est_ram_usage_mb:.0f} MB 必要 "
            f"vs 空き {plan.ram_available_mb:.0f} MB"
        )

    return plan


# ────────────────────────────────────────────
# llama.cpp 自動セットアップ
# ────────────────────────────────────────────
def _get_bin_dir() -> Path:
    """MoeQun 直下の bin/ ディレクトリ"""
    return Path(__file__).resolve().parent / BIN_DIR_NAME


def _find_llama_server() -> Optional[Path]:
    """llama-server バイナリを探す (bin/ → PATH)"""
    bin_dir = _get_bin_dir()
    if platform.system() == "Windows":
        candidates = [
            bin_dir / "llama-server.exe",
            bin_dir / "llama-cli.exe",
        ]
    else:
        candidates = [
            bin_dir / "llama-server",
            bin_dir / "llama-cli",
        ]

    for c in candidates:
        if c.exists():
            return c

    # PATH から探す
    for name in ["llama-server", "llama-cli", "llama-server.exe", "llama-cli.exe"]:
        found = shutil.which(name)
        if found:
            return Path(found)

    return None


def _find_llama_cli() -> Optional[Path]:
    """llama-cli バイナリを探す"""
    bin_dir = _get_bin_dir()
    name = "llama-cli.exe" if platform.system() == "Windows" else "llama-cli"
    p = bin_dir / name
    if p.exists():
        return p
    found = shutil.which(name)
    return Path(found) if found else None


def _pick_asset_keyword(gpus: list[GPUInfo]) -> tuple[str, str]:
    """GPU に応じたアセットキーワードと拡張子を返す"""
    system = platform.system()

    if system == "Windows":
        ext = ".zip"
        if gpus:
            backend = gpus[0].backend
            if backend == "cuda":
                return "win-cuda-12", ext
            elif backend == "rocm":
                # HIP SDK があるか確認
                hip_installed = (
                    shutil.which("hipcc") is not None
                    or os.path.isdir(r"C:\Program Files\AMD\ROCm")
                )
                if hip_installed:
                    return "win-hip-radeon", ext
                else:
                    # HIP SDK なし → Vulkan 版（AMD ドライバだけで動く）
                    return "win-vulkan-x64", ext
        return "win-cpu-x64", ext

    elif system == "Darwin":
        ext = ".tar.gz"
        machine = platform.machine().lower()
        if "arm" in machine or "aarch" in machine:
            return "macos-arm64", ext
        else:
            return "macos-x64", ext

    else:  # Linux
        ext = ".tar.gz"
        if gpus:
            backend = gpus[0].backend
            if backend == "rocm":
                return "ubuntu-rocm", ext
        return "ubuntu-x64", ext



def _download_with_progress(url: str, dest: Path):
    """プログレスバー付きダウンロード"""
    print(f"  ダウンロード中: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "MoeQun/" + __version__})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        block = 1024 * 256
        with open(dest, "wb") as out:
            while True:
                chunk = resp.read(block)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100 // total
                    bar = "#" * (pct // 2) + "-" * (50 - pct // 2)
                    print(f"\r  [{bar}] {pct}% ({downloaded // 1024 // 1024} MB)", end="", flush=True)
        print()


def cmd_setup(args, gpus: list[GPUInfo]):
    """llama.cpp バイナリを自動ダウンロード・展開"""
    print(BANNER.format(ver=__version__))
    print("=" * 60)
    print("  llama.cpp セットアップ")
    print("=" * 60)

    # 既にあるかチェック
    existing = _find_llama_server()
    if existing and not args.force:
        print(f"\n  llama-server は既に存在します: {existing}")
        print("  再ダウンロードするには --force を付けてください。")
        return

    bin_dir = _get_bin_dir()
    bin_dir.mkdir(parents=True, exist_ok=True)

    # GitHub API でリリース情報取得
    print("\n  最新リリースを確認中...")
    req = urllib.request.Request(
        LLAMA_CPP_RELEASES,
        headers={"User-Agent": "MoeQun/" + __version__}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read().decode())
    except Exception as e:
        print(f"  エラー: リリース情報の取得に失敗しました: {e}")
        sys.exit(1)

    tag = release.get("tag_name", "unknown")
    print(f"  最新バージョン: {tag}")

    # アセット選択
    keyword, ext = _pick_asset_keyword(gpus)
    print(f"  アセット検索: キーワード='{keyword}', GPU={gpus[0].name if gpus else 'なし'}")

    assets = release.get("assets", [])
    matching = [a for a in assets
                if keyword in a["name"].lower() and a["name"].endswith(ext)]

    if not matching:
        # フォールバック: もっと緩い条件
        matching = [a for a in assets
                    if keyword.split("-")[0] in a["name"].lower()
                    and ext in a["name"]]

    if not matching:
        print(f"  エラー: '{keyword}' に一致するアセットが見つかりません。")
        print(f"  利用可能なアセット:")
        for a in assets[:20]:
            print(f"    - {a['name']}")
        sys.exit(1)

    # cudart DLL も必要か
    asset = matching[0]
    cudart_asset = None
    if "cuda" in keyword:
        cudart_matches = [a for a in assets
                          if "cudart" in a["name"].lower() and ext in a["name"]]
        if cudart_matches:
            cudart_asset = cudart_matches[0]

    print(f"  選択: {asset['name']} ({asset['size'] // 1024 // 1024} MB)")

    # ダウンロード
    tmp_dir = Path(tempfile.mkdtemp(prefix="moeq_"))
    try:
        dl_path = tmp_dir / asset["name"]
        _download_with_progress(asset["browser_download_url"], dl_path)

        # 展開
        print(f"  展開中 → {bin_dir}")
        if ext == ".zip":
            with zipfile.ZipFile(dl_path, "r") as zf:
                zf.extractall(bin_dir)
        else:
            with tarfile.open(dl_path, "r:gz") as tf:
                tf.extractall(bin_dir)

        # cudart DLL
        if cudart_asset:
            cdl_path = tmp_dir / cudart_asset["name"]
            _download_with_progress(cudart_asset["browser_download_url"], cdl_path)
            if ext == ".zip":
                with zipfile.ZipFile(cdl_path, "r") as zf:
                    zf.extractall(bin_dir)
            else:
                with tarfile.open(cdl_path, "r:gz") as tf:
                    tf.extractall(bin_dir)

        # 実行権限付与 (Linux/macOS)
        if platform.system() != "Windows":
            for f in bin_dir.rglob("llama-*"):
                f.chmod(f.stat().st_mode | 0o755)

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 確認
    server = _find_llama_server()
    if server:
        print(f"\n  セットアップ完了: {server}")
        print(f"  次のコマンドでテスト:")
        print(f"    python {Path(__file__).name} plan -m <your_model.gguf>")
    else:
        print("\n  警告: llama-server が見つかりません。bin/ 内を確認してください:")
        for f in sorted(bin_dir.rglob("*")):
            if f.is_file():
                print(f"    {f.relative_to(bin_dir)}")


# ────────────────────────────────────────────
# レポート出力
# ────────────────────────────────────────────
def print_report(model: GGUFModelInfo, plan: OffloadPlan, context_size: int):
    print(BANNER.format(ver=__version__))
    print("=" * 60)

    # モデル情報
    print(f"  モデル: {Path(model.file_path).name}")
    print(f"  サイズ: {model.file_size_gb:.1f} GB")
    print(f"  アーキテクチャ: {model.arch}")
    print(f"  レイヤー数: {model.n_layers}")
    if model.is_moe:
        print(f"  MoE: {model.n_experts} エキスパート "
              f"(各トークンで {model.n_experts_used} 使用)")
        print(f"  スパース率: {model.sparsity * 100:.0f}%")
        print(f"  エキスパート層推定: {model.est_total_experts_gb:.1f} GB "
              f"({model.est_total_experts_gb / model.file_size_gb * 100:.0f}%)")
        print(f"  非エキスパート部推定: {model.est_non_expert_gb:.1f} GB")
    else:
        print(f"  MoE: いいえ (Dense モデル)")

    print()
    print("-" * 60)

    # ハードウェア
    print(f"  GPU: {plan.gpu_name} ({plan.backend.upper()})")
    print(f"  VRAM 合計: {plan.vram_total_mb:,} MB")
    print(f"  VRAM 使用可能 (×{VRAM_SAFETY}): {plan.vram_usable_mb:,} MB")
    print(f"  システム RAM 空き: {plan.ram_available_mb:,} MB")
    print(f"  コンテキスト: {context_size:,} トークン")

    print()
    print("-" * 60)

    # 配置計画
    print("  【配置計画】")
    if plan.fits_entirely:
        print("  → モデル全体が VRAM に収まります ✓")
    elif model.is_moe and plan.use_cpu_moe:
        print(f"  → 非エキスパート部 (Attention/Dense/Shared): GPU")
        print(f"  → エキスパート: GPU {plan.n_gpu_expert_layers} 層"
              f" + CPU {plan.n_cpu_expert_layers} 層")
        print(f"  → VRAM 使用推定: {plan.est_vram_usage_mb:,.0f} MB")
        print(f"  → RAM 使用推定: {plan.est_ram_usage_mb:,.0f} MB")
    else:
        print(f"  → GPU {plan.ngl}/{model.n_layers} 層")
        print(f"  → VRAM 使用推定: {plan.est_vram_usage_mb:,.0f} MB")
        print(f"  → RAM 使用推定: {plan.est_ram_usage_mb:,.0f} MB")

    # 警告
    if plan.warnings:
        print()
        for w in plan.warnings:
            print(f"  ⚠ {w}")

    # Tips
    if plan.tips:
        print()
        for t in plan.tips:
            print(f"  💡 {t}")

    print()
    print("=" * 60)


def build_llama_args(model: GGUFModelInfo, plan: OffloadPlan,
                     context_size: int, batch_size: int = 4096,
                     host: str = "127.0.0.1", port: int = 8080,
                     mode: str = "server",
                     extra_args: list = None) -> list[str]:
    """llama-server / llama-cli 用の引数リストを構築"""

    if mode == "server":
        server_path = _find_llama_server()
        if not server_path:
            print("  エラー: llama-server が見つかりません。")
            print("  先に 'python moeq.py setup' を実行してください。")
            sys.exit(1)
        args_list = [str(server_path)]
    else:
        cli_path = _find_llama_cli()
        if not cli_path:
            server_path = _find_llama_server()
            if server_path:
                args_list = [str(server_path)]
            else:
                print("  エラー: llama-cli/llama-server が見つかりません。")
                print("  先に 'python moeq.py setup' を実行してください。")
                sys.exit(1)
        else:
            args_list = [str(cli_path)]

    args_list += ["-m", model.file_path]
    args_list += ["-c", str(context_size)]
    args_list += ["-ngl", str(plan.ngl)]

    if model.is_moe and plan.use_cpu_moe:
        if plan.override_tensor_expr:
            args_list += ["-ot", plan.override_tensor_expr]
        else:
            args_list += ["--cpu-moe"]

    args_list += ["-b", str(batch_size), "-ub", str(batch_size)]
    args_list += ["-fa", "auto"]  # flash attention

    if mode == "server":
        args_list += ["--host", host, "--port", str(port)]

    if extra_args:
        args_list += extra_args

    return args_list


# ────────────────────────────────────────────
# CLI サブコマンド
# ────────────────────────────────────────────
def cmd_plan(args):
    model = parse_gguf(args.model)
    gpus = detect_gpus()
    ctx = args.context or (model.context_length if model.context_length > 0 else 8192)
    ctx = min(ctx, 131072)  # 上限
    plan = compute_plan(model, gpus, context_size=ctx,
                        ram_limit_mb=int(args.ram_limit * 1024) if args.ram_limit else 0)
    print_report(model, plan, ctx)

    # コマンド表示
    llama_args = build_llama_args(model, plan, ctx, batch_size=args.batch_size,
                                   host=args.host, port=args.port)
    cmd_str = " ".join(llama_args)
    print(f"  生成コマンド:")
    print(f"  {cmd_str}")
    print()


def cmd_serve(args):
    model = parse_gguf(args.model)
    gpus = detect_gpus()
    ctx = args.context or (model.context_length if model.context_length > 0 else 8192)
    ctx = min(ctx, 131072)
    plan = compute_plan(model, gpus, context_size=ctx,
                        ram_limit_mb=int(args.ram_limit * 1024) if args.ram_limit else 0)
    print_report(model, plan, ctx)

    llama_args = build_llama_args(model, plan, ctx, batch_size=args.batch_size,
                                   host=args.host, port=args.port, mode="server",
                                   extra_args=args.extra)
    cmd_str = " ".join(llama_args)
    print(f"  起動コマンド:")
    print(f"  {cmd_str}")
    print()
    print("  llama-server を起動します... (Ctrl+C で停止)")
    print()

    try:
        proc = subprocess.Popen(llama_args)
        proc.wait()
    except KeyboardInterrupt:
        print("\n  停止中...")
        proc.terminate()
        proc.wait(timeout=10)
        print("  停止しました。")


def cmd_cli(args):
    model = parse_gguf(args.model)
    gpus = detect_gpus()
    ctx = args.context or (model.context_length if model.context_length > 0 else 8192)
    ctx = min(ctx, 131072)
    plan = compute_plan(model, gpus, context_size=ctx,
                        ram_limit_mb=int(args.ram_limit * 1024) if args.ram_limit else 0)
    print_report(model, plan, ctx)

    llama_args = build_llama_args(model, plan, ctx, batch_size=args.batch_size,
                                   mode="cli", extra_args=args.extra)
    cmd_str = " ".join(llama_args)
    print(f"  起動コマンド:")
    print(f"  {cmd_str}")
    print()
    print("  llama-cli を起動します...")
    print()

    try:
        proc = subprocess.Popen(llama_args)
        proc.wait()
    except KeyboardInterrupt:
        print("\n  停止中...")
        proc.terminate()
        proc.wait(timeout=10)


def cmd_args_only(args):
    model = parse_gguf(args.model)
    gpus = detect_gpus()
    ctx = args.context or (model.context_length if model.context_length > 0 else 8192)
    ctx = min(ctx, 131072)
    plan = compute_plan(model, gpus, context_size=ctx,
                        ram_limit_mb=int(args.ram_limit * 1024) if args.ram_limit else 0)
    llama_args = build_llama_args(model, plan, ctx, batch_size=args.batch_size,
                                   host=args.host, port=args.port,
                                   extra_args=args.extra)
    # バイナリ部分を除く
    print(" ".join(llama_args[1:]))


def cmd_info(args):
    """GGUF ファイルの情報だけ表示 (GPU 不要)"""
    model = parse_gguf(args.model)
    print(BANNER.format(ver=__version__))
    print("=" * 60)
    print(f"  ファイル: {Path(model.file_path).name}")
    print(f"  サイズ: {model.file_size_gb:.2f} GB")
    print(f"  アーキテクチャ: {model.arch}")
    print(f"  レイヤー数: {model.n_layers}")
    print(f"  埋め込み次元: {model.n_embd}")
    print(f"  ヘッド数: {model.n_head} (KV: {model.n_head_kv})")
    print(f"  語彙数: {model.vocab_size}")
    print(f"  コンテキスト長: {model.context_length}")
    if model.is_moe:
        print(f"  MoE: はい")
        print(f"  エキスパート数: {model.n_experts}")
        print(f"  アクティブエキスパート: {model.n_experts_used}")
        print(f"  スパース率: {model.sparsity * 100:.0f}%")
        print(f"  エキスパート推定サイズ: {model.est_total_experts_gb:.1f} GB "
              f"/ {model.file_size_gb:.1f} GB "
              f"({model.est_total_experts_gb / model.file_size_gb * 100:.0f}%)")
    else:
        print(f"  MoE: いいえ")
    print(f"  テンソル数: {len(model.tensor_names)}")
    print("=" * 60)


def cmd_status(args):
    """現在の環境ステータスを表示"""
    print(BANNER.format(ver=__version__))
    print("=" * 60)
    print("  【環境チェック】")
    print()

    # Python
    print(f"  Python: {sys.version.split()[0]}")

    # GPU
    gpus = detect_gpus()
    if gpus:
        for g in gpus:
            print(f"  GPU #{g.index}: {g.name} "
                  f"({g.vram_free_mb:,}/{g.vram_total_mb:,} MB 空き) "
                  f"[{g.backend.upper()}]")
    else:
        print("  GPU: 検出されませんでした")

    # RAM
    ram = get_system_ram_mb()
    print(f"  システム RAM 空き: {ram:,} MB ({ram // 1024} GB)")

    # llama.cpp
    server = _find_llama_server()
    if server:
        print(f"  llama-server: {server} ✓")
    else:
        print(f"  llama-server: 見つかりません ✗")
        print(f"    → 'python {Path(__file__).name} setup' で自動インストール")

    print()
    print("=" * 60)


# ────────────────────────────────────────────
# メイン
# ────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        prog="moeq",
        description="MoeQun (萌えキュン) — MoE Smart Expert Placement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        使用例:
          python moeq.py status                          # 環境チェック
          python moeq.py setup                           # llama.cpp 自動取得
          python moeq.py info -m model.gguf              # GGUF 情報表示
          python moeq.py plan -m model.gguf              # 最適配置レポート
          python moeq.py serve -m model.gguf             # サーバー起動
          python moeq.py cli -m model.gguf               # 対話モード起動
          python moeq.py args -m model.gguf              # 引数のみ出力
        """)
    )
    sub = parser.add_subparsers(dest="command")

    # setup
    p_setup = sub.add_parser("setup", help="llama.cpp バイナリを自動ダウンロード")
    p_setup.add_argument("--force", action="store_true", help="既存バイナリを上書き")

    # status
    sub.add_parser("status", help="環境チェック")

    # 共通引数を持つコマンド群
    for name, hlp in [("info", "GGUF ファイル情報表示"),
                      ("plan", "最適配置レポート"),
                      ("serve", "llama-server 起動"),
                      ("cli", "llama-cli 起動"),
                      ("args", "llama.cpp 引数のみ出力")]:
        p = sub.add_parser(name, help=hlp)
        p.add_argument("-m", "--model", required=True, help="GGUF ファイルパス")
        if name != "info":
            p.add_argument("-c", "--context", type=int, default=0,
                           help="コンテキストサイズ (default: モデル既定)")
            p.add_argument("--ram-limit", type=float, default=0,
                           help="CPU RAM 上限 (GB)")
            p.add_argument("--batch-size", type=int, default=4096,
                           help="バッチサイズ (default: 4096)")
            p.add_argument("--host", default="127.0.0.1", help="サーバーホスト")
            p.add_argument("--port", type=int, default=8080, help="サーバーポート")
            p.add_argument("extra", nargs="*", help="llama.cpp に渡す追加引数")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "setup":
        gpus = detect_gpus()
        cmd_setup(args, gpus)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "info":
        cmd_info(args)
    elif args.command == "plan":
        cmd_plan(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "cli":
        cmd_cli(args)
    elif args.command == "args":
        cmd_args_only(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
