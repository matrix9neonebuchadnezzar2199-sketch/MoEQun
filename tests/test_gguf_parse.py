#!/usr/bin/env python3
"""MoeQun — GGUFパーサーの基本テスト"""

import struct
import tempfile
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moeq import parse_gguf, GGUF_MAGIC


def _write_string(f, s: str):
    data = s.encode("utf-8")
    f.write(struct.pack("<Q", len(data)))
    f.write(data)


def _write_metadata_entry(f, key: str, vtype: int, value):
    _write_string(f, key)
    f.write(struct.pack("<I", vtype))
    if vtype == 4:  # uint32
        f.write(struct.pack("<I", value))
    elif vtype == 8:  # string
        _write_string(f, value)
    elif vtype == 10:  # uint64
        f.write(struct.pack("<Q", value))


def create_test_gguf(
    path: str,
    architecture: str = "deepseek2",
    num_layers: int = 4,
    num_experts: int = 8,
    num_experts_used: int = 2,
    embedding_length: int = 512,
    head_count: int = 8,
):
    """テスト用の最小限GGUFファイルを生成"""
    with open(path, "wb") as f:
        # Header
        f.write(struct.pack("<I", GGUF_MAGIC))
        f.write(struct.pack("<I", 3))  # version

        # テンソル数を計算
        # 各レイヤー: attn_q, attn_k, attn_v, attn_output, ffn_up_exps, ffn_gate_exps, ffn_down_exps
        n_tensors = num_layers * 7
        n_metadata = 6

        f.write(struct.pack("<Q", n_tensors))
        f.write(struct.pack("<Q", n_metadata))

        # Metadata
        _write_metadata_entry(f, "general.architecture", 8, architecture)
        _write_metadata_entry(f, f"{architecture}.block_count", 4, num_layers)
        _write_metadata_entry(f, f"{architecture}.expert_count", 4, num_experts)
        _write_metadata_entry(f, f"{architecture}.expert_used_count", 4, num_experts_used)
        _write_metadata_entry(f, f"{architecture}.embedding_length", 4, embedding_length)
        _write_metadata_entry(f, f"{architecture}.attention.head_count", 4, head_count)

        # Tensors
        offset = 0
        for layer in range(num_layers):
            # Attention tensors (常時アクティブ)
            for suffix in ["attn_q", "attn_k", "attn_v", "attn_output"]:
                name = f"blk.{layer}.{suffix}.weight"
                _write_string(f, name)
                f.write(struct.pack("<I", 2))  # n_dims
                f.write(struct.pack("<Q", embedding_length))
                f.write(struct.pack("<Q", embedding_length))
                f.write(struct.pack("<I", 1))  # F16
                f.write(struct.pack("<Q", offset))
                offset += embedding_length * embedding_length * 2

            # Expert tensors (ルーティングエキスパート)
            for suffix in ["ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"]:
                name = f"blk.{layer}.{suffix}.weight"
                _write_string(f, name)
                f.write(struct.pack("<I", 3))  # n_dims
                f.write(struct.pack("<Q", num_experts))
                f.write(struct.pack("<Q", embedding_length))
                f.write(struct.pack("<Q", embedding_length * 4))
                f.write(struct.pack("<I", 1))  # F16
                f.write(struct.pack("<Q", offset))
                offset += num_experts * embedding_length * embedding_length * 4 * 2


def test_parse_basic():
    """基本的なGGUF解析テスト"""
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
        path = tmp.name

    try:
        create_test_gguf(path, num_layers=4, num_experts=8, num_experts_used=2)
        model = parse_gguf(path)

        assert model.architecture == "deepseek2", f"arch: {model.architecture}"
        assert model.num_layers == 4, f"layers: {model.num_layers}"
        assert model.num_experts == 8, f"experts: {model.num_experts}"
        assert model.num_experts_used == 2, f"experts_used: {model.num_experts_used}"
        assert model.is_moe is True
        assert model.expert_sparsity == 0.75  # 1 - 2/8

        # テンソル分類
        assert model.always_active_size() > 0
        assert model.routed_expert_size() > 0
        assert model.routed_expert_size() > model.always_active_size()

        # レイヤーごとのエキスパートサイズ
        per_layer = model.expert_size_per_layer()
        assert len(per_layer) == 4  # 全4レイヤーにエキスパート
        assert all(v > 0 for v in per_layer.values())

        print("  [PASS] test_parse_basic")
    finally:
        os.unlink(path)


def test_parse_dense_model():
    """Dense (非MoE) モデルの解析テスト"""
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
        path = tmp.name

    try:
        create_test_gguf(path, num_layers=4, num_experts=0, num_experts_used=0)
        model = parse_gguf(path)

        assert model.is_moe is False
        assert model.expert_sparsity == 0.0
        print("  [PASS] test_parse_dense_model")
    finally:
        os.unlink(path)


def test_expert_ratio():
    """エキスパート比率の計算テスト"""
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
        path = tmp.name

    try:
        create_test_gguf(path, num_layers=4, num_experts=16, num_experts_used=2)
        model = parse_gguf(path)

        # エキスパートは全テンソルの大部分を占めるはず
        total = model.total_size_bytes
        expert = model.routed_expert_size()
        active = model.always_active_size()

        assert expert + active == total, f"{expert} + {active} != {total}"
        assert expert > active  # エキスパートの方が大きい

        print("  [PASS] test_expert_ratio")
    finally:
        os.unlink(path)


if __name__ == "__main__":
    print("\nMoeQun テスト実行中...\n")
    test_parse_basic()
    test_parse_dense_model()
    test_expert_ratio()
    print("\n全テスト通過!\n")
