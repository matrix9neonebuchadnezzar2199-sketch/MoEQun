#!/usr/bin/env python3
"""MoeQun — オフロード計画のテスト"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moeq import GGUFModelInfo, TensorEntry, GPUInfo, compute_plan


def _make_moe_model(
    num_layers: int = 10,
    num_experts: int = 64,
    num_experts_used: int = 4,
    active_size_per_layer: int = 100_000_000,   # 100MB
    expert_size_per_layer: int = 1_000_000_000,  # 1GB
) -> GGUFModelInfo:
    """テスト用のモデル情報を直接構築"""
    tensors = []
    for i in range(num_layers):
        # Attention (常時アクティブ)
        tensors.append(TensorEntry(
            name=f"blk.{i}.attn_q.weight",
            n_dims=2, dims=[1024, 1024], dtype=1,
            offset=0, size_bytes=active_size_per_layer // 4
        ))
        tensors.append(TensorEntry(
            name=f"blk.{i}.attn_k.weight",
            n_dims=2, dims=[1024, 1024], dtype=1,
            offset=0, size_bytes=active_size_per_layer // 4
        ))
        tensors.append(TensorEntry(
            name=f"blk.{i}.attn_v.weight",
            n_dims=2, dims=[1024, 1024], dtype=1,
            offset=0, size_bytes=active_size_per_layer // 4
        ))
        tensors.append(TensorEntry(
            name=f"blk.{i}.attn_output.weight",
            n_dims=2, dims=[1024, 1024], dtype=1,
            offset=0, size_bytes=active_size_per_layer // 4
        ))
        # Routed experts
        tensors.append(TensorEntry(
            name=f"blk.{i}.ffn_up_exps.weight",
            n_dims=3, dims=[num_experts, 1024, 4096], dtype=1,
            offset=0, size_bytes=expert_size_per_layer // 3
        ))
        tensors.append(TensorEntry(
            name=f"blk.{i}.ffn_gate_exps.weight",
            n_dims=3, dims=[num_experts, 1024, 4096], dtype=1,
            offset=0, size_bytes=expert_size_per_layer // 3
        ))
        tensors.append(TensorEntry(
            name=f"blk.{i}.ffn_down_exps.weight",
            n_dims=3, dims=[num_experts, 4096, 1024], dtype=1,
            offset=0, size_bytes=expert_size_per_layer // 3
        ))

    model = GGUFModelInfo(
        path="test_model.gguf",
        architecture="deepseek2",
        num_layers=num_layers,
        num_experts=num_experts,
        num_experts_used=num_experts_used,
        num_attention_heads=16,
        num_kv_heads=4,
        embedding_length=1024,
        tensors=tensors,
        total_size_bytes=sum(t.size_bytes for t in tensors),
    )
    return model


def _make_gpu(vram_gb: float, backend: str = "cuda") -> GPUInfo:
    return GPUInfo(
        index=0,
        name=f"Test GPU ({vram_gb}GB)",
        vram_total_bytes=int(vram_gb * 1024**3),
        vram_free_bytes=int(vram_gb * 1024**3 * 0.95),  # 5% 使用中
        backend=backend,
    )


def test_all_experts_fit_in_vram():
    """VRAMが十分大きい場合、全エキスパートがGPUに配置される"""
    model = _make_moe_model(
        num_layers=4,
        expert_size_per_layer=500_000_000,   # 500MB/layer
        active_size_per_layer=100_000_000,   # 100MB/layer
    )
    gpu = _make_gpu(vram_gb=48)
    plan = compute_plan(model, [gpu], context_size=2048)

    assert len(plan.expert_layers_on_cpu) == 0, (
        f"全部VRAMに入るはず: cpu={plan.expert_layers_on_cpu}"
    )
    print("  [PASS] test_all_experts_fit_in_vram")


def test_partial_offload():
    """VRAMが部分的に足りない場合、一部のエキスパートがCPUに配置される"""
    model = _make_moe_model(
        num_layers=10,
        expert_size_per_layer=2_000_000_000,  # 2GB/layer = 20GB total expert
        active_size_per_layer=200_000_000,     # 200MB/layer = 2GB total active
    )
    gpu = _make_gpu(vram_gb=12)  # 12GB → active(2GB) + 一部expert
    plan = compute_plan(model, [gpu], context_size=2048)

    assert len(plan.expert_layers_on_gpu) > 0, "一部はGPUに入るはず"
    assert len(plan.expert_layers_on_cpu) > 0, "一部はCPUに溢れるはず"
    assert len(plan.expert_layers_on_gpu) + len(plan.expert_layers_on_cpu) == 10
    print(f"  [PASS] test_partial_offload "
          f"(GPU: {len(plan.expert_layers_on_gpu)}, "
          f"CPU: {len(plan.expert_layers_on_cpu)})")


def test_override_tensor_expr_generated():
    """-ot 式が正しく生成される"""
    model = _make_moe_model(num_layers=5, expert_size_per_layer=1_000_000_000)
    gpu = _make_gpu(vram_gb=8)
    plan = compute_plan(model, [gpu], context_size=2048)

    assert plan.override_tensor_expr != "", "ot式が空"
    assert "exps=CPU" in plan.override_tensor_expr, "exps=CPUが含まれるべき"
    if plan.expert_layers_on_gpu:
        assert "CUDA0" in plan.override_tensor_expr or "HIP0" in plan.override_tensor_expr
    print(f"  [PASS] test_override_tensor_expr: {plan.override_tensor_expr[:60]}...")


def test_amd_backend():
    """AMD GPUの場合、HIP0が使われる"""
    model = _make_moe_model(num_layers=4)
    gpu = _make_gpu(vram_gb=24, backend="rocm")
    plan = compute_plan(model, [gpu], context_size=2048)

    assert plan.backend == "rocm"
    assert plan.device_tag == "HIP0"
    if plan.expert_layers_on_gpu:
        assert "HIP0" in plan.override_tensor_expr
    print("  [PASS] test_amd_backend")


def test_no_gpu():
    """GPU無しの場合、CPU専用モード"""
    model = _make_moe_model(num_layers=4)
    plan = compute_plan(model, [], context_size=2048)

    assert plan.gpu_layers == 0
    assert plan.ram_usage_bytes == model.total_size_bytes
    print("  [PASS] test_no_gpu")


def test_llama_args_format():
    """生成される引数が正しい形式"""
    model = _make_moe_model(num_layers=4)
    gpu = _make_gpu(vram_gb=24)
    plan = compute_plan(model, [gpu], context_size=4096)

    args = plan.to_llama_args()
    assert "-ngl" in args
    assert "-c" in args
    assert "4096" in args
    assert "-fa" in args
    assert "--no-mmap" in args
    print(f"  [PASS] test_llama_args_format: {' '.join(args[:8])}...")


if __name__ == "__main__":
    print("\nMoeQun オフロード計画テスト実行中...\n")
    test_all_experts_fit_in_vram()
    test_partial_offload()
    test_override_tensor_expr_generated()
    test_amd_backend()
    test_no_gpu()
    test_llama_args_format()
    print("\n全テスト通過!\n")
