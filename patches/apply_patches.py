#!/usr/bin/env python3
"""为 ComfyUI + ComfyUI-GGUF 打上 MOSS-Image / Qwen3.5-9B GGUF 文本编码器补丁。

修的是两处 llama.cpp 转换器与 ComfyUI 加载器之间的约定不一致：

1) 线性注意力 V heads 重排
   llama.cpp 的 Qwen3.5 转换器（conversion/qwen.py，_LinearAttentionVReorderBase）
   把线性注意力的 V heads 从「按 K head 分组」重排成了「平铺(interleaved)」序，
   并把 in_proj_qkv(V段)/in_proj_z/in_proj_a/in_proj_b/A_log/dt_bias/conv1d(V段)/out_proj(列)
   一并重排。ComfyUI 的 GatedDeltaNet 却用 repeat_interleave（分组语义）展开 q/k，
   导致 32 个 value head 里只有 2 个配对正确 —— 24 个线性注意力层全部错配，
   表现是出图「局部有物体、全局无结构」的拼贴废图。

2) norm 权重被双重加一
   转换器里有 name.endswith("norm.weight") and not linear_attn.norm -> data + 1，
   已经把 (1+w) 的 +1 写进 GGUF；ComfyUI 的 RMSNorm(add=True) 会再加一次，
   归一化尺度翻倍、逐层放大，出图同样崩坏。

用法:
    python3 apply_patches.py --comfyui /path/to/ComfyUI [--check|--apply] [--revert]

--check  只报告状态，不改文件
--apply  应用（幂等，已应用则跳过）
--revert 撤销本脚本的修改
"""
import argparse
import re
import sys
from pathlib import Path

MARK = "moss-image-patch"

# ---------------------------------------------------------------- GGUF loader

NORM_SHIFT_FUNC = '''
def qwen35_norm_shift(sd):
    """llama.cpp 的 Qwen3.5 转换在写 GGUF 时已给 norm 权重加了 1
    (convert_hf_to_gguf: name.endswith("norm.weight") and not linear_attn.norm -> data + 1)，
    因为 HF 权重是 (1 + w) 约定；ComfyUI 的 RMSNorm(add=True) 会再加一次，所以这里减回 1。
    linear_attn.norm（RMSNormGated）本来就不加 1，跳过。"""
    shifted = 0
    for key in list(sd.keys()):
        if key.endswith("norm.weight") and not key.endswith("linear_attn.norm.weight"):
            v = sd[key]
            if is_quantized(v):
                sd[key] = dequantize_tensor(v, dtype=torch.float32) - 1.0
            else:
                sd[key] = v.float() - 1.0
            shifted += 1
    logging.info(f"Qwen3.5: applied -1 norm shift to {shifted} tensors")
    return sd

'''

QWEN35_SD_MAP = '''QWEN35_SD_MAP = {
    # ---- 通用 ----
    "blk.": "model.language_model.layers.",
    # ---- 线性注意力 (GatedDeltaNet / SSM) ----
    # 注意顺序：attn_qkv 必须在 attn_q 之前；ssm_alpha 必须在 ssm_a 之前
    "attn_qkv": "linear_attn.in_proj_qkv",
    "attn_gate": "linear_attn.in_proj_z",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_norm": "linear_attn.norm",
    "ssm_out": "linear_attn.out_proj",
    "ssm_a": "linear_attn.A_log",
    # ---- 普通注意力 ----
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    # ---- 归一化 / FFN / 词表 ----
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "token_embd": "model.language_model.embed_tokens",
    "output_norm": "model.language_model.norm",
    "output.weight": "lm_head.weight",
}

'''

CONV1D_FUNC = '''
def qwen35_conv1d_fix(sd):
    """GGUF 的 conv1d 权重是 [C, K]，ComfyUI 的 Conv1d 需要 [C, 1, K]（depthwise）。"""
    out = {}
    for k, v in sd.items():
        if k.endswith("linear_attn.conv1d.weight") and getattr(v, "ndim", 0) == 2:
            v = dequantize_tensor(v) if is_quantized(v) else v
            v = v.unsqueeze(1)
        out[k] = v
    return out

'''


def patch_loader(root: Path, mode: str) -> list[str]:
    p = root / "custom_nodes/ComfyUI-GGUF/loader.py"
    if not p.exists():
        return [f"[skip] 找不到 {p}"]
    src = p.read_text(encoding="utf-8")
    log = []
    orig = src

    if mode == "check":
        log.append(f"[{'ok' if 'qwen35_norm_shift' in src else 'missing'}] loader: qwen35_norm_shift")
        log.append(f"[{'ok' if 'QWEN35_SD_MAP' in src else 'missing'}] loader: QWEN35_SD_MAP")
        log.append(f"[{'ok' if 'qwen35_conv1d_fix' in src else 'missing'}] loader: qwen35_conv1d_fix")
        log.append(f"[{'ok' if '\"qwen35\"' in src else 'missing'}] loader: TXT_ARCH_LIST 含 qwen35")
        log.append(f"[{'ok' if '\"moss_image\"' in src else 'missing'}] loader: IMG_ARCH_LIST 含 moss_image")
        return log

    if mode == "apply":
        if '"qwen35"' not in src.split("TXT_ARCH_LIST")[1].split("\n")[0]:
            src = re.sub(r'(TXT_ARCH_LIST = \{[^}]*)\}', r'\1, "qwen35"}', src, count=1)
            log.append("[add] TXT_ARCH_LIST += qwen35")
        if '"moss_image"' not in src.split("IMG_ARCH_LIST")[1].split("\n")[0]:
            src = re.sub(r'(IMG_ARCH_LIST = \{[^}]*)\}', r'\1, "moss_image"}', src, count=1)
            log.append("[add] IMG_ARCH_LIST += moss_image")
        if "QWEN35_SD_MAP" not in src:
            src = src.replace("def llama_permute(", QWEN35_SD_MAP + "def llama_permute(", 1)
            log.append("[add] QWEN35_SD_MAP")
        if "qwen35_conv1d_fix" not in src:
            src = src.replace("def llama_permute(", CONV1D_FUNC + "def llama_permute(", 1)
            log.append("[add] qwen35_conv1d_fix")
        if "qwen35_norm_shift" not in src:
            src = src.replace("def llama_permute(", NORM_SHIFT_FUNC + "def llama_permute(", 1)
            log.append("[add] qwen35_norm_shift")
        # 接进 qwen35 分支
        want = ('elif arch == "qwen35":\n'
                '            sd = sd_map_replace(sd, QWEN35_SD_MAP)\n'
                '            sd = qwen35_conv1d_fix(sd)\n'
                '            sd = qwen35_norm_shift(sd)')
        if "sd = qwen35_norm_shift(sd)" not in src:
            src = re.sub(
                r'elif arch == "qwen35":\n\s*sd = sd_map_replace\(sd, QWEN35_SD_MAP\)(?:\n\s*sd = qwen35_conv1d_fix\(sd\))?',
                want, src, count=1)
            log.append("[wire] qwen35 分支调用 conv1d_fix + norm_shift")
    elif mode == "revert":
        src = src.replace(NORM_SHIFT_FUNC, "").replace(CONV1D_FUNC, "").replace(QWEN35_SD_MAP, "")
        src = src.replace("            sd = qwen35_norm_shift(sd)\n", "")
        log.append("[revert] loader")

    if src != orig:
        p.write_text(src, encoding="utf-8")
    return log


def patch_gguf_nodes(root: Path, mode: str) -> list[str]:
    p = root / "custom_nodes/ComfyUI-GGUF/nodes.py"
    if not p.exists():
        return [f"[skip] 找不到 {p}"]
    src = p.read_text(encoding="utf-8")
    log = []
    if mode == "check":
        log.append(f"[{'ok' if chr(34)+'gguf'+chr(34)+': True' in src else 'missing'}] nodes: model_options['gguf']")
        return log
    old = ('model_options = {\n'
           '                "custom_operations": GGMLOps,\n'
           '                "initial_device": comfy.model_management.text_encoder_offload_device()\n'
           '            },')
    new = ('model_options = {\n'
           '                "custom_operations": GGMLOps,\n'
           '                "initial_device": comfy.model_management.text_encoder_offload_device(),\n'
           '                # 告知文本编码器权重来自 GGUF 转换器（llama.cpp 会重排线性注意力 V heads）\n'
           '                "gguf": True,\n'
           '            },')
    if mode == "apply" and '"gguf": True' not in src and old in src:
        src = src.replace(old, new, 1)
        log.append("[patch] nodes: model_options 加 gguf 标记")
    elif mode == "apply":
        log.append("[skip] nodes: 已应用或模式不匹配")
    elif mode == "revert":
        src = src.replace(new, old, 1)
        log.append("[revert] nodes")
    if mode in ("apply", "revert"):
        p.write_text(src, encoding="utf-8")
    return log


def patch_qwen35(root: Path, mode: str) -> list[str]:
    p = root / "comfy/text_encoders/qwen35.py"
    if not p.exists():
        return [f"[skip] 找不到 {p}"]
    src = p.read_text(encoding="utf-8")
    log = []
    if mode == "check":
        log.append(f"[{'ok' if 'gguf_v_head_tiled' in src else 'missing'}] qwen35: config 字段 gguf_v_head_tiled")
        log.append(f"[{'ok' if 'self.v_head_tiled' in src else 'missing'}] qwen35: GatedDeltaNet.v_head_tiled")
        return log

    if mode == "apply":
        if "gguf_v_head_tiled: bool = False" not in src:
            src = src.replace(
                "    mtp: bool = False\n",
                "    mtp: bool = False\n"
                "    # llama.cpp 的 GGUF 转换把线性注意力的 V heads 从分组序重排成了 tiled 序\n"
                "    gguf_v_head_tiled: bool = False\n", 1)
            log.append("[add] Qwen35Config.gguf_v_head_tiled")
        if "self.v_head_tiled" not in src:
            src = src.replace(
                "        self.conv_kernel_size = config.conv_kernel_size\n",
                "        self.conv_kernel_size = config.conv_kernel_size\n"
                "        self.v_head_tiled = getattr(config, \"gguf_v_head_tiled\", False)\n", 1)
            log.append("[add] GatedDeltaNet.v_head_tiled")
        old_expand = ("            rep = self.num_value_heads // self.num_key_heads\n"
                      "            query = query.repeat_interleave(rep, dim=2)\n"
                      "            key = key.repeat_interleave(rep, dim=2)")
        new_expand = ("            rep = self.num_value_heads // self.num_key_heads\n"
                      "            if self.v_head_tiled:\n"
                      "                # GGUF 的 V heads 是 tiled 序 [k0v0, k1v0, ..., k0v1, k1v1]，\n"
                      "                # 所以 q/k 也要平铺复制：第 t 个 v head 对应第 t % num_k_heads 个 q/k head\n"
                      "                query = query.repeat(1, 1, rep, 1)\n"
                      "                key = key.repeat(1, 1, rep, 1)\n"
                      "            else:\n"
                      "                query = query.repeat_interleave(rep, dim=2)\n"
                      "                key = key.repeat_interleave(rep, dim=2)")
        if old_expand in src:
            src = src.replace(old_expand, new_expand, 1)
            log.append("[patch] GatedDeltaNet: tiled q/k 展开")
        old_cfg = ('super().__init__(device=device, layer=layer, layer_idx=layer_idx, textmodel_json_config={"mtp": True} if mtp else {},')
        new_cfg = ('model_json_config = {"mtp": True} if mtp else {}\n'
                   '        if model_options.get("gguf"):\n'
                   '            # GGUF（llama.cpp）转换的权重，线性注意力 V heads 是 tiled 序\n'
                   '            model_json_config = {**model_json_config, "gguf_v_head_tiled": True}\n\n'
                   '        super().__init__(device=device, layer=layer, layer_idx=layer_idx, textmodel_json_config=model_json_config,')
        if old_cfg in src:
            src = src.replace(old_cfg, new_cfg, 1)
            log.append("[patch] Qwen35ClipModel: 从 model_options 读取 gguf 标记")
    elif mode == "revert":
        src = src.replace(new_expand, old_expand, 1) if 'new_expand' in dir() else src
        log.append("[revert] qwen35（请用 git checkout 恢复更稳妥）")

    if mode == "apply":
        p.write_text(src, encoding="utf-8")
    return log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui", required=True, help="ComfyUI 根目录")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="只检查")
    g.add_argument("--apply", action="store_true", help="应用补丁")
    g.add_argument("--revert", action="store_true", help="撤销")
    a = ap.parse_args()
    mode = "check" if a.check else "revert" if a.revert else "apply"
    root = Path(a.comfyui).expanduser().resolve()
    if not (root / "comfy").is_dir():
        print(f"不是 ComfyUI 目录: {root}", file=sys.stderr)
        return 2
    print(f"== {mode} @ {root}")
    for fn in (patch_loader, patch_gguf_nodes, patch_qwen35):
        for line in fn(root, mode):
            print("  ", line)
    if mode == "apply":
        print("\n完成。请重启 ComfyUI 使 comfy/text_encoders/qwen35.py 生效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())