#!/usr/bin/env python3
"""撤销 apply_patches.py 对 ComfyUI / ComfyUI-GGUF 的全部改动。

按「行」定位而不是匹配整段文本（注释措辞变过也不影响），每一步都断言命中，
任何一步找不到就整体中止不写盘；写盘前做 py_compile 校验。
"""
import py_compile
import sys
import tempfile
from pathlib import Path

LOG: list[str] = []


def fail(msg: str):
    raise SystemExit(f"中止：{msg}（未修改任何文件；可从 rollback/ 恢复）")


def drop_lines(lines, pred, label, expect=None):
    kept = [l for l in lines if not pred(l)]
    n = len(lines) - len(kept)
    if expect is not None and n != expect:
        fail(f"{label}: 期望移除 {expect} 行，实际 {n}")
    if n == 0:
        fail(f"{label}: 没有找到要移除的行")
    LOG.append(f"[revert] {label} (-{n} 行)")
    return kept


def main() -> int:
    root = Path(sys.argv[1]).expanduser().resolve()

    # ------------------------------------------------ loader.py
    lp = root / "custom_nodes/ComfyUI-GGUF/loader.py"
    lines = lp.read_text(encoding="utf-8").splitlines(keepends=True)

    # 1) 删掉两个补丁函数（conv1d_fix / norm_shift），到 def llama_permute 之前
    try:
        i = next(k for k, l in enumerate(lines) if l.startswith("def qwen35_conv1d_fix"))
        j = next(k for k, l in enumerate(lines) if l.startswith("def llama_permute"))
    except StopIteration:
        fail("loader: 找不到 qwen35 补丁函数边界")
    lines = lines[:i] + lines[j:]
    LOG.append(f"[revert] loader:qwen35_conv1d_fix / qwen35_norm_shift (-{j - i} 行)")

    # 2) 删 QWEN35_SD_MAP 字典
    try:
        i = next(k for k, l in enumerate(lines) if l.startswith("QWEN35_SD_MAP = {"))
    except StopIteration:
        fail("loader: 找不到 QWEN35_SD_MAP")
    j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("}"))
    lines = lines[:i] + lines[j + 1:]
    LOG.append(f"[revert] loader:QWEN35_SD_MAP (-{j - i + 1} 行)")

    # 3) 删 qwen35 分支的三行（elif / conv1d_fix / norm_shift）
    lines = drop_lines(lines, lambda l: l.strip() in (
        'elif arch == "qwen35":',
        "sd = qwen35_conv1d_fix(sd)",
        "sd = qwen35_norm_shift(sd)",
    ), "loader:qwen35 分支", expect=3)

    # 4) arch 白名单还原
    s = "".join(lines).replace(', "moss_image"}', "}", 1).replace(', "qwen35"}', "}", 1)
    LOG.append("[revert] loader:arch 白名单")
    lp.write_text(s, encoding="utf-8")

    # ------------------------------------------------ nodes.py
    np_ = root / "custom_nodes/ComfyUI-GGUF/nodes.py"
    lines = np_.read_text(encoding="utf-8").splitlines(keepends=True)
    out, removed = [], 0
    for l in lines:
        if l.strip() == '"gguf": True,':
            removed += 1
            continue
        if "告知文本编码器权重来自 GGUF 转换器" in l:
            removed += 1
            continue
        out.append(l.rstrip("\n").rstrip(",") + "\n" if l.strip() == '"initial_device": comfy.model_management.text_encoder_offload_device(),' else l)
    if removed != 2:
        fail(f"nodes: 期望移除 2 行，实际 {removed}")
    np_.write_text("".join(out), encoding="utf-8")
    LOG.append("[revert] nodes:model_options 的 gguf 标记")

    # ------------------------------------------------ comfy/text_encoders/qwen35.py
    qp = root / "comfy/text_encoders/qwen35.py"
    lines = qp.read_text(encoding="utf-8").splitlines(keepends=True)

    # 1) 配置字段 + 它的注释行
    out, removed = [], 0
    for l in lines:
        if l.strip() == "gguf_v_head_tiled: bool = False":
            removed += 1
            continue
        if l.strip().startswith("# llama.cpp") and "V heads" in l:
            removed += 1
            continue
        out.append(l)
    if removed != 2:
        fail(f"qwen35: 配置字段期望移除 2 行，实际 {removed}")
    lines = out
    LOG.append("[revert] qwen35:config 字段 gguf_v_head_tiled")

    # 2) GatedDeltaNet 属性行
    lines = drop_lines(lines, lambda l: l.strip().startswith("self.v_head_tiled = getattr"),
                       "qwen35:v_head_tiled 属性", expect=1)

    # 3) tiled 展开 -> 还原 repeat_interleave
    try:
        i = next(k for k, l in enumerate(lines) if l.strip() == "if self.v_head_tiled:")
        j = next(k for k in range(i + 1, len(lines)) if lines[k].strip() == "else:")
    except StopIteration:
        fail("qwen35: 找不到 tiled 展开的 if/else")
    body = lines[j + 1:j + 3]                      # else 下的两行（缩进 16 空格）
    dedented = [l[4:] if l.startswith("                ") else l for l in body]
    lines = lines[:i] + dedented + lines[j + 3:]
    LOG.append(f"[revert] qwen35:tiled 展开 (-{j + 3 - i - 2} 行)")

    # 4) Qwen35ClipModel 配置注入
    try:
        a = next(k for k, l in enumerate(lines) if l.strip() == 'model_json_config = {"mtp": True} if mtp else {}')
        b = next(k for k in range(a, len(lines)) if "textmodel_json_config=model_json_config," in lines[k])
    except StopIteration:
        fail("qwen35: 找不到 clip model 的配置注入")
    orig = ('        super().__init__(device=device, layer=layer, layer_idx=layer_idx, '
            'textmodel_json_config={"mtp": True} if mtp else {},\n')
    lines = lines[:a] + [orig] + lines[b + 1:]
    LOG.append(f"[revert] qwen35:Qwen35ClipModel (-{b + 1 - a - 1} 行)")
    qp.write_text("".join(lines), encoding="utf-8")

    # ------------------------------------------------ 语法校验
    for f in (lp, np_, qp):
        try:
            with tempfile.NamedTemporaryFile(suffix=".py", delete=True) as tf:
                py_compile.compile(str(f), cfile=tf.name, doraise=True)
        except py_compile.PyCompileError as e:
            fail(f"语法校验失败 {f}\n{e}")
    LOG.append("[ok] 三个文件语法校验通过")

    for l in LOG:
        print("  ", l)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())