# MOSS-Image on ComfyUI (8GB VRAM) — 工作流 / 补丁 / 参数手册

在 **RTX 5060 Laptop 8GB + 14GB RAM** 上跑通 **MOSS-Image**（Apache-2.0，可商用）的完整方案：
GGUF 量化 DiT + Qwen3.5-9B 文本编码器，含文生图、参考图生图、编辑、局部重绘。

附带修复了 **llama.cpp GGUF → ComfyUI 的两处致命不兼容**（否则出图是拼贴废图）。

---

## 1. 为什么需要补丁

直接拿 unsloth 的 `Qwen3.5-9B-Q4_K_M.gguf` 喂给 ComfyUI 的 `moss_image` 类型，
**不报错、能出图、但结果是废图**（局部有物体、全局无结构）。根因两个，都在源码层面对得上：

### 1.1 线性注意力 V heads 顺序错位（主因）

`llama.cpp/conversion/qwen.py` 的 `_LinearAttentionVReorderBase` 文档写得很清楚：
HF 原始权重的 V heads 按 K head **分组** `[G0_v0..v{r-1}, G1_v0..v{r-1}, ...]`，
llama.cpp 为了用 ggml 的 tiled 广播，重排成**平铺** `[G0_v0, G1_v0, ..., G0_v1, G1_v1, ...]`，
并连带重排 `in_proj_qkv`(V段)、`in_proj_z`、`in_proj_a/b`、`A_log`、`dt_bias`、`conv1d`(V段)、`out_proj`(列)。

而 ComfyUI 的 `GatedDeltaNet` 用 `repeat_interleave` 按**分组**语义展开 q/k：

```python
query = query.repeat_interleave(rep, dim=2)   # [K0,K0,K1,K1,...]  分组
```

配对检查（16 K heads / 32 V heads）：

| q/k 展开方式 | 与 GGUF tiled V 的配对 |
|---|---|
| `repeat_interleave`（原始） | **2 / 32 正确** |
| `repeat`（平铺） | **32 / 32 正确** |

即 24 个线性注意力层**全部错配**。

### 1.2 norm 权重双重加一

转换器里有：

```python
elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
    data_torch = data_torch + 1
```

GGUF 里的 norm 已经是 `(1+w)` 生效尺度（实测 `input_layernorm` 均值 1.033），
而 ComfyUI 的 `RMSNorm(add=True)` 会**再加一次 1**。A/B 实测：

| | 平均激活 | 末层 L2 | 两段无关文本 cos |
|---|---|---|---|
| 修复前 | 2.326 | 200.1 | 0.723 |
| 修复后 | 1.345 | 136.4 | 0.879 |

---

## 2. 安装

```bash
# 依赖：ComfyUI + ComfyUI-GGUF（City96）
python3 patches/apply_patches.py --comfyui /path/to/ComfyUI --check   # 看缺什么
python3 patches/apply_patches.py --comfyui /path/to/ComfyUI --apply   # 打补丁
# 重启 ComfyUI（comfy/text_encoders/qwen35.py 是核心模块，必须重启）
```

补丁是**幂等**的，且对官方 safetensors 权重路径**零影响**：
`v_head_tiled` 只在 `model_options["gguf"]` 为真时启用，官方 w4a8 仍走原始分组逻辑。

## 3. 模型文件

放到 `models/` 对应子目录（或用 `extra_model_paths.yaml`）：

| 文件 | 目录 | 大小 | 说明 |
|---|---|---|---|
| `MOSS-Image-SFT-Q4_K_M.gguf` | `diffusion_models/` | 3.20 GB | **原版**，质量最好 |
| `moss_image_sft_turbo-Q4_K_M.gguf` | `diffusion_models/` | 3.60 GB | **turbo**，8 步（[molbal/MOSS-Image-GGUF](https://huggingface.co/molbal/MOSS-Image-GGUF)） |
| `Qwen3.5-9B-Q4_K_M.gguf` | `text_encoders/` | 5.68 GB | GGUF 编码器，**无视觉塔**（不能看图） |
| `qwen3.5_9b_w4a8_gptq.safetensors` | `text_encoders/` | 7.34 GB | **官方**编码器，含视觉塔（[Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image)） |
| `flux2-vae.safetensors` | `vae/` | 0.34 GB | FLUX.2 VAE |
| `moss_image_edit_lora_rank_64_bf16.safetensors` | `loras/` | 297 MB | 编辑 LoRA（rank 64） |

> ⚠️ 下载务必核对**精确字节数**。LoRA 若被截断会报
> `Tensor 'layers.9.proj.v.lora_B' extends past the end of the file`，
> 且 297,000,000 这种整数长度基本就是被截断了（官方的值是 297,382,216）。

## 4. 工作流

| 文件 | 模型组合 | 步数 / CFG | 耗时 (1024²) | 用途 |
|---|---|---|---|---|
| `MOSS-Image 原版 w4a8 文生图 (8GB)` | 原版 + w4a8 | 25 / 2.5 | ~115 s | **布局控制最准**，额外细节最少 |
| `MOSS-Image Turbo 文生图 (8GB)` | turbo + GGUF TE | 8 / 1.0 | ~49 s | 快速出图 |
| `MOSS-Image Turbo 参考图生图 (8GB)` | turbo + w4a8 | 8 / 1.0 | ~60 s | 参考图走**视觉塔**提供人物/风格 |
| `MOSS-Image Turbo 编辑 (8GB)` | turbo + LoRA + w4a8 | 8 / 1.0 | ~110 s | 指令编辑，保持原比例 |
| `MOSS-Image Turbo 局部重绘 (8GB)` | turbo + 遮罩 | 8 / 1.0，denoise 0.65 | ~90 s | 局部修改 |
| `MOSS-Image Turbo 编辑 旧版对比 (8GB)` | turbo + LoRA + GGUF TE | 8 / 1.0 | ~96 s | 对照组 |

所有工作流都用 `er_sde`/`euler` + `simple`，**不要**改成 `euler`+`normal` 之类的默认组合。

## 5. 关键参数结论（实测）

### 5.1 CFG 决定布局遵循度

这是「生成了额外细节」的真正原因：

| 配置 | 布局遵循 | 原因 |
|---|---|---|
| turbo 8 步 / **CFG 1** | 差，到处加装饰 | CFG=1 等价于无负向引导，约束最弱 |
| 原版 25 步 / **CFG 2.5** | 好，严格按 bbox | 有真实 CFG 分支 |
| 原版 50 步 / CFG 3.0 | 最好（官方 SFT 参考值） | 代价 ~4 min/张 |

### 5.2 编辑的显存瓶颈不是 LoRA，是参考图 KV

`MOSSImage.preprocess_refs` 一次性预计算参考图在 42 层的 K/V：

```
kv = x.new_empty((B, 42, 2, N, 3072))     # N = 参考图 token 数
```

1024² 参考 → N=4096 → **1.97 GiB**，8GB 卡直接 OOM。实测三档：

| 参考图 | 输出 | 结果 |
|---|---|---|
| 1024 | 1024 | ❌ OOM |
| 512 | 1024 | ⚠️ 能跑但场景跑偏（丢失布局信息） |
| **768** | **1024** | ✅ 保真 |

**结论：参考图 768 / 输出 1024**，或两者都 768。给 LoRA 做量化并不能解决这个 OOM。

### 5.3 保持原图比例

不要用固定 `EmptyFlux2LatentImage`（会强制 1:1 再裁切/扩边）。正确做法：

```
LoadImage → ImageScaleToTotalPixels(megapixels=0.6, resolution_steps=16) → VAEEncode → KSampler
```

`denoise=1` 时初始 latent 内容会被完全噪声化，只继承**尺寸与比例**，不会把原图贴进去。
实测 1256×1324 输入 → 768×816 输出（比例误差来自 16 像素对齐）。

### 5.4 结构化布局 JSON

官方规范见 [USERGUIDE](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#layout-prompts-experimental)：

- `label` 只能是 `text` / `object` / `character`（写 `background`、`math` 之类会被当未知类别，位置控制失效）
- `bbox` 顺序是 `[y_min, x_min, y_max, x_max]`
- `bbox_coord_space: "abs_centralized"`：原点在画布中心，1024² 是 −512…+512
- `bbox_format: "yxyx"` 必须写
- `summary.caption` 是整图描述，**最强的单条指令**，不要留空
- 渲染文字用 `text` 字段

## 6. 已知限制

- **手写文字/数学公式不可靠**：MOSS 会写字，但精确字形（尤其中文、公式符号）经常错。高精度内容建议留白后期叠加。
- **去文字/水印不是它的强项**：MOSS 倾向在遮罩区**再写一串字**，而不是抹掉。这类任务更适合专用 inpaint 模型。
- **GGUF 编码器没有视觉塔**（缺 223 个 `visual.*` 权重）：不能做「参考图 → 文本编码器」，也不能用 `ai-toolkit` 编辑格式。需要视觉能力就换官方 w4a8。
- **turbo 与编辑 LoRA 可以组合**（实测有效），但 turbo 是蒸馏版，指令遵循弱于原版。
- **内存**：必须带 `--cache-none` 启动，否则模型常驻 14GB 内存会被内核 OOM killer 杀掉（实测 `anon-rss: 9.86 GB` 被杀）。

## 7. 启动参数

```bash
EXTRA_ARGS="--fast-disk --disable-pinned-memory --cache-none" ./start_comfyui.sh
```

`--cache-none` 让模型用完即卸载（代价：每次多 5~10 秒读盘），
`--fast-disk` 用磁盘做动态 VRAM 流式加载。
---

## 8. 卸载 / 回滚

```bash
# 只回滚对 ComfyUI 的代码改动（工作流与模型需手动删）
python3 patches/revert_patches.py /path/to/ComfyUI

# 彻底清理
rm -rf /path/to/models/moss
rm -f  /path/to/ComfyUI/user/default/workflows/MOSS-*.json
# 并从 extra_model_paths.yaml 删掉 moss: 那一块
```

`revert_patches.py` 按行定位还原，每一步都断言命中；找不到就整体中止不写盘，
写盘前还会 `py_compile` 校验，避免把 ComfyUI 改坏。`rollback/` 里留有打补丁后的
文件副本（`*.patched`），需要恢复 MOSS 支持时可直接覆盖回去。

---

## 9. 许可

- **本仓库自身**（README、`install.sh`、`patches/*.py`、`workflows/*.json`）：Apache-2.0，见 `LICENSE`。
- **MOSS-Image 模型与权重**：Apache-2.0（`KlingTeam/MOSS-Image`，可商用）。
- **ComfyUI / ComfyUI-GGUF**：GPL-3.0 / Apache-2.0。`patches/*.py` 只用文本方式在本地文件里
  定位并改写，**不包含、不再分发它们的源码副本**；`rollback/`（打补丁后的本地副本）已被
  `.gitignore` 排除，不入库。
