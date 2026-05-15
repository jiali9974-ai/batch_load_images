import os
import re
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}


# ============================================================================
# 文件扫描
# ============================================================================

def _natural_sort_key(name: str) -> tuple:
    parts = re.split(r"(\d+)", name)
    return tuple(int(p) if p.isdigit() else p.lower() for p in parts)


def _scan_files(
    folder: str,
    extensions: str,
    recursive: bool,
    sort_by: str,
    sort_asc: bool,
) -> List[Path]:
    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"文件夹不存在: {folder}")
    if not folder_path.is_dir():
        raise NotADirectoryError(f"路径不是文件夹: {folder}")

    raw = [e.strip().lower() for e in extensions.replace(" ", "").split(",") if e.strip()]
    if not raw or "*" in raw:
        exts = IMAGE_EXTENSIONS
    else:
        exts = {e if e.startswith(".") else f".{e}" for e in raw}

    files: List[Path] = []
    iterator = folder_path.rglob("*") if recursive else folder_path.iterdir()
    for p in iterator:
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)

    if sort_by == "按修改时间":
        files.sort(key=lambda p: p.stat().st_mtime, reverse=not sort_asc)
    else:
        files.sort(key=lambda p: _natural_sort_key(p.name))
        if not sort_asc:
            files.reverse()

    return files


# ============================================================================
# PIL / Tensor 转换
# ============================================================================

def _pil_to_image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.array(image).astype(np.float32) / 255.0
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    elif array.shape[-1] == 1:
        array = np.broadcast_to(array, (array.shape[0], array.shape[1], 3))
    elif array.shape[-1] == 4:
        array = array[:, :, :3]
    return torch.from_numpy(array)


def _pil_to_mask_tensor(image: Image.Image) -> torch.Tensor:
    if image.mode == "RGBA":
        alpha = np.array(image.getchannel("A")).astype(np.float32) / 255.0
        return torch.from_numpy(alpha)
    if image.mode == "LA":
        alpha = np.array(image.getchannel("A")).astype(np.float32) / 255.0
        return torch.from_numpy(alpha)
    if image.mode in ("P", "PA") and "transparency" in image.info:
        return _pil_to_mask_tensor(image.convert("RGBA"))
    return torch.zeros((image.height, image.width), dtype=torch.float32)


# ============================================================================
# 提示词解析
# ============================================================================

def _parse_prompts(prompt_text: str) -> List[str]:
    lines = (prompt_text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return [line.strip() for line in lines if line.strip()]


# ============================================================================
# 断点续跑
# ============================================================================

def _read_checkpoint(checkpoint_path: str) -> int:
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return 0
    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return int(data.get("processed", 0))
    except Exception:
        return 0


def _write_checkpoint(checkpoint_path: str, processed: int):
    if not checkpoint_path:
        return
    try:
        Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump({
                "processed": processed,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, ensure_ascii=False)
    except Exception:
        pass


# ============================================================================
# 主节点
# ============================================================================

class BatchLoadImages:
    """批量加载节点：从文件夹读入多张图像，保持原始尺寸，支持排序过滤、遍历控制、笛卡尔积展开、断点续跑。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # ── 数据源 ──
                "文件夹路径": ("STRING", {"default": "", "multiline": False, "dynamicPrompts": False}),

                # ── 排序过滤 ──
                "排序方式": (["按文件名", "按修改时间"],),
                "排序方向": (["升序", "降序"],),
                "文件扩展名": ("STRING", {"default": "png,jpg,jpeg,webp,bmp"}),
                "递归子目录": ("BOOLEAN", {"default": False}),

                # ── 遍历控制 ──
                "起始索引": ("INT", {"default": 0, "min": 0, "max": 999999, "step": 1}),
                "最大数量": ("INT", {"default": 0, "min": 0, "max": 999999, "step": 1}),
                "断点续跑": ("BOOLEAN", {"default": False}),

                # ── 缩放 ──
                "缩放模式": (["无", "拉伸", "等比填充", "居中裁剪"],),
                "输出宽度": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),
                "输出高度": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 8}),

                # ── 旋转 ──
                "旋转角度": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 0.1}),

                # ── 组合循环 ──
                "提示词列表": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False}),
                "每图种子数": ("INT", {"default": 1, "min": 1, "max": 999, "step": 1}),

                # ── 显存优化 ──
                "分批输出数量": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "失败跳过": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "断点文件": ("STRING", {"default": "", "multiline": False, "dynamicPrompts": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT")
    RETURN_NAMES = ("图像", "遮罩", "提示词输出", "图片数量")
    FUNCTION = "load_images"
    CATEGORY = "image/batch"

    def load_images(
        self,
        文件夹路径: str,
        排序方式: str,
        排序方向: str,
        文件扩展名: str,
        递归子目录: bool,
        起始索引: int,
        最大数量: int,
        断点续跑: bool,
        缩放模式: str,
        输出宽度: int,
        输出高度: int,
        旋转角度: float,
        提示词列表: str,
        每图种子数: int,
        分批输出数量: int,
        失败跳过: bool,
        断点文件: str = "",
    ):
        # ── 断点续跑：读取进度 ──
        checkpoint_offset = 0
        if 断点续跑 and 断点文件.strip():
            checkpoint_offset = _read_checkpoint(断点文件.strip())

        # ── 解析提示词 ──
        prompts = _parse_prompts(提示词列表)

        # ── 扫描文件 ──
        folder = 文件夹路径.strip()
        if not folder:
            blank = torch.zeros((1, 512, 512, 3), dtype=torch.float32)
            return (blank, torch.zeros((1, 512, 512)), "", 0)

        files = _scan_files(folder, 文件扩展名, 递归子目录, 排序方式, 排序方向 == "升序")

        # 应用分页
        start = 起始索引 + checkpoint_offset
        end = start + 最大数量 if 最大数量 > 0 else len(files)
        files = files[start:end]

        # ── 加载图像 ──
        pil_images: List[Image.Image] = []
        for fp in files:
            try:
                img = Image.open(fp)
                img.load()
                pil_images.append(img)
            except Exception as e:
                if 失败跳过:
                    print(f"[BatchLoadImages] 跳过损坏文件: {fp} — {e}")
                    continue
                else:
                    raise

        print(f"[BatchLoadImages] 加载 {len(pil_images)} 个图像")

        # ── 预处理（缩放 + 旋转）──
        processed: List[Image.Image] = []
        for img in pil_images:
            try:
                # 缩放
                if 缩放模式 != "无" and 输出宽度 > 0 and 输出高度 > 0:
                    if 缩放模式 == "拉伸":
                        img = img.resize((输出宽度, 输出高度), Image.LANCZOS)
                    elif 缩放模式 == "等比填充":
                        img = ImageOps.pad(img, (输出宽度, 输出高度), color=(0, 0, 0), centering=(0.5, 0.5))
                    elif 缩放模式 == "居中裁剪":
                        img = ImageOps.fit(img, (输出宽度, 输出高度), method=Image.LANCZOS, centering=(0.5, 0.5))
                # 旋转
                if 旋转角度 != 0.0:
                    img = img.rotate(float(旋转角度), resample=Image.BICUBIC, expand=True)
                processed.append(img)
            except Exception as e:
                if 失败跳过:
                    print(f"[BatchLoadImages] 预处理失败，跳过: {e}")
                    continue
                else:
                    raise

        if not processed:
            blank = torch.zeros((1, 512, 512, 3), dtype=torch.float32)
            return (blank, torch.zeros((1, 512, 512)), "", 0)

        # ── 笛卡尔积展开：图像 × 提示词 × 种子 ──
        effective_prompts = prompts if prompts else [""]
        seeds_per = max(1, 每图种子数)

        source_indices: List[int] = []
        expanded_prompts: List[str] = []
        expanded_seeds: List[int] = []
        for i in range(len(processed)):
            for p in effective_prompts:
                for s in range(seeds_per):
                    source_indices.append(i)
                    expanded_prompts.append(p)
                    expanded_seeds.append(s)

        total_output = len(source_indices)
        print(f"[BatchLoadImages] 笛卡尔积展开: {len(processed)} 图 × {len(effective_prompts)} 提示词 × {seeds_per} 种子 = {total_output} 输出")

        # ── 分批输出 ──
        batch_size = 分批输出数量 if 分批输出数量 > 0 else total_output
        output_start = 0

        if 断点续跑 and 断点文件.strip():
            cp2 = _read_checkpoint(断点文件.strip() + ".cartesian")
            output_start = cp2

        output_end = min(output_start + batch_size, total_output)

        slice_indices = source_indices[output_start:output_end]
        slice_prompts = expanded_prompts[output_start:output_end]
        slice_seeds = expanded_seeds[output_start:output_end]

        # ── 构建张量 ──
        image_tensors: List[torch.Tensor] = []
        mask_tensors: List[torch.Tensor] = []
        for idx in slice_indices:
            img = processed[idx]
            image_tensors.append(_pil_to_image_tensor(img))
            mask_tensors.append(_pil_to_mask_tensor(img))

        # 尺寸不一致时，以最大宽高为基准黑边填充（不缩放内容）
        max_h = max(t.shape[0] for t in image_tensors)
        max_w = max(t.shape[1] for t in image_tensors)

        padded_images: List[torch.Tensor] = []
        padded_masks: List[torch.Tensor] = []
        for img_t, mask_t in zip(image_tensors, mask_tensors):
            h, w = img_t.shape[0], img_t.shape[1]
            if h == max_h and w == max_w:
                padded_images.append(img_t)
                padded_masks.append(mask_t)
            else:
                pad_h = max_h - h
                pad_w = max_w - w
                padded_images.append(
                    torch.nn.functional.pad(img_t.permute(2, 0, 1), (0, pad_w, 0, pad_h)).permute(1, 2, 0)
                )
                padded_masks.append(
                    torch.nn.functional.pad(mask_t, (0, pad_w, 0, pad_h))
                )

        image_batch = torch.stack(padded_images, dim=0)
        mask_batch = torch.stack(padded_masks, dim=0)

        # 构建提示词输出
        prompt_lines = [
            f"{p} | seed={s}" if p else f"seed={s}"
            for p, s in zip(slice_prompts, slice_seeds)
        ]
        prompt_output = "\n".join(prompt_lines)

        # ── 更新断点 ──
        if 断点续跑 and 断点文件.strip():
            if output_end >= total_output:
                _write_checkpoint(断点文件.strip(), 起始索引 + (最大数量 if 最大数量 > 0 else len(processed)))
                _write_checkpoint(断点文件.strip() + ".cartesian", 0)
            else:
                _write_checkpoint(断点文件.strip() + ".cartesian", output_end)

        return (image_batch, mask_batch, prompt_output, len(slice_indices))
