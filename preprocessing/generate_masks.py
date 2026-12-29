"""
对比 origin 与 edit 中的成对图像，生成修改区域 mask，保存到 mask 目录。

配对规则（按优先级）：
1. 同名（不含扩展名）
2. 文件名末尾数字互相匹配（如 mesh_3.9.1001.jpg <-> 附加裂缝001.png）
3. 数量相等时按排序一一对应

输出为二值 PNG（修改区域=255，背景=0），默认文件名与 origin 图 stem 一致。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(folder: Path) -> List[Path]:
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def trailing_digits(name: str) -> Optional[str]:
    match = re.search(r"(\d+)(?=\.[^.]+$)", name)
    return match.group(1) if match else None


def numbers_match(a: str, b: str) -> bool:
    """判断两个末尾数字串是否表示同一编号（忽略前导零差异）。"""
    if a == b:
        return True
    # 1001 <-> 001, 12 <-> 012
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return longer.endswith(shorter) and int(shorter) == int(longer[-len(shorter) :])


def pair_images(
    origin_files: List[Path], edit_files: List[Path]
) -> List[Tuple[Path, Path]]:
    pairs: List[Tuple[Path, Path]] = []
    used_edits = set()

    edit_by_stem: Dict[str, Path] = {p.stem: p for p in edit_files}
    edit_by_digits: Dict[str, List[Path]] = {}
    for p in edit_files:
        digits = trailing_digits(p.name)
        if digits is not None:
            edit_by_digits.setdefault(digits, []).append(p)

    remaining_origins: List[Path] = []
    for origin in origin_files:
        # 1) 同名
        if origin.stem in edit_by_stem:
            edit = edit_by_stem[origin.stem]
            if edit not in used_edits:
                pairs.append((origin, edit))
                used_edits.add(edit)
                continue

        # 2) 末尾数字匹配
        origin_digits = trailing_digits(origin.name)
        matched = None
        if origin_digits is not None:
            for digits, candidates in edit_by_digits.items():
                if not numbers_match(origin_digits, digits):
                    continue
                for cand in candidates:
                    if cand not in used_edits:
                        matched = cand
                        break
                if matched is not None:
                    break

        if matched is not None:
            pairs.append((origin, matched))
            used_edits.add(matched)
        else:
            remaining_origins.append(origin)

    # 3) 剩余按排序一一对应
    remaining_edits = [p for p in edit_files if p not in used_edits]
    if remaining_origins and remaining_edits:
        n = min(len(remaining_origins), len(remaining_edits))
        for i in range(n):
            pairs.append((remaining_origins[i], remaining_edits[i]))

    return pairs


def compute_diff_mask(
    origin: np.ndarray,
    edited: np.ndarray,
    threshold: int,
    morph_open: int = 0,
    morph_close: int = 0,
) -> np.ndarray:
    """origin/edited: HxWx3 uint8 -> HxW uint8 {0,255}"""
    if origin.shape != edited.shape:
        raise ValueError(
            f"尺寸不一致: origin={origin.shape}, edit={edited.shape}"
        )

    diff = np.abs(origin.astype(np.int16) - edited.astype(np.int16)).max(axis=2)
    mask = (diff > threshold).astype(np.uint8) * 255

    if morph_open > 0 or morph_close > 0:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "使用形态学操作需要安装 opencv-python：pip install opencv-python"
            ) from exc

        if morph_open > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (morph_open, morph_open)
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if morph_close > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (morph_close, morph_close)
            )
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="对比 origin/edit，生成修改区域 mask"
    )
    parser.add_argument(
        "--origin-dir",
        type=Path,
        default=root / "origin",
        help="原图目录",
    )
    parser.add_argument(
        "--edit-dir",
        type=Path,
        default=root / "edit",
        help="修改后图片目录",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=root / "mask",
        help="mask 输出目录",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=15,
        help="像素差异阈值（任一通道差 > threshold 视为修改），默认 15",
    )
    parser.add_argument(
        "--morph-open",
        type=int,
        default=0,
        help="开运算核大小（去噪，0=关闭）",
    )
    parser.add_argument(
        "--morph-close",
        type=int,
        default=0,
        help="闭运算核大小（填洞，0=关闭）",
    )
    parser.add_argument(
        "--name-from",
        choices=["origin", "edit"],
        default="origin",
        help="输出 mask 文件名来源：origin 或 edit 的 stem",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印配对结果，不写文件",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.origin_dir.exists():
        raise FileNotFoundError(f"原图目录不存在: {args.origin_dir}")
    if not args.edit_dir.exists():
        raise FileNotFoundError(f"修改图目录不存在: {args.edit_dir}")

    origin_files = list_images(args.origin_dir)
    edit_files = list_images(args.edit_dir)
    if not origin_files:
        raise RuntimeError(f"原图目录为空: {args.origin_dir}")
    if not edit_files:
        raise RuntimeError(f"修改图目录为空: {args.edit_dir}")

    pairs = pair_images(origin_files, edit_files)
    if not pairs:
        raise RuntimeError("未能配对任何 origin/edit 图像，请检查文件名")

    print(f"共配对 {len(pairs)} 组图像，threshold={args.threshold}")
    for origin_path, edit_path in pairs:
        print(f"  {origin_path.name}  <->  {edit_path.name}")

    if args.dry_run:
        return

    args.mask_dir.mkdir(parents=True, exist_ok=True)

    for origin_path, edit_path in pairs:
        origin = load_rgb(origin_path)
        edited = load_rgb(edit_path)
        mask = compute_diff_mask(
            origin,
            edited,
            threshold=args.threshold,
            morph_open=args.morph_open,
            morph_close=args.morph_close,
        )

        stem = origin_path.stem if args.name_from == "origin" else edit_path.stem
        out_path = args.mask_dir / f"{stem}.png"
        save_mask(mask, out_path)

        changed = int((mask > 0).sum())
        total = mask.size
        print(
            f"[OK] {out_path.name}: changed={changed} "
            f"({changed / total * 100:.4f}%)"
        )

    print(f"完成，mask 已保存到: {args.mask_dir}")


if __name__ == "__main__":
    main()
