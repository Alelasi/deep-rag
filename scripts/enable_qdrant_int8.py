# -*- coding: utf-8 -*-
"""为已有 Qdrant 集合在线启用 INT8 标量量化（默认 dry-run 只读预览）。

用法：
    python scripts/enable_qdrant_int8.py --collection multidisc_lite_m3
    python scripts/enable_qdrant_int8.py --collection multidisc_lite_m3 --apply

说明：
- 使用 Qdrant `update_collection(quantization_config=ScalarQuantization(...))`，
  无需删库重建，但会在服务端触发后台量化建段；
- 默认不修改任何集合，仅打印当前点数、向量维度、量化状态与预估内存降幅；
- 仅在显式传入 `--apply` 且集合存在时执行变更。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _estimate_bytes(points: int, dim: int) -> tuple[float, float]:
    fp32_mb = points * dim * 4 / (1024 * 1024)
    int8_mb = points * dim * 1 / (1024 * 1024)
    return fp32_mb, int8_mb


def main() -> int:
    parser = argparse.ArgumentParser(description="检查或在线启用 Qdrant INT8 标量量化")
    parser.add_argument("--collection", required=True, help="目标集合名")
    parser.add_argument(
        "--quantile", type=float, default=0.99, help="INT8 量化分位点（默认 0.99）"
    )
    parser.add_argument(
        "--always-ram",
        action="store_true",
        default=True,
        help="将量化向量常驻内存以加速检索（默认开启）",
    )
    parser.add_argument(
        "--apply", action="store_true", help="显式执行修改（缺省仅为只读 dry-run）"
    )
    args = parser.parse_args()

    from qdrant_client.models import (
        ScalarQuantization,
        ScalarQuantizationConfig,
        ScalarType,
    )

    from src.retrieval.qdrant_client_factory import get_qdrant_client
    from src.security.input_guard import validate_collection_name

    try:
        col_name = validate_collection_name(args.collection, allow_system=False)
    except (PermissionError, ValueError) as exc:
        print(f"[ERROR] 非法或受保护集合名: {exc}", file=sys.stderr)
        return 2

    if not (0.5 <= args.quantile <= 1.0):
        print("[ERROR] quantile 需落在 [0.5, 1.0] 范围内", file=sys.stderr)
        return 2

    client = get_qdrant_client()
    info = client.get_collection(col_name)
    points = int(info.points_count or 0)
    vectors_cfg = getattr(info.config.params, "vectors", None)
    dim = int(getattr(vectors_cfg, "size", 0) or 0)
    cur_quant = getattr(info.config, "quantization_config", None)

    print(f"集合: {col_name}")
    print(f"点数: {points} | 维度: {dim} | 当前量化: {cur_quant}")
    if points and dim:
        fp32_mb, int8_mb = _estimate_bytes(points, dim)
        print(f"纯向量估算: fp32={fp32_mb:.2f} MB -> int8={int8_mb:.2f} MB (省 ~75%)")

    if not args.apply:
        print("[DRY-RUN] 未执行任何变更；确认后请追加 --apply 执行。")
        return 0

    quant_cfg = ScalarQuantization(
        scalar=ScalarQuantizationConfig(
            type=ScalarType.INT8,
            quantile=args.quantile,
            always_ram=bool(args.always_ram),
        )
    )
    ok = client.update_collection(
        collection_name=col_name,
        quantization_config=quant_cfg,
    )
    print(f"[APPLIED] update_collection returned: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
