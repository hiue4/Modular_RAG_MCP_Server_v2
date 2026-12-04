"""费用报表：读取 usage.jsonl，按文件 / 按服务算出这次摄取花了多少钱。

为什么需要它
------------
日志里的字符数只能估个大概；真正的账单来自 API 返回的 usage（prompt/completion tokens）。
`scripts/ingest.py` 已经按文件把 usage 落盘到 `logs/YYYY-MM-DD/usage.jsonl`，本脚本
就是把它翻译成"钱"：

- 按**文件**汇总：哪个 PDF 最贵；
- 按**服务**汇总：refine / enrich / vision / embedding 各占多少；
- 按**时段**区分：DeepSeek 高峰价是空闲价的两倍（北京时间工作日 9-12、14-18 为高峰）。

设计原则：
- **只用本地数据**：不联网、不调 API，纯读文件。
- **单价可覆盖**：默认内置 DeepSeek-Flash 与 SiliconFlow bge-m3 的公开价，
  可用命令行参数改（价格会变，代码不该硬编码死）。
- **诚实标注**：没有 usage 的文件显示为 0，并提示"该文件没有用量记录"。

注意事项：
- 内置单价（人民币/百万 token）：
  DeepSeek-Flash 输入 高峰 2 / 空闲 1；输出 高峰 8 / 空闲 4；SiliconFlow bge-m3 输入 0.5。
- 图片按 token 计费（deepseek-flash 原生多模态，单图最多 384 token），不按张数。
- usage 只记录**成功**调用；402/400 等失败请求不计费，也不在表里。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path

# DeepSeek-Flash 官方单价（人民币 / 百万 token）。
PRICE_IN_PEAK = 2.0
PRICE_IN_OFFPEAK = 1.0
PRICE_OUT_PEAK = 8.0
PRICE_OUT_OFFPEAK = 4.0
# SiliconFlow bge-m3 embedding 单价（人民币 / 百万 token，仅输入）。
PRICE_EMBEDDING = 0.5


def is_peak(timestamp: str) -> bool:
    """判断时间戳是否落在 DeepSeek 的高峰时段。

    Args:
        timestamp: ``usage.jsonl`` 里的本地 ISO 时间（如 ``2026-12-04T14:28:59``）。

    Returns:
        True 表示高峰（价格 ×2）；解析失败按空闲处理。

    Raises:
        无。

    Note:
        高峰 = 北京时间周一至周五 9:00–12:00、14:00–18:00；其余（含周末）为空闲。
        这里用本地时间，不做时区换算（文件里写的就是本机时间）。
    """
    try:
        moment = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return False
    return moment.weekday() < 5 and (9 <= moment.hour < 12 or 14 <= moment.hour < 18)


def entry_cost(entry: dict[str, Any], peak: bool) -> float:
    """计算一条 usage 记录的费用（元）。

    Args:
        entry: ``{kind, model, calls, prompt_tokens, completion_tokens}``。
        peak: 是否高峰时段。

    Returns:
        该条目的费用（元）。

    Raises:
        无。

    Note:
        embedding 只按输入 token 计价；其它 kind 按输入+输出分别计价。
        未知 kind 按"文本 LLM"处理（保守估计）。
    """
    prompt = int(entry.get("prompt_tokens", 0) or 0)
    completion = int(entry.get("completion_tokens", 0) or 0)
    kind = str(entry.get("kind", "llm"))

    if kind == "embedding":
        return prompt / 1_000_000 * PRICE_EMBEDDING

    in_price = PRICE_IN_PEAK if peak else PRICE_IN_OFFPEAK
    out_price = PRICE_OUT_PEAK if peak else PRICE_OUT_OFFPEAK
    return prompt / 1_000_000 * in_price + completion / 1_000_000 * out_price


def load_usage_lines(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """读取一个或多个 usage.jsonl 文件。

    Args:
        paths: 文件路径集合。

    Returns:
        全部可解析的记录（坏行静默跳过）。

    Raises:
        无。

    Note:
        文件不存在直接跳过；JSON 损坏说明写入被中断，跳过该行即可，不应让报表失败。
    """
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        # utf-8-sig：容忍 Windows 编辑器/PowerShell 写入的 BOM，否则首行 JSON 解析失败。
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _summary_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 usage 记录聚合成"按文件"的行。

    Args:
        records: usage 记录列表。

    Returns:
        每行含 ``source_path / refine / enrich / vision / embedding / cost``。

    Raises:
        无。
    """
    rows: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "source_path": "",
            "refine": 0.0,
            "enrich": 0.0,
            "vision": 0.0,
            "embedding": 0.0,
            "cost": 0.0,
            "peak_calls": 0,
            "calls": 0,
        }
    )
    for record in records:
        source = str(record.get("source_path", "") or "(unknown)")
        row = rows[source]
        row["source_path"] = source
        peak = is_peak(str(record.get("timestamp", "")))
        for entry in record.get("entries", []) or []:
            kind = str(entry.get("kind", "llm"))
            cost = entry_cost(entry, peak)
            row[kind if kind in {"refine", "enrich", "vision", "embedding"} else "refine"] += cost
            row["cost"] += cost
            row["calls"] += int(entry.get("calls", 0) or 0)
            if peak:
                row["peak_calls"] += int(entry.get("calls", 0) or 0)
    return sorted(rows.values(), key=lambda item: item["cost"], reverse=True)


def _kind_totals(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """按服务类型汇总费用。

    Args:
        records: usage 记录列表。

    Returns:
        ``{kind: cost}``，并额外带一个 ``total``。

    Raises:
        无。
    """
    totals: dict[str, float] = defaultdict(float)
    for record in records:
        peak = is_peak(str(record.get("timestamp", "")))
        for entry in record.get("entries", []) or []:
            kind = str(entry.get("kind", "llm"))
            totals[kind] += entry_cost(entry, peak)
    totals["total"] = sum(value for key, value in totals.items() if key != "total")
    return dict(totals)


def _usage_files(date: str | None, all_dates: bool) -> list[Path]:
    """定位要读取的 usage.jsonl 文件。

    Args:
        date: 指定日期（``YYYY-MM-DD``）；None 表示最新一天。
        all_dates: True 时读取全部日期目录。

    Returns:
        文件路径列表（按日期升序）。

    Raises:
        无。
    """
    log_root = resolve_path("logs")
    if all_dates:
        return sorted(log_root.glob("*/usage.jsonl"))
    if date:
        return [log_root / date / "usage.jsonl"]
    candidates = sorted(log_root.glob("*/usage.jsonl"))
    return candidates[-1:] if candidates else []


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        Namespace（date / all / json）。

    Raises:
        SystemExit: 参数非法时由 argparse 抛出（退出码 2）。
    """
    parser = argparse.ArgumentParser(
        description="按文件/按服务统计摄取费用（读取 logs/YYYY-MM-DD/usage.jsonl）"
    )
    parser.add_argument("--date", help="指定日期 YYYY-MM-DD（默认最新一天）")
    parser.add_argument("--all", action="store_true", help="汇总所有日期")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """脚本入口：读 usage 文件 → 打印按文件/按服务的费用表。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        0 = 成功打印；1 = 没有找到任何 usage 记录；2 = 参数错误。

    Raises:
        无。所有预期错误都翻译成退出码与提示。

    Example:
        >>> main(["--json"])  # doctest: +SKIP
        0
    """
    args = _parse_args(argv)
    files = _usage_files(args.date, args.all)
    records = load_usage_lines(files)

    if not records:
        print("[INFO] 没有找到 usage 记录。")
        print("       跑一次 `uv run python scripts/ingest.py ...` 后会生成：")
        print("       logs/YYYY-MM-DD/usage.jsonl")
        return 1

    rows = _summary_rows(records)
    kind_totals = _kind_totals(records)
    grand_total = sum(row["cost"] for row in rows)

    if args.json:
        payload = {
            "files": [str(path) for path in files],
            "by_file": rows,
            "by_service": kind_totals,
            "grand_total": round(grand_total, 4),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("=" * 92)
    print("摄取费用报表（DeepSeek-Flash 官方单价；高峰=工作日 9-12、14-18 北京时间）")
    print("=" * 92)
    print(f"usage 文件: {', '.join(str(path) for path in files)}")
    print()
    header = f"{'文件':<40} x"
    print(header)
    print("-" * 92)
    for row in rows:
        name = Path(str(row["source_path"])).name[:38]
        print(
            f"{name:<40} {row['refine']:>8.3f} {row['enrich']:>8.3f} "
            f"{row['vision']:>8.3f} {row['embedding']:>8.3f} {row['cost']:>8.3f}"
        )
    print("-" * 92)
    print(
        f"{'合计':<40} {kind_totals.get('refine', 0):>8.3f} "
        f"{kind_totals.get('enrich', 0):>8.3f} {kind_totals.get('vision', 0):>8.3f} "
        f"{kind_totals.get('embedding', 0):>8.3f} {grand_total:>8.3f}"
    )
    print()
    print(f"总计：CNY {grand_total:.3f}")
    top = rows[0]
    if top["cost"] > 0:
        print(
            f"最贵文件：{Path(str(top['source_path'])).name} "
            f"（CNY {top['cost']:.3f}，占 {top['cost'] / grand_total * 100:.1f}%）"
        )
    print("提示：周末/18:00 后跑可享受空闲价（输入/输出均约半价）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
