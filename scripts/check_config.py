"""配置自检：一条命令告诉你"当前配置还缺什么、能不能开始用"。

为什么存在这个脚本
------------------
项目的配置分两处（`.env` 的密钥 + `config/settings.yaml` 的行为），且每个 provider 的
密钥解析链、端点来源、默认值都不同（例如 DeepSeek 不读 yaml 里的 api_key、文本 LLM
不读 `llm.base_url`、Vision 不支持 ollama）。新手最常见的卡点不是"代码跑不起来"，
而是"到底还差哪一项"。

本脚本的做法是**按真实工厂把组件构造一遍**（只构造、不发任何网络请求），因此它验证的是
生产代码里那条真实的解析链，而不是脚本自己重写的判断逻辑：

- LLM / Embedding 构造成功 → 密钥与端点真的能解析；
- 构造失败 → 直接把 Provider 抛出的可操作错误原文展示出来；
- 另外检查目录可写性、Prompt 模板齐全性、`.env` 是否存在。

设计原则：
- **绝不打印密钥**：只报告"已解析 / 来自哪里 / 长度"，连前几位都不显示。
- **只读**：不创建 Chroma collection、不写 trace、不发请求；目录检查只做 `os.access`。
- **分级**：必需组件失败 = FAIL（退出码 1）；可选组件（Vision/Rerank/Evaluation）失败
  只记 WARN——它们在规格里本就是"优雅降级"的对象。

注意事项：
- 必须在仓库根、在 uv 环境内运行：`uv run python scripts/check_config.py`。
- 退出码：0 = 必需组件就绪（允许存在可选能力的 WARN）；1 = 有 FAIL **或密钥仍是
  `.env.example` 里的占位符**（结构没问题但真实调用必然 401）；2 = 配置文件无法加载。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Windows 控制台默认非 UTF-8：输出含中文与 ✅/⚠️，必须重包（规格 2.4）。
if sys.platform == "win32":  # pragma: no cover - 平台相关
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 规格要求的四个 Prompt 模板。
PROMPT_FILES = (
    "config/prompts/chunk_refinement.txt",
    "config/prompts/metadata_enrichment.txt",
    "config/prompts/image_captioning.txt",
    "config/prompts/rerank.txt",
)

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"


@dataclass
class CheckResult:
    """单条检查的结果。

    Attributes:
        name: 检查项名称（如 ``"LLM"`` / ``"Chroma 目录"``）。
        status: ``OK`` / ``WARN`` / ``FAIL``。
        detail: 面向用户的说明（**不得包含密钥**）。

    Example:
        >>> CheckResult("LLM", OK, "deepseek / deepseek-flash，key 已解析").status
        'OK'

    Note:
        ``WARN`` 不会影响退出码；只有 ``FAIL`` 会把退出码变成 1。
    """

    name: str
    status: str
    detail: str


def _display_width(text: str) -> int:
    """计算字符串在等宽终端里的显示宽度（CJK 记 2 列）。

    Args:
        text: 任意字符串。

    Returns:
        显示列数。

    Raises:
        无。

    Note:
        不做这个修正，中文列会整体右移，表格看起来是歪的。
    """
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def _pad(text: str, width: int) -> str:
    """按显示宽度右侧补空格。

    Args:
        text: 待补齐文本。
        width: 目标显示宽度。

    Returns:
        补好空格的字符串（已超宽则原样返回）。

    Raises:
        无。
    """
    return text + " " * max(0, width - _display_width(text))


def _icon(status: str) -> str:
    """把状态映射成图标。

    Args:
        status: ``OK`` / ``WARN`` / ``FAIL``。

    Returns:
        对应 emoji。

    Raises:
        无。
    """
    return {OK: "✅", WARN: "⚠️ ", FAIL: "❌"}.get(status, "❔")


def _dir_status(relative: str) -> tuple[str, str]:
    """检查一个目录（或文件父目录）是否存在且可写。

    Args:
        relative: 相对仓库根的路径。

    Returns:
        ``(status, detail)``。

    Raises:
        无。

    Note:
        不创建目录：已有同名文件占位、或最近的可写祖先不存在时，直接报告问题，
        避免"检查配置"反而产生副作用。
    """
    target = (REPO_ROOT / relative).resolve() if not Path(relative).is_absolute() else Path(relative)

    # Step 1: 已是文件：报告的应是父目录，但先把"它是个文件"这件事说清楚。
    if target.exists() and target.is_file():
        return WARN, f"{target} 已存在且是文件（预期是目录）"

    # Step 2: 目录存在 → 只看可写性。
    if target.is_dir():
        return (OK, f"{target}（可写）") if os.access(target, os.W_OK) else (FAIL, f"{target}（不可写）")

    # Step 3: 不存在 → 找最近存在的祖先，判断能否创建。
    ancestor = target
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        return FAIL, f"{target}（最近的祖先 {ancestor} 不是目录）"
    if not os.access(ancestor, os.W_OK):
        return FAIL, f"{target}（祖先 {ancestor} 不可写，无法创建）"
    return OK, f"{target}（不存在，首次运行会自动创建）"


def _key_hint(section: str, provider: str) -> str:
    """给出某个 provider 的密钥来源说明（不读取具体值）。

    Args:
        section: ``llm`` / ``embedding`` / ``vision_llm``。
        provider: provider 名。

    Returns:
        人类可读的来源提示，如 ``"来自 DEEPSEEK_API_KEY"``。

    Raises:
        无。

    Note:
        这里只做"提示"，真正的判定交给工厂构造是否成功——两处不一致时以工厂为准。
        文本 LLM 的 DeepSeek 实现有意不读 yaml 的 api_key，所以来源表要与实现一致。
    """
    provider = provider.lower()
    env_map: dict[str, dict[str, tuple[str, ...]]] = {
        "llm": {
            "openai": ("OPENAI_API_KEY",),
            "azure": ("AZURE_OPENAI_API_KEY",),
            "deepseek": ("DEEPSEEK_API_KEY",),
        },
        "embedding": {
            "openai": ("OPENAI_API_KEY",),
            "azure": ("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"),
            "ollama": (),
        },
        "vision_llm": {
            "openai": ("OPENAI_API_KEY",),
            "azure": ("AZURE_OPENAI_API_KEY",),
            "deepseek": ("DEEPSEEK_API_KEY",),
        },
    }
    envs = env_map.get(section, {}).get(provider, ())
    if not envs:
        return "无需密钥（本地 ollama）"

    for name in envs:
        if os.environ.get(name):
            return f"来自环境变量 {name}"
    return "缺失（未在 .env/环境变量中找到 " + " / ".join(envs) + "）"


def _looks_placeholder(value: str) -> bool:
    """判断一个密钥值是否像 `.env.example` 里的占位符。

    Args:
        value: 解析出来的密钥原文（**只在本函数内部使用，不会打印**）。

    Returns:
        True 表示"长度过短或含典型占位词"，几乎肯定不是真密钥。

    Raises:
        无。

    Note:
        这是启发式判断，不是安全校验：目的是把"配置能构造通过，但真实调用必然 401"
        这种情况提前点出来，而不是假装一切就绪。常见真实 key 长度远超 16 字符。
    """
    text = str(value or "").strip().lower()
    if not text:
        return True
    if len(text) < 16:
        return True
    return any(marker in text for marker in ("xxxx", "your_", "your-", "changeme", "placeholder", "sk-xxx"))


def _key_note(value: str) -> str:
    """生成密钥质量提示（不泄露内容，只给长度与占位符判断）。

    Args:
        value: 解析出来的密钥原文。

    Returns:
        ``""``（正常）或一段中文提示。

    Raises:
        无。
    """
    if not value:
        return ""
    if _looks_placeholder(value):
        return f"（疑似占位符，长度仅 {len(value)}，请替换为真实密钥）"
    return ""


def _check_llm(settings) -> CheckResult:
    """构造文本 LLM 并报告解析结果。

    Args:
        settings: 已加载的 Settings。

    Returns:
        检查结果；构造失败为 FAIL（文本 LLM 是必需组件）。

    Raises:
        无。任何异常都被转换成 FAIL 结果，脚本不会因配置错误崩掉。
    """
    from src.libs.llm.llm_factory import LLMFactory

    provider = settings.llm.provider
    model = settings.llm.model
    try:
        llm = LLMFactory.create(settings)
    except Exception as exc:  # noqa: BLE001 - 配置错误类型不稳定，统一展示
        return CheckResult(
            "LLM（文本）",
            FAIL,
            f"provider={provider} model={model} 构造失败：{str(exc)[:260]} | {_key_hint('llm', provider)}",
        )

    base_url = getattr(llm, "base_url", None) or "(provider 内置端点)"
    key_value = str(getattr(llm, "api_key", "") or "")
    key_text = "无需密钥" if not key_value else f"key 已解析（{len(key_value)} 字符）"
    status = WARN if _key_note(key_value) else OK
    return CheckResult(
        "LLM（文本）",
        status,
        f"{type(llm).__name__} / {model} | {key_text}{_key_note(key_value)} | "
        f"{_key_hint('llm', provider)} | 端点={base_url}",
    )


def _check_embedding(settings) -> CheckResult:
    """构造 Embedding 并报告维度与端点。

    Args:
        settings: 已加载的 Settings。

    Returns:
        检查结果；构造失败为 FAIL（稠密检索/摄取都依赖它）。

    Raises:
        无。
    """
    from src.libs.embedding.embedding_factory import EmbeddingFactory

    provider = settings.embedding.provider
    try:
        client = EmbeddingFactory.create(settings)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            "Embedding",
            FAIL,
            f"provider={provider} model={settings.embedding.model} 构造失败：{str(exc)[:260]} | "
            f"{_key_hint('embedding', provider)}",
        )

    dimension = getattr(client, "get_dimension", lambda: None)()
    base_url = getattr(client, "base_url", None) or getattr(client, "azure_endpoint", None) or "(视 provider 而定)"
    key_value = str(getattr(client, "api_key", "") or "")
    key_note = _key_note(key_value)
    mismatch = dimension is not None and dimension != settings.embedding.dimensions

    detail = (
        f"{type(client).__name__} / {settings.embedding.model} | "
        f"dimensions={settings.embedding.dimensions} | {_key_hint('embedding', provider)} | "
        f"端点={base_url}{key_note}"
    )
    if mismatch:
        # 维度不一致不会在构造期报错，但之后 Chroma 查询一定失败——提前点出来。
        detail += f" | 实现推断维度为 {dimension}，建议把 dimensions 改成 {dimension}"
        return CheckResult("Embedding", WARN, detail)
    return CheckResult("Embedding", WARN if key_note else OK, detail)


def _check_vision(settings) -> CheckResult:
    """构造 Vision LLM（未启用时直接 OK）。

    Args:
        settings: 已加载的 Settings。

    Returns:
        检查结果；段缺失/禁用记 OK，启用但构造失败记 WARN（图片打标可降级）。

    Raises:
        无。
    """
    vision = settings.vision_llm
    if vision is None:
        return CheckResult("Vision（图片打标）", OK, "未配置 vision_llm 段 → 不做图片打标（预期行为）")
    if not vision.enabled:
        return CheckResult("Vision（图片打标）", OK, "vision_llm.enabled=false → 不做图片打标")
    if vision.provider.lower() == "ollama":
        return CheckResult(
            "Vision（图片打标）",
            WARN,
            "provider=ollama 不受支持（视觉工厂仅注册 openai/azure/deepseek）→ 将静默降级为不打标；"
            "请改用三家之一，或删除 vision_llm 段",
        )

    from src.libs.llm.llm_factory import LLMFactory

    try:
        client = LLMFactory.create_vision_llm(settings)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            "Vision（图片打标）",
            WARN,
            f"provider={vision.provider} 构造失败（摄取仍可继续，仅不做打标）：{str(exc)[:220]} | "
            f"{_key_hint('vision_llm', vision.provider)}",
        )

    key_value = str(getattr(client, "api_key", "") or "")
    key_note = _key_note(key_value)
    return CheckResult(
        "Vision（图片打标）",
        WARN if key_note else OK,
        f"{type(client).__name__} / {vision.model} | key 已解析（{len(key_value)} 字符）{key_note} | "
        f"{_key_hint('vision_llm', vision.provider)} | 端点={getattr(client, 'base_url', '?')}",
    )


def _check_splitter(settings) -> CheckResult:
    """构造切分器（摄取必需）。

    Args:
        settings: 已加载的 Settings。

    Returns:
        检查结果；失败为 FAIL。

    Raises:
        无。
    """
    if settings.ingestion is None:
        return CheckResult("Splitter", FAIL, "settings.ingestion 缺失：摄取流水线无法工作")
    from src.libs.splitter.splitter_factory import SplitterFactory

    try:
        splitter = SplitterFactory.create(settings)
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Splitter", FAIL, f"provider={settings.ingestion.splitter} 构造失败：{str(exc)[:220]}")
    return CheckResult(
        "Splitter",
        OK,
        f"{type(splitter).__name__} | chunk_size={settings.ingestion.chunk_size} "
        f"overlap={settings.ingestion.chunk_overlap}",
    )


def _check_reranker(settings) -> CheckResult:
    """构造重排器（可选组件，失败只 WARN）。

    Args:
        settings: 已加载的 Settings。

    Returns:
        检查结果。

    Raises:
        无。
    """
    from src.libs.reranker.reranker_factory import RerankerFactory

    if not settings.rerank.enabled or settings.rerank.provider.lower() == "none":
        return CheckResult("Reranker", OK, "未启用（provider=none / enabled=false）→ 使用 NoneReranker")

    try:
        reranker = RerankerFactory.create(settings)
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        hint = ""
        if "sentence" in text.lower() or "cross_encoder" in settings.rerank.provider.lower():
            hint = " → 如需 cross_encoder 请先 `uv add sentence-transformers`；否则改用 llm/none"
        return CheckResult(
            "Reranker",
            WARN,
            f"provider={settings.rerank.provider} 构造失败（查询会降级为原序）：{text[:220]}{hint}",
        )
    return CheckResult("Reranker", OK, f"{type(reranker).__name__} | top_k={settings.rerank.top_k}")


def _check_evaluator(settings) -> CheckResult:
    """构造评估器（可选组件，失败只 WARN）。

    Args:
        settings: 已加载的 Settings。

    Returns:
        检查结果。

    Raises:
        无。
    """
    from src.libs.evaluator.evaluator_factory import EvaluatorFactory

    if not settings.evaluation.enabled:
        return CheckResult("Evaluator", OK, "evaluation.enabled=false → NoneEvaluator（评估命令指标为空）")
    try:
        evaluator = EvaluatorFactory.create(settings)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            "Evaluator",
            WARN,
            f"provider={settings.evaluation.provider} 构造失败：{str(exc)[:220]}",
        )
    return CheckResult(
        "Evaluator",
        OK,
        f"{type(evaluator).__name__} | provider={settings.evaluation.provider} | "
        f"metrics={settings.evaluation.metrics}",
    )


def _check_paths(settings) -> list[CheckResult]:
    """检查数据目录与 trace 目录的可写性。

    Args:
        settings: 已加载的 Settings。

    Returns:
        若干检查结果（Chroma / BM25 / 图片 / SQLite / trace）。

    Raises:
        无。
    """
    results: list[CheckResult] = []

    results.append(CheckResult("Chroma 目录", *_dir_status(settings.vector_store.persist_directory)))
    results.append(CheckResult("BM25 目录", *_dir_status("data/db/bm25")))
    results.append(CheckResult("图片目录", *_dir_status("data/images")))
    results.append(CheckResult("SQLite 目录", *_dir_status("data/db")))

    trace_parent = Path(settings.observability.trace_file).parent
    results.append(CheckResult("trace 目录", *_dir_status(str(trace_parent))))
    return results


def _check_prompts(settings) -> CheckResult:
    """检查四个 Prompt 模板（含可自定义的两个路径）。

    Args:
        settings: 已加载的 Settings。

    Returns:
        结果；缺文件为 FAIL（没有模板，Transform/重排链路会直接报错）。

    Raises:
        无。
    """
    missing: list[str] = []
    for relative in PROMPT_FILES:
        if not (REPO_ROOT / relative).exists():
            missing.append(relative)

    # 自定义 prompt_path 也要检查（规格允许覆盖默认路径）。
    if settings.ingestion is not None:
        for section in (settings.ingestion.chunk_refiner, settings.ingestion.metadata_enricher):
            if not section:
                continue
            custom = section.get("prompt_path")
            if custom and not (REPO_ROOT / str(custom)).exists():
                missing.append(str(custom))

    if missing:
        return CheckResult("Prompt 模板", FAIL, "缺失：" + "，".join(missing))
    return CheckResult("Prompt 模板", OK, f"{len(PROMPT_FILES)} 个模板齐全")


def _run_checks(settings) -> list[CheckResult]:
    """按顺序执行全部检查。

    Args:
        settings: 已加载的 Settings。

    Returns:
        结果列表（顺序：配置 → 组件 → 依赖 → 目录 → 模板）。

    Raises:
        无。每个检查器内部自行兜底。
    """
    results: list[CheckResult] = []

    # Step 1: 配置文件与环境变量（只报告存在性，不泄露内容）。
    env_exists = (REPO_ROOT / ".env").exists()
    results.append(
        CheckResult(
            "配置文件",
            OK if env_exists else WARN,
            f"{REPO_ROOT / 'config' / 'settings.yaml'} 已加载；"
            + (".env 存在" if env_exists else ".env 不存在（仅 .env.example；密钥需来自环境变量）"),
        )
    )

    # Step 2: 必需组件。
    results.append(_check_llm(settings))
    results.append(_check_embedding(settings))
    results.append(_check_splitter(settings))

    # Step 3: 可选组件（失败只 WARN）。
    results.append(_check_vision(settings))
    results.append(_check_reranker(settings))
    results.append(_check_evaluator(settings))

    # Step 4: 目录与模板。
    results.extend(_check_paths(settings))
    results.append(_check_prompts(settings))
    return results


def _print_results(results: list[CheckResult]) -> None:
    """打印结果表与结论。

    Args:
        results: 检查结果列表。

    Returns:
        None。

    Raises:
        无。
    """
    width = max(_display_width(result.name) for result in results)
    for result in results:
        print(f"{_icon(result.status)} {_pad(result.name, width)}  {result.detail}")

    failures = [result for result in results if result.status == FAIL]
    warnings = [result for result in results if result.status == WARN]
    placeholders = [result for result in results if "占位符" in result.detail]

    print("-" * 72)
    if failures:
        print(f"结论：❌ 有 {len(failures)} 项必须修复后才能摄取/查询。")
        print("提示：对照 CONFIGURATION.md 第 2/3 节补齐；密钥写入项目根 .env。")
    elif placeholders:
        print(f"结论：⚠️  配置结构完整，但 {len(placeholders)} 个密钥仍是占位符。")
        print("提示：离线测试可以跑；真实摄取/查询会 401。请把 .env 里的 sk-xxxx 换成真实密钥。")
    elif warnings:
        print(f"结论：✅ 必需组件就绪；{len(warnings)} 项可选能力未就绪（不影响核心链路）。")
    else:
        print("结论：✅ 全部就绪，可以开始摄取与查询。")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        Namespace（含 json 开关）。

    Raises:
        SystemExit: 参数非法时由 argparse 抛出（退出码 2）。
    """
    parser = argparse.ArgumentParser(
        description="检查 Modular RAG MCP Server 的配置是否完整（只构造组件，不发网络请求）"
    )
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """脚本入口：加载配置 → 逐项检查 → 打印结论。

    Args:
        argv: 参数列表；None 表示读取命令行。

    Returns:
        0 = 必需组件就绪；1 = 有 FAIL；2 = 配置文件无法加载。

    Raises:
        无。配置错误被翻译成退出码与可读信息。

    Example:
        >>> main([])  # doctest: +SKIP
        0
    """
    args = _parse_args(argv)

    # Step 1: 加载配置——失败时直接把 SettingsError 原文给用户（它已含字段全路径）。
    from src.core.settings import SettingsError, load_settings

    try:
        settings = load_settings()
    except (SettingsError, FileNotFoundError) as exc:
        print(f"[ERROR] 配置加载失败：{exc}", file=sys.stderr)
        print("提示：对照 CONFIGURATION.md 第 3 节检查 config/settings.yaml。", file=sys.stderr)
        return 2

    print("=" * 72)
    print("配置自检（只构造组件，不发网络请求，不打印密钥）")
    print("=" * 72)

    results = _run_checks(settings)
    _print_results(results)

    if args.json:
        print("\n--- JSON ---")
        print(
            json.dumps(
                [
                    {"name": result.name, "status": result.status, "detail": result.detail}
                    for result in results
                ],
                ensure_ascii=False,
                indent=2,
            )
        )

    # 退出码：FAIL 或"密钥仍是占位符"都算"还不能真正用"，如实返回 1。
    has_fail = any(result.status == FAIL for result in results)
    has_placeholder = any("占位符" in result.detail for result in results)
    return 1 if (has_fail or has_placeholder) else 0


if __name__ == "__main__":
    raise SystemExit(main())
