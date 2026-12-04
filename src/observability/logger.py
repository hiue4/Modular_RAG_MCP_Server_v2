"""日志基建：stderr 人读日志、可选 JSON 单行日志、trace 专用 JSONL logger 与直写函数。

为什么存在这个模块
------------------
三个方面同时压在日志上：

1. **MCP Server 的 stdio 约束**：stdout 是 JSON-RPC 专线，任何一条 ``print`` 或默认
   ``StreamHandler``（默认写 stderr，但被测/被重定向时可能指向 stdout）都会污染协议流。
   因此全项目日志统一走 :func:`get_logger`，它把 handler 的 stream 固定为 ``sys.stderr``。
2. **结构化排障**：``JSONFormatter`` 输出单行 JSON，便于 ``jq`` / 日志采集直接解析，
   同时保留额外字段（``trace_id``、``stage`` 等）。
3. **trace 与日志分离**：trace 是业务数据（Dashboard 消费），日志是运维信息。二者格式、
   生命周期、失败语义都不同，因此 trace 有自己的文件、自己的 logger 与直写函数。

它在流水线中的位置
------------------
    所有模块 ──get_logger()──> stderr（人读 / JSON）
    TraceCollector ──> logs/traces.jsonl（业务数据，一行一 trace）

设计原则：
- 幂等：重复调用 ``get_logger`` / ``get_trace_logger`` 不会重复挂 handler。
- 不劫持第三方：只把 ``httpx`` 压到 WARNING（其 INFO 日志会打印完整请求 URL，含端点信息）。
- 可测试：``write_trace`` 绕过 logging 框架直接写文件，测试可以直接断言文件内容。

注意事项：
- ``logging.basicConfig`` 只在 root 尚无 handler 时调用，避免覆盖调用方（或测试框架）
  已经配置好的 handler。
- ``JSONFormatter`` 遇到不可序列化的额外字段时用 ``str()`` 兜底，绝不让日志本身抛异常。
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path

# 默认 trace 文件路径（相对路径，写盘前经 resolve_path 解析）。
DEFAULT_TRACES_PATH = "logs/traces.jsonl"

# logging.LogRecord 自带的属性集合。格式化时要排除它们，只保留调用方通过
# `logger.info("msg", extra={"key": value})` 附加的业务字段。
_INTERNAL_ATTRS = frozenset(
    {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "taskName", "message", "asctime",
    }
)

# 全项目统一的日志格式：时间 / 级别 / logger 名 / 消息。
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


class JSONFormatter(logging.Formatter):
    """把日志记录格式化为单行 JSON。

    输出结构::

        {"timestamp": "UTC ISO-8601", "level": "INFO", "logger": "modular-rag.x",
         "message": "...", ...额外字段}

    设计原则：
    - **单行**：多行 JSON 会破坏"一行一条"的采集约定。
    - **健壮**：附加字段不可 JSON 化时退化为 ``str()``；``exc_info`` 存在时输出
      ``exception`` 全栈字符串。

    Example:
        >>> import logging
        >>> record = logging.LogRecord("demo", logging.INFO, __file__, 1, "hi %s", ("there",), None)
        >>> json.loads(JSONFormatter().format(record))["message"]
        'hi there'
    """

    def format(self, record: logging.LogRecord) -> str:
        """格式化一条日志记录。

        Args:
            record: logging 传入的记录对象。

        Returns:
            单行 JSON 字符串（不含换行符）。

        Raises:
            无。任何字段序列化失败都被降级处理，日志格式化本身不会抛异常。

        Note:
            ``record.getMessage()`` 已经完成 ``%s`` 占位替换，因此 ``args`` 不必输出。
        """
        # Step 1: 基础四字段——时间统一 UTC ISO，便于跨机器比对。
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Step 2: 合并调用方附加的业务字段（extra={...}），跳过内部属性与下划线私有键。
        for key, value in record.__dict__.items():
            if key in _INTERNAL_ATTRS or key.startswith("_"):
                continue
            # 先试 json.dumps：不能序列化的对象（Path / 自定义类）退化成字符串。
            try:
                json.dumps(value)
                payload[key] = value
            except (TypeError, ValueError):
                payload[key] = str(value)

        # Step 3: 异常堆栈单独放一个字段，避免把多行内容塞进 message 破坏单行格式。
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        # Step 4: default=str 作为最后一道保险（如 set / datetime 混进 extra）。
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_logger(name: str = "modular-rag", log_level: str | None = None) -> logging.Logger:
    """获取项目统一 logger（handler 固定写 stderr）。

    Args:
        name: logger 名；子模块建议用 ``"modular-rag.<module>"`` 形式以形成层级。
        log_level: 级别字符串（``"DEBUG"`` 等）；None 表示不改 root 级别。

    Returns:
        配置好的 ``logging.Logger``。

    Raises:
        无。非法 level 字符串会被忽略（保持原级别），避免日志配置本身炸掉进程。

    Note:
        只在 root 没有任何 handler 时调用 ``basicConfig``：这样测试框架（pytest caplog）
        或 MCP Server 的 stderr 重定向逻辑不会被本函数覆盖。
    """
    root = logging.getLogger()

    # Step 1: root 无 handler 时才做一次性配置——幂等，且不覆盖调用方已有配置。
    if not root.handlers:
        logging.basicConfig(format=_LOG_FORMAT, stream=sys.stderr)

    # Step 2: 设置级别。非法值忽略而不是抛错：日志配置不应成为启动失败的原因。
    if log_level:
        try:
            level = getattr(logging, str(log_level).upper())
            root.setLevel(level)
        except AttributeError:
            pass

    # Step 3: httpx 的 INFO 日志会打印完整请求 URL（含端点与查询串），压到 WARNING。
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Step 4: 返回命名 logger；它默认 propagate 到 root，因此继承上面的 stderr handler。
    return logging.getLogger(name)


def get_trace_logger(
    traces_path: str | Path | None = None, *, name: str = "modular-rag.trace"
) -> logging.Logger:
    """获取写 trace JSONL 文件的专用 logger。

    Args:
        traces_path: trace 文件路径；None 表示 ``<repo>/logs/traces.jsonl``。
        name: logger 名，默认 ``"modular-rag.trace"``。

    Returns:
        挂有 ``FileHandler(append, utf-8) + JSONFormatter`` 的 logger。

    Raises:
        OSError: 目录创建失败时。

    Note:
        重复调用不会重复挂 handler（``if not logger.handlers``）；``propagate=False``
        保证 trace 不会同时打到控制台。
    """
    logger = logging.getLogger(name)

    # Step 1: 已经有 handler 时直接返回——避免每次调用都叠加一个 FileHandler（日志重复）。
    if logger.handlers:
        return logger

    # Step 2: 解析路径并确保目录存在（append 模式不建目录）。
    path = resolve_path(traces_path if traces_path is not None else DEFAULT_TRACES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Step 3: 文件 handler：append + utf-8（Windows 默认编码会破坏中文）。
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

    # Step 4: 不再向 root 传播：trace 是业务数据，不应混进 stderr 运维日志。
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def write_trace(
    trace_dict: dict[str, Any], traces_path: str | Path | None = None
) -> None:
    """把一条已序列化的 trace 直接追加到 JSONL 文件（不经 logging）。

    Args:
        trace_dict: ``TraceContext.to_dict()`` 的结果。
        traces_path: 目标文件；None 表示 ``<repo>/logs/traces.jsonl``。

    Returns:
        None。

    Raises:
        OSError: 写盘失败时**向上抛出**。

    Note:
        与 :meth:`TraceCollector.collect` 的区别是失败语义：本函数是给测试与显式工具用的
        "直写"，写失败应当被看见；而 TraceCollector 是业务旁路，写失败只记日志。
        两者输出的行格式必须完全一致（同一 ``json.dumps`` 参数）。
    """
    # Step 1: 解析路径 + 建目录。
    path = resolve_path(traces_path if traces_path is not None else DEFAULT_TRACES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Step 2: ensure_ascii=False 与 TraceCollector 保持一致，保证中文可读。
    line = json.dumps(trace_dict, ensure_ascii=False)

    # Step 3: 追加一行；与 collector 相同的最短持有时长策略。
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


# ---------------------------------------------------------------------------
# CLI 日志：按日期落盘的"运行档案" + 进度行
#
# 为什么单独一套：trace 是结构化业务数据（给 Dashboard），而运维需要的是"人读的
# 时间线"——哪个文件、哪个阶段、处理到第几张图、耗时多少。这类信息写进
# logs/YYYY-MM-DD/<工具名>.log，事后 `Get-Content` 就能回放整批摄取过程。
# ---------------------------------------------------------------------------

DEFAULT_LOG_DIR = "logs"

# 挂在 FileHandler 上的自定义标记：用于"同一路径只挂一次"的幂等判断。
_DAILY_FILE_ATTR = "_daily_log_file"


def daily_log_path(name: str, log_dir: str | Path = DEFAULT_LOG_DIR) -> Path:
    """返回"按日期分目录"的日志文件路径。

    Args:
        name: 日志文件名（不含扩展名），如 ``"ingest"``。
        log_dir: 日志根目录，默认 ``logs``（相对仓库根）。

    Returns:
        ``<repo>/logs/YYYY-MM-DD/<name>.log`` 的绝对路径。

    Raises:
        无。

    Example:
        >>> daily_log_path("ingest").name
        'ingest.log'

    Note:
        日期用**本地时区**：用户看日志时关心的是"我今天几点跑的"，不是 UTC。
        目录在调用方创建（本函数只算路径，不产生副作用）。
    """
    day = datetime.now().strftime("%Y-%m-%d")
    return resolve_path(Path(str(log_dir)) / day / f"{name}.log")


def configure_cli_logging(
    name: str,
    *,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    level: str = "INFO",
    console: bool = True,
) -> Path:
    """为命令行工具配置"stderr + 按日期落盘"的双通道日志。

    Args:
        name: 日志文件名（不含扩展名），如 ``"ingest"``。
        log_dir: 日志根目录，默认 ``logs``。
        level: 日志级别字符串，默认 INFO。
        console: 是否同时输出到 stderr（CLI 交互时保持可见；测试可关）。

    Returns:
        本次写入的日志文件绝对路径（供 CLI 打印"详细日志见 …"）。

    Raises:
        OSError: 日志目录创建失败或文件不可写时。

    Note:
        - handler 挂在 **root** 上：项目各模块用 ``get_logger(__name__)`` 命名
          （如 ``src.ingestion.pipeline``），只有 root 才能一网打尽。
        - **幂等**：同一路径不会重复挂 handler，重复调用不会让每行日志写两遍。
        - 与 MCP Server 无关：那里不调用本函数，stdout 纯净性不受影响。
    """
    # Step 1: 解析级别并设置 root（子 logger 继承级别；不调低会被 WARNING 过滤）。
    level_value = getattr(logging, str(level).upper(), logging.INFO)
    root = logging.getLogger()
    if root.level > level_value:
        root.setLevel(level_value)

    # Step 2: 控制台通道——已有非文件 StreamHandler 就复用，避免重复输出。
    if console and not any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in root.handlers
    ):
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(stream_handler)

    # Step 3: 计算今日文件路径并确保目录存在。
    path = daily_log_path(name, log_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Step 4: 幂等检查——同一路径已挂过就直接返回。
    for handler in root.handlers:
        if getattr(handler, _DAILY_FILE_ATTR, None) == str(path):
            return path

    # Step 5: 文件通道（append + utf-8），并打标记以便后续幂等判断。
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    setattr(file_handler, _DAILY_FILE_ATTR, str(path))
    root.addHandler(file_handler)
    return path


def progress_step(total: int, buckets: int = 10) -> int:
    """计算"每多少条打一行进度"的步长。

    Args:
        total: 总条数（图片数 / chunk 数）。
        buckets: 期望的进度行数上限，默认 10。

    Returns:
        正整数步长；总量很小时至少为 1（每个都打）。

    Raises:
        无。

    Example:
        >>> progress_step(97)
        9

    Note:
        "每 10% 一行"既能让用户看到进展，又不会把日志撑爆（500 个 chunk 只有 10 行）。
    """
    return max(1, int(total) // max(1, int(buckets)))


def log_progress(
    logger: logging.Logger,
    label: str,
    done: int,
    total: int,
    extra: str = "",
) -> None:
    r"""输出一行统一的进度日志。

    Args:
        logger: 目标 logger。
        label: 进度阶段名，如 ``"captioning"`` / ``"refining"``。
        done: 已完成条数。
        total: 总条数（<=0 时直接返回）。
        extra: 附加信息，如成功/失败计数或当前文件名。

    Returns:
        None。

    Raises:
        无。

    Note:
        格式固定为 ``[progress] label done/total (pct%) | extra``，方便事后
        ``Select-String "\[progress\]"`` 只看进度行。
    """
    total = int(total)
    if total <= 0:
        return
    done = min(max(int(done), 0), total)
    percent = int(done * 100 / total)
    suffix = f" | {extra}" if extra else ""
    logger.info("[progress] %s %d/%d (%d%%)%s", label, done, total, percent, suffix)
