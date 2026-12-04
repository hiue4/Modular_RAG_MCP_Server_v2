"""Ragas 0.4.x 导入兼容 shim：修补被上游移除的 ``langchain_community`` VertexAI 模块。

为什么存在这个模块
------------------
Ragas 0.4.x 的 ``ragas.llms.base``（以及若干集成模块）在**模块导入期**会无条件执行：

    from langchain_community.chat_models.vertexai import ChatVertexAI

而 ``langchain-community`` 0.4.x（配合 langchain 1.x 的发布线）已经把
``langchain_community.chat_models.vertexai`` 整个删除了（上游 issue #2741）。于是出现一个
非常反直觉的现象：用户明明装好了 ``ragas``，甚至能 ``pip show ragas``，但 ``import ragas``
直接抛 ``ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'``。
报错信息里既没有 "ragas" 也没有 "vertex"，排查成本极高——这正是本 shim 存在的唯一目的。

本模块在 ``ragas`` 之前被调用（见 ``ragas_evaluator._import_ragas``），把缺失的子模块
临时注册进 ``sys.modules``，让 ragas 的沉默导入图重新变得可用。它**不修改**磁盘上的
任何第三方包，**不 monkey-patch** 已导入模块的行为，只补一个"占位子模块"。

设计原则：
- **幂等**：``ensure_ragas_importable()`` 可以被任意次数调用；第一次之后只做一次字典判断。
- **真实优先**：如果环境里装了 ``langchain-google-vertexai``，替身模块重导出**真实**
  ``ChatVertexAI`` / ``VertexAI`` 类，用户真的用 Vertex 模型时行为不变。
- **惰性失败**：没装 Vertex 集成时使用占位类；只在**真正实例化** Vertex 模型的那一刻抛
  "安装 optional extra" 的 ImportError，绝不在 import 图里提前炸掉整个 ragas。
- **可诊断**：``ragas_import_error_message()`` 把真实原因、诊断命令、修复路径写清楚，
  而不是笼统地告诉用户"没装 ragas"。

注意事项：
- **版本差异**：ragas 0.4.0–0.4.3 在 ``ragas.llms.base`` 里是**无条件**导入；本项目实测
  的 0.4.4 已把这两个导入包进 ``try/except``，因此 0.4.4 上不加 shim 也能
  ``import ragas``。本模块仍然保留并默认执行，原因有二：① 兼容仍锁在 0.4.0–0.4.3 的
  环境；② 让"同一份代码在任何 0.4.x 上都能 import"成为确定行为，而不是碰运气。
  幂等设计保证 0.4.4 上多装一个替身模块也不会改变 ragas 的行为。
- shim 只负责 ``langchain_community.chat_models.vertexai`` 这一个已知断点。若 ``ragas``
  因其它依赖缺失而导入失败，``_import_ragas`` 仍会抛出带原始 traceback 的 ImportError。
- 注册 ``sys.modules`` 之后，在**同一进程**内即使用户随后安装 ``langchain-google-vertexai``，
  Python 也不会重新探测真实模块；这是 import 缓存的标准语义，重启进程即可恢复。
- 本模块刻意只依赖标准库，保证在"ragas 都装不起来"的现场也能被 import 并给出诊断。
"""

from __future__ import annotations

import importlib
import sys
import threading
from types import ModuleType
from typing import Any

# 已知断点：ragas 0.4.x 无条件导入的子模块名。
_VERTEXAI_MODULE = "langchain_community.chat_models.vertexai"
# 它的父包：注册子模块前必须先让父包可导入，否则 ``import a.b.c`` 仍然失败。
_VERTEXAI_PARENT = "langchain_community.chat_models"
# Vertex 的真实实现所在的独立可选包（langchain 0.4 之后从 community 迁出）。
_GOOGLE_VERTEXAI_PACKAGE = "langchain_google_vertexai"

# 安装提示：既用于占位类实例化时的 ImportError，也用于最终诊断信息。
_VERTEXAI_INSTALL_HINT = (
    "VertexAI integration is not installed. "
    "Install the optional extra with `uv add langchain-google-vertexai` "
    "(or `pip install langchain-google-vertexai`) if you actually need Gemini/Vertex models. "
    "Ragas itself does not require it for OpenAI-compatible backends."
)

# ensure_ragas_importable() 的幂等状态：True 表示"已经确保过"，后续调用直接返回。
_ENSURED: bool = False
# 替身来源：``real`` / ``langchain_google_vertexai`` / ``placeholder``，仅用于诊断。
_SHIM_SOURCE: str = "real"
# 串行化首次安装，避免并发线程同时往 sys.modules 里写两套占位类。
_SHIM_LOCK = threading.Lock()


def _load_real_vertexai_classes() -> tuple[Any | None, Any | None]:
    """尝试从 ``langchain-google-vertexai`` 取出真实 Vertex 类。

    Args:
        无。

    Returns:
        ``(ChatVertexAI, VertexAI)`` 二元组；未安装或包内缺类时对应位置为 None。

    Raises:
        无。任何 ImportError / AttributeError 都视为"不可用"，由调用方回退到占位类。

    Note:
        这里不用 ``find_spec``：某些环境会安装一个损坏的整包（依赖缺失），
        ``find_spec`` 成功但 ``import`` 失败，直接 try-import 才能反映真实可用性。
    """
    try:
        module = importlib.import_module(_GOOGLE_VERTEXAI_PACKAGE)
    except ImportError:
        # 没装可选包是最常见路径：静默回退到占位实现。
        return None, None
    # 不同小版本导出的类名略有差异，缺类同样按不可用处理。
    return getattr(module, "ChatVertexAI", None), getattr(module, "VertexAI", None)


def _make_placeholder_init(class_name: str) -> Any:
    """为占位类生成统一的构造器：一旦被实例化就抛出可操作的 ImportError。

    Args:
        class_name: 占位类名（仅用于拼错误信息，如 ``"ChatVertexAI"``）。

    Returns:
        一个签名为 ``(self, *args, **kwargs)`` 的可调用对象，供 ``type()`` 挂到
        ``__init__`` 槽位。

    Raises:
        无。函数只在**被调用**时抛 ImportError。

    Note:
        把失败点从 import 期推迟到实例化期是关键：ragas 的导入图只需要类对象存在，
        完全不会实例化 Vertex 模型；这样 OpenAI/DeepSeek 用户零感知。
    """

    def _placeholder_init(self: Any, *args: Any, **kwargs: Any) -> None:
        """占位类的构造器：拒绝实例化并给出安装指引。

        Args:
            *args: 任意位置参数（仅为保持与真实类相同的调用形式）。
            **kwargs: 任意关键字参数（同上）。

        Returns:
            无（本函数永远不返回）。

        Raises:
            ImportError: 永远抛出，信息包含类名与安装命令。
        """
        raise ImportError(
            f"{class_name} is unavailable via the ragas compatibility shim. "
            f"{_VERTEXAI_INSTALL_HINT}"
        )

    return _placeholder_init


def _build_shim_module(chat_vertex_cls: Any | None, vertex_cls: Any | None) -> ModuleType:
    """构造并填充替身 ``langchain_community.chat_models.vertexai`` 模块。

    Args:
        chat_vertex_cls: 真实 ``ChatVertexAI`` 类；None 表示用占位类。
        vertex_cls: 真实 ``VertexAI`` 类；None 表示用占位类。

    Returns:
        已填充 ``ChatVertexAI`` / ``VertexAI`` 的 ``ModuleType``（尚未注册到 sys.modules）。

    Raises:
        无。纯内存对象构造。

    Note:
        真实的 ``langchain_community.chat_models.vertexai`` 除两个类外没有 ragas 依赖的
        其它符号；只补这两个名字即可满足 ragas 的导入需求。
    """
    module = ModuleType(_VERTEXAI_MODULE)
    module.__doc__ = (
        "Ragas compatibility shim for the removed langchain_community VertexAI module. "
        "See src/observability/evaluation/_ragas_compat.py for the full rationale."
    )
    # 选择真实类还是占位类：只要有一个真实类，就说明可选包可用。
    module.ChatVertexAI = (  # type: ignore[attr-defined]
        chat_vertex_cls
        if chat_vertex_cls is not None
        else type(
            "ChatVertexAI",
            (),
            {
                "__init__": _make_placeholder_init("ChatVertexAI"),
                "__module__": _VERTEXAI_MODULE,
            },
        )
    )
    module.VertexAI = (  # type: ignore[attr-defined]
        vertex_cls
        if vertex_cls is not None
        else type(
            "VertexAI",
            (),
            {
                "__init__": _make_placeholder_init("VertexAI"),
                "__module__": _VERTEXAI_MODULE,
            },
        )
    )
    module.__all__ = ["ChatVertexAI", "VertexAI"]  # type: ignore[attr-defined]
    # 打上标记，方便测试与排障时判断当前进程是否用了 shim、为什么用。
    module.__ragas_compat_shim__ = True  # type: ignore[attr-defined]
    module.__ragas_compat_source__ = (  # type: ignore[attr-defined]
        _GOOGLE_VERTEXAI_PACKAGE if chat_vertex_cls is not None or vertex_cls is not None else "placeholder"
    )
    return module


def ensure_ragas_importable() -> bool:
    """确保 ``langchain_community.chat_models.vertexai`` 可导入（必要时安装 shim）。

    Args:
        无。

    Returns:
        True 表示该子模块（真实或替身）已经可用；False 表示父包
        ``langchain_community.chat_models`` 本身都不存在，无法注册子模块。

    Raises:
        无。所有导入失败都被内部消化；真正的 ragas 导入错误由调用方统一报告。

    Note:
        幂等：首次调用之后只做一次布尔判断。线程安全：安装过程由 ``_SHIM_LOCK`` 串行化。
        本函数**不会**主动 import ragas，避免在错误的时机触发 ragas 的其它重依赖。
    """
    global _ENSURED, _SHIM_SOURCE

    # Step 1: 快路径——已经确保过且 sys.modules 条目仍在就不碰任何 import（幂等的核心）。
    # 额外检查 sys.modules：测试可能用 monkeypatch 清掉该条目来模拟"未安装"，此时应重装。
    if _ENSURED and _VERTEXAI_MODULE in sys.modules:
        return True

    with _SHIM_LOCK:
        # Step 2: 双重检查——并发线程可能在上面的锁等待期间已经完成安装。
        if _ENSURED and _VERTEXAI_MODULE in sys.modules:
            return True

        # Step 3: 真实模块能导入就什么都不做（旧版 langchain-community 属于这一支）。
        try:
            importlib.import_module(_VERTEXAI_MODULE)
        except ImportError:
            # 只有 "模块不存在" 才需要修补；这里分支留给下面统一处理。
            pass
        else:
            _SHIM_SOURCE = "real"
            _ENSURED = True
            return True

        # Step 4: 父包不存在时无法注册子模块；交给调用方报告 ragas 的真实导入错误。
        try:
            parent_module = importlib.import_module(_VERTEXAI_PARENT)
        except ImportError:
            return False

        # Step 5: 优先重导出 langchain-google-vertexai 的真实类；缺失则用惰性占位类。
        real_chat, real_vertex = _load_real_vertexai_classes()
        shim = _build_shim_module(real_chat, real_vertex)

        # Step 6: 注册进 sys.modules——这是让 ``from ... import ChatVertexAI`` 生效的关键。
        sys.modules[_VERTEXAI_MODULE] = shim

        # Step 7: 同时挂到父包属性上，兼容 ``import parent; parent.vertexai`` 的访问方式。
        setattr(parent_module, "vertexai", shim)

        # Step 8: 记录来源并标记完成；后续调用走快路径。
        _SHIM_SOURCE = str(getattr(shim, "__ragas_compat_source__", "placeholder"))
        _ENSURED = True
        return True


def ragas_import_error_message(exc: BaseException) -> str:
    """把底层 ragas 导入异常翻译成可操作的多行诊断信息。

    Args:
        exc: ``import ragas`` 失败时捕获到的原始异常。

    Returns:
        多行字符串：原始异常、已知原因、逐步诊断命令、三条修复路径。调用方应把它作为
        ``ImportError`` 的 message，并用 ``raise ... from exc`` 保留原始 traceback。

    Raises:
        无。纯字符串拼装，不访问网络/文件系统。

    Note:
        信息里刻意同时给出 ``langchain-community<0.4`` 与 ``langchain-google-vertexai``
        两条互斥的修复路线：不同团队对"锁旧栈"还是"上可选包"有不同偏好，诊断信息不应替
        用户做决定，但必须让他知道两条路都存在。
    """
    return (
        f"Failed to import ragas ({type(exc).__name__}: {exc}).\n"
        "\n"
        "Most likely cause\n"
        "-----------------\n"
        "ragas 0.4.0-0.4.3 imports `langchain_community.chat_models.vertexai` unconditionally,\n"
        "but langchain-community 0.4.x removed that module (upstream issue #2741). ragas 0.4.4+\n"
        "guards the import, so on newer ragas this failure more likely means another dependency\n"
        "is missing or the ragas version is incompatible with the installed langchain stack.\n"
        "The built-in `_ragas_compat.ensure_ragas_importable()` shim already ran before this\n"
        "error was raised.\n"
        "\n"
        "Diagnose\n"
        "--------\n"
        '  1. uv run python -c "import ragas"\n'
        '  2. uv run python -c "import langchain_community.chat_models.vertexai"\n'
        '  3. uv run python -c "import sys; print(sys.version); import ragas; print(ragas.__version__)"\n'
        "\n"
        "Fix (choose one)\n"
        "----------------\n"
        "  a. Install the Vertex optional extra so the shim can re-export the real classes:\n"
        "       uv add langchain-google-vertexai\n"
        "  b. Or pin the older community line that still ships the module:\n"
        '       uv add "langchain-community<0.4"\n'
        "  c. Or align ragas with your langchain stack (ragas 0.4.4+ guards the optional import):\n"
        "       uv add \"ragas>=0.4.4\""
    )
