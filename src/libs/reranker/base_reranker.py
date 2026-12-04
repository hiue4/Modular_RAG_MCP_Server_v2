"""Reranker 抽象契约：精排后端必须实现的 ``rerank`` 语义 + 直通实现 ``NoneReranker``。

为什么存在这个模块
------------------
RRF 融合只解决"多路结果怎么合并"，不解决"语义相关性怎么排序"。精排层要把候选按
"与 query 的真实相关度"重新排序——这既可能是一个 Cross-Encoder 模型，也可能是一次
LLM 打分调用。两者的输入输出形态完全一致（``{id,text,score,metadata}`` 列表进、
带 ``rerank_score`` 的列表出），所以用抽象基类把这份契约钉死，CoreReranker 只依赖抽象。

``NoneReranker`` 与基类放在同一个文件，是因为它不是"另一个后端"，而是**契约的空实现**：
它证明"直通"也是合法的重排行为（原顺序浅拷贝），CoreReranker 在 ``enabled=False``
或后端初始化失败时都回退到它，从而让"关闭精排"与"精排降级"走同一条代码路径。

它在流水线中的位置
------------------
    RRFFusion → CoreReranker → BaseReranker.rerank → CrossEncoder / LLM / None
                                   ↑ 降级决策在这里，不在后端内部（规格 8.9 第 6 条）

设计原则：
- **无内部降级**：真正的后端失败必须抛自己的专用异常（``CrossEncoderRerankError`` /
  ``LLMRerankError``），是否回退由 CoreReranker 统一决策。后端自作主张返回原序，
  会让 Dashboard 上的 "used_fallback" 指标失真。
- **校验共享**：``validate_query`` / ``validate_candidates`` 放在基类，保证每个后端
  对"空 query / 非列表候选"的反应完全一致。
- **零副作用**：本模块不 import 任何模型库（sentence_transformers / openai），
  保证 ``NoneReranker`` 这条默认路径永远轻量可用。

注意事项：
- 候选字典的文本键兼容 ``text`` 与 ``content`` 两种（上游 Response 层两种都用过），
  由各后端在 ``_prepare_pairs`` / 提示词构造里自行兼容。
- 候选的 ``score`` 字段是上一阶段（融合）的分数，精排后端必须写**新键** ``rerank_score``，
  绝不能覆盖 ``score``——Dashboard 的"重排前后对比"依赖两个分数同时存在。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from src.observability.logger import get_logger

logger = get_logger("modular-rag.reranker")


class BaseReranker(ABC):
    """精排后端的抽象基类。

    职责：
        定义"给定 query 与候选列表，返回按语义相关度重排后的候选列表"的统一契约。

    设计原则：
        - 只抽象 ``rerank`` 一个方法：精排的唯一本质就是"重排"，其余（模型加载、
          提示词构造）都是实现细节。
        - 校验方法复用：入参不合法时所有后端抛同一类 ``ValueError``，便于上层统一处理。

    Attributes:
        无实例属性：各后端的模型/客户端由子类自行持有。

    Example:
        >>> class ReverseReranker(BaseReranker):
        ...     def rerank(self, query, candidates, trace=None, **kwargs):
        ...         self.validate_query(query)
        ...         self.validate_candidates(candidates)
        ...         return list(reversed(candidates))
        >>> ReverseReranker().rerank("q", [{"id": "a"}, {"id": "b"}])[0]["id"]
        'b'

    Note:
        返回列表允许**短于**输入（后端按 ``top_k`` 截断，或 LLM 只对部分候打分后丢弃未知项）；
        但不允许改变候选字典里除 ``rerank_score`` 以外的字段语义。
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """按语义相关度重排候选。

        Args:
            query: 用户查询文本（非空）。
            candidates: 候选列表，每项形如
                ``{"id": str, "text": str, "score": float, "metadata": dict}``；
                文本键允许是 ``text`` 或 ``content``。
            trace: 可选 ``TraceContext``；本层不埋点（``rerank`` 阶段由 CoreReranker 记录）。
            **kwargs: 后端私有参数，约定 ``top_k`` 表示"重排后保留条数"。

        Returns:
            重排后的候选列表：浅拷贝原字典 + 新键 ``rerank_score``（float），
            按 ``rerank_score`` 降序。

        Raises:
            ValueError: ``query`` 为空或 ``candidates`` 不是列表时。
            NotImplementedError: 后端未实现时。

        Note:
            后端**不做内部降级**：模型/接口失败一律抛专用异常，让 CoreReranker 决定回退。
        """
        # 抽象方法显式抛错，避免子类漏实现时静默返回空列表（会被误读为"没有相关结果"）。
        raise NotImplementedError

    def validate_query(self, query: Any) -> None:
        """校验查询文本非空。

        Args:
            query: 待校验的查询。

        Returns:
            None（校验通过即返回）。

        Raises:
            ValueError: ``query`` 不是字符串、或 strip 后为空时。

        Note:
            这里只做"非空"检查，不限制长度：过长的 query 由后端（模型窗口/提示词预算）
            自己决定如何处理，基类不做越权假设。
        """
        # 非 str 的 query（None / list）会在下游模型调用处变成难以定位的类型错误，提前拦住。
        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {type(query).__name__}")
        # 空白 query 没有可排序的语义，直接报错比让模型打出一堆随机分更可读。
        if not query.strip():
            raise ValueError("query must be a non-empty string")

    def validate_candidates(self, candidates: Any) -> None:
        """校验候选列表的基本形态（列表 + 每项是 mapping）。

        Args:
            candidates: 待校验的候选列表。

        Returns:
            None（校验通过即返回）。

        Raises:
            ValueError: ``candidates`` 不是列表，或任意一项不是 mapping 时。

        Note:
            这里**刻意不要求**候选必须带 ``text``/``id``：
            - ``NoneReranker`` 的语义是"原样直通"，上游偶尔会传只带 id/score 的轻量候选；
            - LLM 后端对无 id 候选用 ``passage_{i}`` 兜底（规格 8.6）。
            把"文本必须存在"的检查下放到真正需要文本的后端，契约更宽容。
        """
        # 先卡容器类型：str/None 都是常见笔误，直接给出准确类型名。
        if not isinstance(candidates, list):
            raise ValueError(
                f"candidates must be a list, got {type(candidates).__name__}"
            )
        # 逐项检查 mapping——后续所有后端都按 dict 语义读取字段。
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, Mapping):
                raise ValueError(
                    f"candidates[{index}] must be a mapping, "
                    f"got {type(candidate).__name__}"
                )


class NoneReranker(BaseReranker):
    """直通重排器：校验后原序浅拷贝返回（关闭精排 / 降级时的实现）。

    职责：
        让"不做精排"成为一种**合法的后端**，从而让调用方不必写
        ``if reranker is None: ...`` 的分支。

    设计原则：
        - 零依赖：不 import 模型库、不发网络请求，永远可用。
        - 零改写：除了返回一个新列表，候选字典本身完全不动（连 ``rerank_score`` 都不加）。

    Attributes:
        无实例属性。

    Example:
        >>> reranker = NoneReranker()
        >>> items = [{"id": "a", "score": 0.9}, {"id": "b", "score": 0.5}]
        >>> [item["id"] for item in reranker.rerank("q", items)]
        ['a', 'b']

    Note:
        返回 ``list(candidates)``（浅拷贝容器）而不是 ``candidates`` 本身：
        上层经常会 ``results.sort()`` 或者追加字段，共享同一个 list 会反向污染调用方的数据。
    """

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """校验后原序直通返回候选列表。

        Args:
            query: 用户查询文本（非空）。
            candidates: 候选列表（允许为空列表）。
            trace: 可选 ``TraceContext``；本实现不使用，仅保持接口一致。
            **kwargs: 忽略（接受 ``top_k`` 等参数但不截断——截断由 CoreReranker 负责）。

        Returns:
            ``list(candidates)``：新列表、同一批候选对象、原顺序。

        Raises:
            ValueError: ``query`` 为空或 ``candidates`` 不是列表时。
        """
        # Step 1: 与其它后端共用同一套校验，保证"错误类型/时机"在所有 provider 上一致。
        self.validate_query(query)
        self.validate_candidates(candidates)

        # Step 2: 浅拷贝容器后直通。空列表在这里也返回空列表，不需要额外分支。
        return list(candidates)
