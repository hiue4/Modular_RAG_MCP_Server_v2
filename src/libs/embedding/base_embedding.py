"""Embedding 抽象层：BaseEmbedding 基类、共享校验与已知模型维度表。

为什么存在这个模块
------------------
稠密检索的质量几乎完全由 embedding 决定，而"用哪个 embedding"必须能按部署环境切换：
云端用 OpenAI 系、企业内 Azure、离线用 Ollama。三条链路的请求形态、维度来源各不相同，
但业务层（DenseEncoder / DenseRetriever）只应该看到"文本列表进、向量列表出"这一个契约。

它在流水线中的位置
-----------------
    DenseEncoder（摄取）：chunks → embed(texts) → List[List[float]] → VectorUpserter
    DenseRetriever（查询）：query  → embed([query]) → [0] → VectorStore.query

设计原则：
- **长度不变量**：``embed`` 返回的外层长度必须等于入参长度，顺序严格对齐；任何实现违反
  这条不变量都应立刻报错，而不是让下游"少一个 chunk 的向量"这种静默数据损坏发生。
- **维度可查询**：``get_dimension()`` 供 Chroma collection 初始化与批处理校验使用；
  未知维度允许返回 None（例如自定义网关模型），由调用方决定是否接受。
- **重依赖延迟导入**：openai SDK 在方法内部导入，导入本模块不会拉起第三方 HTTP 栈。
- **settings 可为 None**：基类不解释配置，测试可直接子类化。

注意事项：
- ``get_dimension()`` 在基类**故意**抛 ``NotImplementedError``（规格 8.2）：维度是硬约束，
  忘记覆写必须在第一次调用时炸掉，而不是返回一个"看起来合理"的默认值掩盖问题。
- 已知模型维度表放在这里而不是各实现内部：OpenAI 与 Azure 两个实现都要用，
  且 Azure 需要"最长优先子串匹配"，共享一份表可以避免两边维度认知漂移。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.core.settings import Settings

# 已知模型的输出维度（精确名 → 维度）。
# OpenAIEmbedding 按模型名精确查表兜底；AzureEmbedding 按 deployment 名做最长优先子串匹配
# （deployment 常带环境前后缀，如 "my-text-embedding-3-large-prod"）。
KNOWN_MODEL_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class BaseEmbedding(ABC):
    """Embedding 抽象基类：定义 ``embed`` 契约、文本校验与维度查询。

    职责：
        让 DenseEncoder / DenseRetriever 只依赖本类，换 embedding 服务时零改码；
        并提供"文本列表合法性"的唯一校验规则。

    设计原则：
        - 抽象方法只有 ``embed``；``get_dimension`` 故意不设 abstractmethod，
          而是在基类抛 ``NotImplementedError``——这样"忘记覆写"在调用时立即失败，
          同时允许只读 ``embed`` 的测试子类存在。
        - ``__init__`` 允许 settings=None 且不抛异常（便于测试子类化）。
        - 校验前置：空列表/空文本在发请求前拦截，避免把无效批次送到计费接口。

    Attributes:
        settings: 可选 ``Settings``；基类只保存引用，字段解析由子类负责。

    Example:
        >>> class HashEmbedding(BaseEmbedding):
        ...     def embed(self, texts, trace=None, **kwargs):
        ...         self.validate_texts(texts)
        ...         return [[float(len(text))] for text in texts]
        ...     def get_dimension(self):
        ...         return 1
        >>> HashEmbedding().embed(["a", "bb"])
        [[1.0], [2.0]]

    Note:
        子类必须在 ``__init__`` 里完成密钥解析并在缺 Key 时抛 ``ValueError``，
        工厂据此把初始化失败包装成 ``RuntimeError``（与 LLM 工厂同一约定）。
    """

    def __init__(self, settings: Settings | None = None, **kwargs: Any) -> None:
        """初始化基类状态（不读取配置、不发网络请求）。

        Args:
            settings: 可选配置对象；None 表示子类完全依赖显式参数与环境变量。
            **kwargs: 预留扩展参数，基类忽略。

        Returns:
            None。

        Raises:
            无。基类不校验配置，保证测试可以无配置子类化。

        Note:
            这里不设置 logger：Embedding 的失败都由异常向上传递，实现类需要日志时
            自行 ``get_logger``，避免基类强加一个未被使用的属性。
        """
        # Step 1: 只保存配置引用；字段语义（provider/model/dimensions）由子类解释。
        self.settings: Settings | None = settings

    @abstractmethod
    def embed(
        self, texts: list[str], trace: Any = None, **kwargs: Any
    ) -> list[list[float]]:
        """把一批文本编码成向量（抽象方法）。

        Args:
            texts: 非空文本列表，每个元素必须是非空白字符串。
            trace: 可选 ``TraceContext``；仅保留接口（埋点由调用方做）。
            **kwargs: 单次覆盖项（各实现自行解释，例如批大小）。

        Returns:
            向量列表，**外层长度必须等于 ``len(texts)`` 且顺序一致**；
            每个向量是 float 列表。

        Raises:
            ValueError: ``texts`` 不合规时。
            RuntimeError: 各实现的请求失败 / 响应结构异常（Provider 未定义专属异常时）。

        Note:
            长度不变量是本契约的核心：DenseEncoder 直接把返回向量按索引与 chunk 对齐，
            少一条就会把后续所有 chunk 的向量错位。
        """

    def get_dimension(self) -> int | None:
        """返回该实现输出向量的维度（子类必须覆写）。

        Args:
            无。

        Returns:
            向量维度；无法确定时返回 None（由调用方决定是否接受）。

        Raises:
            NotImplementedError: 基类未实现时——这是刻意的"忘记覆写"报警。

        Note:
            规格 8.2 要求基类直接抛 ``NotImplementedError``：维度错了会让 Chroma 在
            查询期报维度不匹配，错误现场离根因很远，因此必须在调用处就失败。
        """
        # Step 1: 不提供任何默认值——猜一个维度只会把问题推迟到更难排查的地方。
        raise NotImplementedError(
            f"{type(self).__name__} must override get_dimension() to report its "
            "embedding dimension."
        )

    @staticmethod
    def validate_texts(texts: list[str]) -> None:
        """校验待编码文本列表。

        Args:
            texts: 待编码的文本列表。

        Returns:
            None（校验通过即静默返回）。

        Raises:
            ValueError: 不是非空 list、元素不是 str、或元素为空白字符串时。

        Note:
            只校验"能不能编码"，不校验长度上限：不同模型上限差异很大，属于调用方/服务端职责。
            错误信息带下标，批量场景下能直接定位到坏样本。
        """
        # Step 1: 空列表没有可编码内容——提前失败，避免发出空请求。
        if not isinstance(texts, list) or not texts:
            raise ValueError("texts must be a non-empty list of strings")

        # Step 2: 逐条检查类型与内容；空串会让多数服务返回 400 或全零向量，必须拦下。
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(
                    f"texts[{index}] must be a str, got {type(text).__name__}"
                )
            if not text.strip():
                raise ValueError(f"texts[{index}] must be a non-blank string")
