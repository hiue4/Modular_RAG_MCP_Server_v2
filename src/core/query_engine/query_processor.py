"""查询预处理：把用户输入的自然语言查询解析为关键词 + 过滤条件。

为什么存在这个模块
------------------
QueryProcessor 是查询链路的第一站：它把"人话"翻译成两路检索器都能消费的
``ProcessedQuery``。稠密路需要尽量保留原始语义，稀疏路（BM25）需要干净的词项，
而 ``collection:papers`` 这类过滤语法必须从查询串里剥离，否则会被当成普通文本去
做语义匹配，既污染召回又无法生效。

它在流水线中的位置
------------------
    query 字符串
        └── QueryProcessor.process()
              ├── keywords  ──> SparseRetriever（BM25）
              ├── original_query ──> DenseRetriever（语义）
              └── filters   ──> VectorStore / HybridSearch 后置过滤
        └── ProcessedQuery ──> HybridSearch

设计原则：
- **分词单一来源**：词项切分完全委托 ``src/core/text_tokenizer.py``，与索引侧
  （SparseEncoder）使用同一函数与同一 ``min_term_length``，保证 BM25 能命中。
- **保留原始大小写**：查询侧 ``lowercase=False``，让 trace / CLI 展示用户实际输入的
  词形；真正的小写化发生在共享分词器内部由调用方决定，索引侧固定 True。
- **过滤语法与自然语言解耦**：``key:value`` 先抽取、再从查询串删除，两步都基于同一个
  正则，避免"抽取了但没删干净"导致关键词里混入 ``papers``。
- **可运行期增删停用词**：``add_stopwords`` / ``remove_stopwords`` 支持 Dashboard 或
  CLI 动态调整，不必重启进程。

注意事项：
- ``FILTER_PATTERN`` 使用 ``\\w``，因此中文键名（如 ``来源:x``）也会被识别为过滤器；
  这是规格明确要求的行为，方便未来扩展中文过滤键。
- 停用词比较**大小写不敏感**，但关键词本身保留原形；去重也按小写判定，先出现者胜出。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from src.core.text_tokenizer import DEFAULT_MIN_TERM_LENGTH, tokenize
from src.core.types import ProcessedQuery

# ---------------------------------------------------------------------------
# 中文停用词：疑问词 / 助词 / 介词连词 / 代词 / 副词 / 通用动词 / 量词 / 标点。
#
# BM25 的分值来自"词项在语料中的区分度"，像"的"、"是"、"如何"这类词几乎出现在每个
# chunk 里，保留它们只会让所有文档得分趋同。停用词表放在模块级而不是配置里，是为了
# 让默认行为开箱即用；需要定制时通过构造参数或 add_stopwords 覆盖。
# ---------------------------------------------------------------------------
CHINESE_STOPWORDS: set[str] = {
    # 疑问词
    "什么", "怎么", "怎样", "如何", "为什么", "为何", "哪些", "哪个", "哪里",
    "多少", "是否", "能否", "吗", "呢", "吧",
    # 助词
    "的", "地", "得", "了", "着", "过", "之",
    # 介词 / 连词
    "在", "于", "对", "对于", "关于", "和", "与", "及", "以及", "或", "或者",
    "而", "而且", "但", "但是", "因为", "所以", "如果", "虽然", "然后", "因此",
    "通过",
    # 代词
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那",
    # 副词
    "很", "非常", "更", "最", "都", "也", "还", "又", "再", "就", "才", "只",
    # 通用动词（"查一下"类查询里出现频率极高，但不携带检索信息）
    "是", "有", "做", "进行", "使用", "需要", "想要", "希望", "觉得", "认为",
    "知道", "了解", "看看", "查", "查找", "查询", "搜索", "找",
    # 查询客套话与虚词
    "一下", "请问", "请", "帮我",
    # 量词
    "个", "位", "条", "件", "次", "种",
    # 中文标点（共享分词器通常会先丢弃标点，这里保留作为第二道保险）
    "，", "。", "？", "！", "、",
}

# ---------------------------------------------------------------------------
# 英文停用词：冠词 / 介词 / 连词 / 代词 / 助动词 / 疑问词。
#
# 英文停用词统一小写存储；``_filter_keywords`` 会用 ``token.lower()`` 比较，
# 因此查询里出现 "The" 也能被正确过滤。
# ---------------------------------------------------------------------------
ENGLISH_STOPWORDS: set[str] = {
    # 冠词
    "a", "an", "the",
    # 介词 / 连词
    "and", "or", "but", "if", "then", "else", "when", "where", "while", "of",
    "in", "on", "at", "to", "for", "with", "without", "by", "from", "about",
    "into", "over", "under", "between", "among", "through", "during", "before",
    "after",
    # 疑问词
    "what", "which", "who", "whom", "whose", "why", "how",
    # be / do / have 及其变体
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "done",
    "have", "has", "had", "having",
    # 情态动词 / 助动词
    "will", "would", "should", "can", "could", "may", "might", "must", "don't",
    # 代词
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "him", "his",
    "she", "her", "it",
    # 指示代词
    "this", "that", "these", "those", "its",
    # 常见副词 / 限定词
    "not", "only", "very", "just", "also",
    # 查询里常见但无检索价值的动词
    "please", "use", "used", "using",
}

# 默认停用词是两张表的并集；模块级常量视为"不可变默认值"，实例化时再拷贝成可变 set，
# 避免某个 QueryProcessor 的增删污染全局默认值。
DEFAULT_STOPWORDS: set[str] = CHINESE_STOPWORDS | ENGLISH_STOPWORDS

# 过滤语法：``key:value``，value 一直延伸到下一个空白。键名允许中文（\w 覆盖 CJK），
# 这是规格指定的正则，不要在别处再写一份不同的版本。
FILTER_PATTERN = re.compile(r"(\w+):([^\s]+)")

# 过滤键归一化映射：把用户可能写的简写统一成下游认识的规范键名。
# 下游 HybridSearch 的 collection 精确匹配、doc_type 精确匹配、source_path 子串匹配
# 都依赖这里的键名；新增别名时只改这一张表即可。
_FILTER_KEY_ALIASES: dict[str, str] = {
    "collection": "collection",
    "col": "collection",
    "c": "collection",
    "type": "doc_type",
    "doc_type": "doc_type",
    "t": "doc_type",
    "source": "source_path",
    "src": "source_path",
    "s": "source_path",
    "tag": "tags",
    "tags": "tags",
}

# 需要拆成列表的过滤键：``tag:a,b`` 的语义是两个标签，而不是一个名为 "a,b" 的标签。
_LIST_FILTER_KEYS = frozenset({"tags"})


@dataclass
class QueryProcessorConfig:
    """QueryProcessor 的运行参数。

    Attributes:
        stopwords: 停用词集合（小写比较）；默认是 :data:`DEFAULT_STOPWORDS` 的拷贝，
            因此每个实例都可以独立增删而不影响全局。
        min_keyword_length: 关键词最小长度（按字符数）；默认 1 表示不额外过滤。
            注意共享分词器已经用 ``DEFAULT_MIN_TERM_LENGTH`` 过滤了过短的 ASCII 词。
        max_keywords: 关键词数量上限，按原文出现顺序截断；默认 20。
        enable_filter_parsing: 是否解析 ``key:value`` 过滤语法；False 时整串都当查询文本。

    Raises:
        ValueError: ``min_keyword_length`` 或 ``max_keywords`` 不是正整数时。

    Example:
        >>> config = QueryProcessorConfig(max_keywords=5)
        >>> config.enable_filter_parsing
        True
    """

    stopwords: set[str] = field(default_factory=lambda: set(DEFAULT_STOPWORDS))
    min_keyword_length: int = 1
    max_keywords: int = 20
    enable_filter_parsing: bool = True

    def __post_init__(self) -> None:
        """校验数值参数，避免负长度/零上限导致"永远返回空关键词"的静默故障。

        Args:
            无。

        Returns:
            None。

        Raises:
            ValueError: ``min_keyword_length < 1`` 或 ``max_keywords < 1`` 时。

        Note:
            ``stopwords`` 允许为空集合——调用方可能想关闭停用词过滤。
        """
        # 关键词至少 1 个字符；0 或负数会让所有 token 都无法通过长度检查。
        if not isinstance(self.min_keyword_length, int) or self.min_keyword_length < 1:
            raise ValueError("min_keyword_length must be a positive integer")
        # 上限至少 1；0 会让 process() 永远产出空关键词，BM25 路直接失效。
        if not isinstance(self.max_keywords, int) or self.max_keywords < 1:
            raise ValueError("max_keywords must be a positive integer")
        # 拷贝一份 set：防止调用方传入共享集合后在本实例 add_stopwords 时被意外修改。
        self.stopwords = set(self.stopwords)


class QueryProcessor:
    """把原始查询解析为 :class:`ProcessedQuery` 的预处理器。

    职责：
    - 折叠空白、剥离 ``key:value`` 过滤语法；
    - 委托共享分词器切分关键词；
    - 去停用词、大小写不敏感去重、按上限截断。

    设计原则：
    - 纯函数式处理：``process`` 不修改输入、不产生全局副作用（除日志外）。
    - 分词一致性：永远调用 ``text_tokenizer.tokenize``，绝不在此重复实现切分逻辑。
    - 宽容输入：空字符串返回空结果而不是抛错，让上层 MCP 工具决定如何提示用户。

    Attributes:
        _config: 运行参数（停用词集合、长度/数量上限、过滤开关）。

    Example:
        >>> processor = QueryProcessor()
        >>> processed = processor.process("查一下 RAG 的论文 collection:papers")
        >>> processed.filters
        {'collection': 'papers'}
        >>> "的" in processed.keywords
        False

    Note:
        关键词保留大小写是有意的：trace 与 CLI 展示的是用户输入的原形；BM25 索引侧
        会在共享分词器里自行小写化。
    """

    def __init__(self, config: QueryProcessorConfig | None = None) -> None:
        """构造处理器。

        Args:
            config: 可选配置；None 表示使用默认停用词表与默认上限。

        Returns:
            None。

        Raises:
            无。配置合法性由 :class:`QueryProcessorConfig` 的 ``__post_init__`` 保证。
        """
        # 配置缺省时使用默认值；这里不复制全局常量，交给 dataclass 的 default_factory。
        self._config = config if config is not None else QueryProcessorConfig()

    @property
    def config(self) -> QueryProcessorConfig:
        """返回当前配置对象（只读引用）。

        Args:
            无。
        Returns:
            构造时使用的 :class:`QueryProcessorConfig`。

        Raises:
            无。

        Note:
            返回的是同一对象而非副本：调用方若直接修改 ``stopwords`` 会生效，
            这与 ``add_stopwords`` 的运行期可变语义一致。
        """
        return self._config

    def process(self, query: str) -> ProcessedQuery:
        """解析一条原始查询（五步流水线）。

        Args:
            query: 用户原始查询字符串，可包含 ``collection:papers`` 等过滤语法。

        Returns:
            :class:`ProcessedQuery`：``original_query`` 保留原始输入，``keywords`` 是
            去停用词/去重后的关键词，``filters`` 是解析出的过滤条件，``expanded_terms``
            恒为空（预留字段）。

        Raises:
            ValueError: ``query`` 不是字符串时。

        Note:
            空查询返回空 keywords/filters，而不是抛错：MCP 工具需要区分"没查到"与
            "参数非法"，空字符串在这里属于合法的"无内容查询"。
        """
        # Step 1: 类型校验 + 空查询短路。空输入没有可检索内容，直接返回空契约对象。
        if not isinstance(query, str):
            raise ValueError("Query must be a string")
        if not query.strip():
            return ProcessedQuery(original_query=query, keywords=[], filters={}, expanded_terms=[])

        # Step 2: 折叠空白。把 "RAG   检索\n增强" 变成单空格分隔，后续正则与分词都更稳定。
        normalized = self._normalize(query)

        # Step 3: 先抽过滤条件，再从查询串中删除过滤语法；顺序不能反，否则 value 会被
        # 空白折叠影响（例如 value 内本不该出现空格）。
        filters, query_without_filters = self._extract_filters(normalized)

        # Step 4: 委托共享分词器。lowercase=False 保留原形；min_term_length 与索引侧
        # 使用同一个常量，保证索引/查询两侧的 ASCII 短词过滤规则完全一致。
        tokens = self._tokenize(query_without_filters)

        # Step 5: 去停用词、大小写不敏感去重、按 max_keywords 截断。
        keywords = self._filter_keywords(tokens)

        return ProcessedQuery(
            original_query=query,
            keywords=keywords,
            filters=filters,
            expanded_terms=[],
        )

    @staticmethod
    def _normalize(query: str) -> str:
        """把任意连续空白折叠成单个空格。

        Args:
            query: 原始查询字符串。

        Returns:
            折叠空白并去除首尾空格后的字符串。

        Raises:
            无。

        Note:
            不在这里做大小写/全角转换：那会改变 ``original_query`` 的展示语义，
            也会让过滤值（如文件名）失真。
        """
        # split() 不传分隔符时按任意空白切分，join 回单空格即可完成折叠。
        return " ".join(query.split())

    def _extract_filters(self, query: str) -> tuple[dict[str, Any], str]:
        """抽取 ``key:value`` 过滤语法，并返回删除过滤语法后的查询串。

        Args:
            query: 已折叠空白的查询字符串。

        Returns:
            ``(filters, query_without_filters)``：filters 的键名已归一化；查询串中所有
            过滤片段都被删除并再次折叠空白。

        Raises:
            无。非法/重复键按"后出现者覆盖"处理，不抛错。

        Note:
            ``tags`` 会按逗号拆成列表；多个同名键（如两个 ``tag:``）以最后一个为准。
            如果希望合并多个标签，请写成 ``tag:a,b`` 这种单次形式。
        """
        # 开关关闭时原样返回：某些调用方（如纯语义搜索）希望把 key:value 当普通文本。
        if not self._config.enable_filter_parsing:
            return {}, query

        filters: dict[str, Any] = {}
        # findall 返回 (key, value) 元组列表；value 由正则保证非空。
        for raw_key, raw_value in FILTER_PATTERN.findall(query):
            key = self._normalize_filter_key(raw_key)
            # tags 是唯一的多值过滤器：逗号拆分后去掉空项，保留顺序。
            if key in _LIST_FILTER_KEYS:
                values = [item.strip() for item in raw_value.split(",") if item.strip()]
                if not values:
                    continue
                filters[key] = values
            else:
                filters[key] = raw_value

        # 从查询串中删除全部过滤片段；sub 后可能留下连续空格，再折叠一次。
        cleaned = FILTER_PATTERN.sub("", query)
        cleaned = self._normalize(cleaned)
        return filters, cleaned

    @staticmethod
    def _normalize_filter_key(raw_key: str) -> str:
        """把过滤键别名归一化为下游认识的规范键名。

        Args:
            raw_key: 正则捕获到的原始键名（大小写不敏感）。

        Returns:
            规范键名：``collection`` / ``doc_type`` / ``source_path`` / ``tags``，
            或原样保留的自定义键。

        Raises:
            无。

        Note:
            自定义键（如 ``author:smith``）保持原样，交给 HybridSearch 的"其余键精确
            匹配"分支处理，这样无需改代码即可支持新元数据字段。
        """
        # 统一小写后查别名表；未命中说明是自定义键，保留用户写法。
        lowered = raw_key.lower()
        return _FILTER_KEY_ALIASES.get(lowered, raw_key)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """调用共享分词器切分查询文本。

        Args:
            text: 已删除过滤语法的查询串。

        Returns:
            按原文顺序排列的 token 列表（保留重复，去停用词在下一步统一处理）。

        Raises:
            无。分词失败只会得到空列表，查询链路不会因为分词崩掉。

        Note:
            ``lowercase=False`` 是查询侧与索引侧唯一的参数差异；``min_term_length``
            必须与索引侧相同，否则会出现"索引里有、查询里被丢掉"的召回缺口。
        """
        # 共享分词器内部已经处理了空串、标点、CJK 单字豁免等边界，这里直接透传。
        return tokenize(text, min_term_length=DEFAULT_MIN_TERM_LENGTH, lowercase=False)

    def _filter_keywords(self, tokens: Iterable[str]) -> list[str]:
        """去停用词、大小写不敏感去重，并按上限截断。

        Args:
            tokens: 共享分词器产出的 token 序列。

        Returns:
            过滤后的关键词列表，保留首次出现时的原始大小写与顺序。

        Raises:
            无。

        Note:
            去重发生在截断之前：``RAG rag`` 只保留一个 ``RAG``，不会占掉两个名额。
        """
        # 每次处理都重建小写停用词集合：支持运行期 add_stopwords/remove_stopwords。
        lowered_stopwords = {word.lower() for word in self._config.stopwords}
        keywords: list[str] = []
        seen: set[str] = set()

        for token in tokens:
            # 长度过滤：默认 1，等价于不过滤；共享分词器已负责 ASCII 短词。
            if len(token) < self._config.min_keyword_length:
                continue
            # 大小写不敏感地判断停用词；"The" 与 "the" 必须同样被丢弃。
            lowered = token.lower()
            if lowered in lowered_stopwords:
                continue
            # 去重也按小写判定，但保留第一次出现的原形（如 "RAG" 而非 "rag"）。
            if lowered in seen:
                continue
            seen.add(lowered)
            keywords.append(token)
            # 达到上限立即停止：后面的词不再参与 BM25，继续遍历只是浪费。
            if len(keywords) >= self._config.max_keywords:
                break
        return keywords

    def add_stopwords(self, words: Iterable[str]) -> None:
        """运行期追加停用词。

        Args:
            words: 待追加的词（可含中文/英文）；空白词会被忽略，英文统一小写存储。

        Returns:
            None。

        Raises:
            无。

        Note:
            追加是幂等的：同一个词重复加入不会改变集合内容。
        """
        for word in words:
            if not isinstance(word, str):
                continue
            cleaned = word.strip().lower()
            if cleaned:
                self._config.stopwords.add(cleaned)

    def remove_stopwords(self, words: Iterable[str]) -> None:
        """运行期移除停用词。

        Args:
            words: 待移除的词；大小写不敏感（内部按小写匹配）。

        Returns:
            None。

        Raises:
            无。不存在的词会被静默忽略。

        Note:
            如果词原本以其他大小写形式存在于集合中（如手工构造的 "The"），
            这里会同时尝试移除原形与小写形，避免"删不掉"的困惑。
        """
        for word in words:
            if not isinstance(word, str):
                continue
            cleaned = word.strip()
            if not cleaned:
                continue
            # 先删小写形（add_stopwords 的规范存储形式），再删原形兜底。
            self._config.stopwords.discard(cleaned.lower())
            self._config.stopwords.discard(cleaned)


def create_query_processor(
    stopwords: Iterable[str] | None = None,
    min_keyword_length: int = 1,
    max_keywords: int = 20,
    enable_filter_parsing: bool = True,
) -> QueryProcessor:
    """构造 QueryProcessor 的便捷工厂。

    Args:
        stopwords: 自定义停用词；None 表示使用默认表。传入时会**替换**默认表，而不是追加。
        min_keyword_length: 关键词最小长度，默认 1。
        max_keywords: 关键词数量上限，默认 20。
        enable_filter_parsing: 是否解析 ``key:value`` 语法，默认 True。

    Returns:
        配置完成的 :class:`QueryProcessor`。

    Raises:
        ValueError: 数值参数非法时（由 :class:`QueryProcessorConfig` 抛出）。

    Example:
        >>> processor = create_query_processor(max_keywords=3)
        >>> len(processor.process("RAG 检索 增强 生成").keywords) <= 3
        True

    Note:
        过滤键别名与分词参数不暴露为工厂参数：它们是跨模块契约，改动会破坏 BM25 一致性。
    """
    # 只在显式传入 stopwords 时覆盖；否则让 dataclass 的 default_factory 拷贝默认表。
    custom_stopwords = set(stopwords) if stopwords is not None else set(DEFAULT_STOPWORDS)
    config = QueryProcessorConfig(
        stopwords=custom_stopwords,
        min_keyword_length=min_keyword_length,
        max_keywords=max_keywords,
        enable_filter_parsing=enable_filter_parsing,
    )
    return QueryProcessor(config=config)
