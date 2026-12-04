"""BM25 稀疏检索的共享分词器（索引侧与查询侧必须同源）。

为什么存在这个模块
------------------
BM25 只在**索引侧（SparseEncoder）与查询侧（QueryProcessor）把文本切成完全相同的
token** 时才有效。任何分歧都会静默摧毁召回：查询里出现的 token 如果在索引里从未出现，
就永远匹配不上任何文档，而系统不会报错，只会"什么都搜不到"。

历史上两侧各写一份 ``_tokenize``，于是反复出现两类缺陷：

1. **复合词被打碎**：jieba 会把 ``machine-learning`` 切成 ``machine`` + ``learning``，
   把 ``GPT-4`` 切成 ``gpt`` + ``4``；索引里存的是碎词，查询里存的是整词（或反之），
   命中率随之塌陷。
2. **单字 CJK 被误删**：早期实现用统一的 ``len(token) >= 2`` 过滤短词，把中文的
   "图"、"表"、"云" 这类单字词一并丢掉——而中文单字词是合法检索单位。

因此把分词抽成一个模块，两侧以**同一函数、同一参数**调用，一致性由代码结构保证，
而不是靠"记得两边都改"。

设计原则：
- 单一实现：``tokenize`` 是唯一入口，任何一侧都不得自行实现分词。
- ASCII 与 CJK 区别对待：最小长度只约束 ASCII token，CJK 永不因长度被丢。
- 保留顺序与重复：词频统计交给调用方（BM25 需要 tf），这里不做去重。

注意事项：
- 「保留原始顺序」很重要：本函数同时被 CLI/trace 用于展示关键词，乱序会让人误判。
- jieba 首次调用会构建前缀词典并打印日志；这里把它的日志级别压到 WARNING，
  避免污染 MCP Server 之外的 CLI 输出（stdout 另有更严格的约束，见 server.py）。
"""

from __future__ import annotations

import logging
import re

import jieba

# 最小词长只作用于 ASCII token。中文单字词（"图"/"表"/"云"）是合法检索单位，
# 如果也被长度过滤掉，中文召回会明显变差——这是本模块存在的主要历史教训之一。
DEFAULT_MIN_TERM_LENGTH = 2

# ASCII 复合词：字母开头，允许后续字母/数字，并允许用 . _ - 连接更多段，末尾可带一个点。
# 先在 jieba 之前把这类整体抽出来，防止被切成碎片。
# 覆盖：machine-learning / GPT-4 / v4.1 / node.js / BAAI/bge-m3（"/"不含在内，会被 jieba 切开，
# 这属于可接受的边界行为——"BAAI" 与 "bge-m3" 仍分别可检索）。
_COMPOUND_TERM = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)*\.?")

# CJK 统一表意文字及其扩展区 / 兼容区。只用于判断"这个词是不是中文"，不做切分。
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# 纯空白 + 非单词字符：命中即整词丢弃（标点、单个符号、空白）。
_PUNCT_ONLY = re.compile(r"[\s\W]+", re.UNICODE)

# jieba 默认 INFO 级别会打印 "Building prefix dict..." 等内容；压到 WARNING 保持输出干净。
jieba.setLogLevel(logging.WARNING)


def _has_cjk(token: str) -> bool:
    """判断 token 是否含至少一个 CJK 字符。

    Args:
        token: 任意字符串。

    Returns:
        True 表示含中文/日文汉字等 CJK 字符；False 表示纯 ASCII 或其他文字。

    Raises:
        无。

    Note:
        用于绕开 ``min_term_length``：中文单字必须豁免长度过滤。
    """
    # search 而非 match：只要 token 的任意位置出现 CJK 就算（如 "RAG检索"）。
    return _CJK.search(token) is not None


def _normalize_token(
    token: str, min_term_length: int, lowercase: bool
) -> str | None:
    """清洗单个候选 token，返回可入库的词或 None（表示丢弃）。

    Args:
        token: jieba 或复合词正则产出的原始片段。
        min_term_length: ASCII token 的最小长度。
        lowercase: 是否统一小写。

    Returns:
        清洗后的 token；纯标点、空白、过短 ASCII 词返回 None。

    Raises:
        无。

    Note:
        ``rstrip(".")`` 只去掉**句尾**的点，因此 ``v4.1`` 内部点被保留，
        而句号结尾的 ``"demo."`` 会变成 ``"demo"``。
    """
    # Step 1: 去首尾空白——jieba 常把空格留在 token 边缘。
    cleaned = token.strip()

    # Step 2: 去掉句尾点号（保留 v4.1 / node.js 这类内部点）。
    cleaned = cleaned.rstrip(".")

    # Step 3: 丢弃纯标点/纯空白（如 "，"、"—"、"..."）。
    if not cleaned or _PUNCT_ONLY.fullmatch(cleaned):
        return None

    # Step 4: 长度过滤只针对"不含 CJK 的 token"，中文单字必须保留。
    if not _has_cjk(cleaned) and len(cleaned) < min_term_length:
        return None

    # Step 5: 按需小写化；CJK 不受影响，ASCII 统一大小写才能让索引/查询对齐。
    return cleaned.lower() if lowercase else cleaned


def _tokenize_segment(
    segment: str, min_term_length: int, lowercase: bool
) -> list[str]:
    """对一段"不含 ASCII 复合词"的文本做 jieba 切分与逐词清洗。

    Args:
        segment: 已被复合词正则切走的间隙文本。
        min_term_length: ASCII token 最小长度。
        lowercase: 是否统一小写。

    Returns:
        清洗后的 token 列表（保留顺序与重复）。

    Raises:
        无。分词失败只会得到空列表，绝不向上抛错——查询链路不能因为分词崩掉。

    Note:
        这是 ``tokenize`` 的内部步骤，单独拆出来是为了让"间隙文本"的处理逻辑可以被
        顺序扫描复用两次（复合词之前 / 最后一个复合词之后）。
    """
    tokens: list[str] = []
    # 空白段无需交给 jieba，直接跳过（省掉大量无意义调用）。
    if not segment.strip():
        return tokens

    # jieba.lcut 返回切好的词列表；对中文之外的内容近似按空白与符号切分。
    for raw in jieba.lcut(segment):
        normalized = _normalize_token(raw, min_term_length, lowercase)
        # 只有清洗后仍有内容才计入结果。
        if normalized is not None:
            tokens.append(normalized)
    return tokens


def tokenize(
    text: str,
    min_term_length: int = DEFAULT_MIN_TERM_LENGTH,
    lowercase: bool = True,
) -> list[str]:
    """把文本切成 BM25 用的 token 列表（索引侧与查询侧共用）。

    处理顺序（与规格 7.1 一致）：
        1. 空文本直接返回 ``[]``；
        2. 用 ``_COMPOUND_TERM`` 顺序扫描出 ASCII 复合词，并把它们从 jieba 的输入中剔除；
        3. 复合词之间的"间隙文本"交给 jieba 切分；
        4. 逐 token strip → 去句尾点 → 丢纯标点/空白 → 丢过短 ASCII → 按需小写；
        5. **保留顺序与重复**（词频由调用方统计）。

    Args:
        text: 待分词文本（查询或 chunk 正文）。
        min_term_length: ASCII token 的最小长度，默认 2；CJK token 不受此限制。
        lowercase: 是否统一小写。索引侧固定 True；查询侧由调用方决定（展示时可保留原形）。

    Returns:
        token 列表，按在原文中出现的顺序排列，重复词原样保留。

    Raises:
        无。任何输入都返回列表（空输入返回空列表）。

    Example:
        >>> tokenize("machine-learning 与 GPT-4")
        ['machine-learning', '与', 'gpt-4']
        >>> tokenize("使用 RAG 检索增强生成")
        ['使用', 'rag', '检索', '增强', '生成']

    Note:
        顺序扫描（而不是"先抽全部复合词再拼回"）是保证 token 顺序与原文一致的关键：
        复合词与 jieba 词交替出现时，任何"先分组后合并"的写法都会打乱顺序，
        进而让 trace 里的关键词列表难以与原文对照。
    """
    # Step 1: 空文本/非字符串直接短路（None 防御：调用方可能从 metadata 取值）。
    if not text or not isinstance(text, str):
        return []

    tokens: list[str] = []
    cursor = 0

    # Step 2: 顺序扫描复合词，逐段处理"复合词之前的间隙文本"。
    for match in _COMPOUND_TERM.finditer(text):
        gap = text[cursor : match.start()]
        tokens.extend(_tokenize_segment(gap, min_term_length, lowercase))

        # Step 3: 复合词本身作为整体 token 清洗（保留 machine-learning / GPT-4 的完整形态）。
        normalized_compound = _normalize_token(match.group(0), min_term_length, lowercase)
        if normalized_compound is not None:
            tokens.append(normalized_compound)

        # 游标推进到复合词之后，继续处理剩余文本。
        cursor = match.end()

    # Step 4: 处理最后一个复合词之后的尾部文本（没有复合词时就是全文）。
    tokens.extend(_tokenize_segment(text[cursor:], min_term_length, lowercase))

    return tokens
