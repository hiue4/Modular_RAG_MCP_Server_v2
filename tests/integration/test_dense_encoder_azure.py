"""集成测试（需 Azure OpenAI）：DenseEncoder + AzureEmbedding 的真实向量维度。

运行前提（缺一即 skip）：
- ``AZURE_OPENAI_API_KEY`` 与 ``AZURE_OPENAI_ENDPOINT``；
- ``AZURE_OPENAI_EMBEDDING_DEPLOYMENT``（deployment 名，如 ``text-embedding-3-small``）。

断言重点：
- 分批编码后返回向量数量与输入一致；
- 每条向量维度一致，且与 ``get_dimension()`` 推断结果相符（若可推断）；
- DenseEncoder 的"数量/维度"校验在真实返回上不会被误触发。
"""

from __future__ import annotations

import os

import pytest

from src.core.settings import load_settings
from src.core.types import Chunk
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.libs.embedding.azure_embedding import AzureEmbedding

from .._keys import has_real_key

pytestmark = [pytest.mark.integration, pytest.mark.llm]


def _deployment() -> str:
    """读取测试专用 deployment 名；缺失时 skip。

    Returns:
        deployment 名称。

    Raises:
        pytest.skip: 环境变量缺失时。
    """
    deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    if not deployment:
        pytest.skip("未配置 AZURE_OPENAI_EMBEDDING_DEPLOYMENT，跳过 Azure 真实编码测试")
    return deployment


def test_azure_dense_encoder_dimensions() -> None:
    """Azure 真实 embedding：批量编码 3 条，维度一致且与推断相符。"""
    if not (has_real_key("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT")):
        pytest.skip("未配置 Azure OpenAI 凭据，跳过真实编码测试")

    settings = load_settings()
    deployment = _deployment()

    client = AzureEmbedding(
        settings=settings,
        deployment_name=deployment,
        dimensions=settings.embedding.dimensions,
    )
    encoder = DenseEncoder(client, batch_size=2)

    chunks = [
        Chunk(
            id=f"doc_az_{index:04d}_deadbeef",
            text=f"Azure embedding integration sample {index}",
            metadata={"source_path": "documents/azure.pdf", "chunk_index": index},
        )
        for index in range(3)
    ]

    vectors = encoder.encode(chunks)

    assert len(vectors) == len(chunks)
    dimensions = {len(vector) for vector in vectors}
    assert len(dimensions) == 1, "同一批编码返回了不同维度"
    configured = client.get_dimension()
    if configured is not None:
        assert dimensions.pop() == configured
