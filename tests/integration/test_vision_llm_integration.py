"""集成测试（需真实 Vision LLM）：图片打标的端到端调用。

运行前提：
- ``vision_llm.enabled=true`` 且其 provider 对应密钥可用；否则 skip。

断言重点：
- ``LLMFactory.create_vision_llm`` 能按配置建出后端；
- ``chat_with_image`` 接受 ``ImageInput(path=...)`` 并返回非空文本；
- 该文本可直接作为 ``image_captions`` 写进 chunk 元数据（本测试只验证生成能力）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.settings import load_settings
from src.libs.llm.base_vision_llm import ImageInput
from src.libs.llm.llm_factory import LLMFactory

from .._keys import has_real_key

pytestmark = pytest.mark.integration


def _require_vision_credentials() -> None:
    """没有 Vision 配置/密钥时跳过用例。

    Raises:
        pytest.skip: ``vision_llm`` 未启用或缺少密钥时。
    """
    settings = load_settings()
    if settings.vision_llm is None or not settings.vision_llm.enabled:
        pytest.skip("vision_llm 未启用，跳过真实图片打标测试")
    provider = (settings.vision_llm.provider or "").lower()
    if provider == "ollama":
        return
    env_key = {
        "openai": "OPENAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
    }.get(provider)
    if env_key is None or not has_real_key(env_key):
        pytest.skip(f"未配置 {env_key}（vision provider={provider}），跳过")


@pytest.mark.llm
def test_vision_llm_captions_an_image(tmp_path: Path) -> None:
    """真实 Vision 模型给一张带文字的图片生成 caption。"""
    _require_vision_credentials()
    settings = load_settings()
    vision = LLMFactory.create_vision_llm(settings)

    # Step 1: 现场生成一张带文字的图片（避免依赖仓库二进制）。
    from PIL import Image, ImageDraw

    image_path = tmp_path / "diagram.png"
    image = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 80), "Hybrid Retrieval: dense + BM25 -> RRF", fill="black")
    image.save(image_path)

    # Step 2: 真实调用并断言非空文本。
    response = vision.chat_with_image(
        text="Read and extract all text and structure from this image.",
        image=ImageInput(path=str(image_path)),
    )

    assert response.content.strip()
    assert len(response.content) > 5


def test_imagedata_requires_exactly_one_source(tmp_path: Path) -> None:
    """``ImageInput`` 的三选一约束（离线也能跑，放在本文件便于就近验证契约）。"""
    image_path = tmp_path / "x.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    with pytest.raises(ValueError):
        ImageInput()
    with pytest.raises(ValueError):
        ImageInput(path=str(image_path), data=b"bytes")
