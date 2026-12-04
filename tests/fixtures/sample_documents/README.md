# sample_documents

本目录是测试用 PDF 的落点（`tests/conftest.py::sample_documents_dir`）。仓库**不提交**
二进制 PDF，需要时运行生成脚本：

```bash
# 本目录的三份通用样例：文本+图片 / 表格+图片 / 多页混合
uv run python tests/fixtures/sample_documents/generate_pdfs.py

# 博主介绍（中文正文 + 头像图片 + 统计表）
uv run python tests/fixtures/generate_blogger_intro_pdf.py

# 复杂排版（多页、双栏、表格、图片、旋转文字）
uv run python tests/fixtures/generate_complex_pdf.py

# 三份 QA 测试集（Q/A + 依据 + 示意图）
uv run python tests/fixtures/generate_qa_test_pdfs.py
```

脚本都使用 PyMuPDF 现场绘制文本与图片，不依赖仓库内的二进制素材，也不依赖当前工作
目录（输出目录由 `__file__` 推导）。生成的文件仅用于本地/CI 测试，验证后请删除，不要
提交进版本库。

| 脚本 | 产物 |
|------|------|
| `sample_documents/generate_pdfs.py` | `sample_text_image.pdf`、`sample_table.pdf`、`sample_multipage.pdf` |
| `generate_blogger_intro_pdf.py` | `blogger_intro.pdf` |
| `generate_complex_pdf.py` | `complex_layout.pdf` |
| `generate_qa_test_pdfs.py` | `qa_test_01.pdf`、`qa_test_02.pdf`、`qa_test_03.pdf` |
