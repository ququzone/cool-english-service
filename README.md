# cool-english service

cool-english 的后端服务。一个 FastAPI 应用里装配多个服务，目前只有 OCR。

## 目录结构

```
src/cool_english/
├── main.py          应用入口：create_app() 装配所有服务，lifespan 负责加载/释放重资源
├── settings.py      配置（环境变量，前缀 SERVICE_）
├── health.py        GET /health
└── services/        每个子目录是一个服务
    └── ocr/
        ├── router.py      HTTP 层：POST /api/ocr/extract
        ├── extractor.py   业务层：文件字节 → 按页整理的段落
        ├── engine.py      PaddleOCR 引擎，推理在子进程里
        ├── paragraphs.py  文本块 → 行 → 段落（纯函数）
        └── schemas.py     响应模型
tests/
├── services/ocr/     不需要模型的快速测试
└── paddle/           需要真实 PaddleOCR 模型的慢测试
```

## 开发

需要 [uv](https://docs.astral.sh/uv/)，Python 版本见 `.python-version`。

```bash
uv sync                                    # 安装依赖（Paddle 很大，首次较慢）
uv run cool-english                        # 启动，默认 http://127.0.0.1:8000
uv run uvicorn cool_english.main:app --reload   # 开发时热重载
```

启动时会加载 OCR 模型（约 4 秒），交互式文档在 `/docs`。

## 接口

### `POST /api/ocr/extract`

上传图片或 PDF，返回按页整理好的段落。

```bash
curl -F "file=@page.jpg" "http://127.0.0.1:8000/api/ocr/extract?min_confidence=0.6"
```

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| `file` | form | 图片（JPG、PNG、BMP、WebP、TIFF）或 PDF |
| `min_confidence` | query，可选 | 文本块置信度阈值 0~1，默认取配置 `SERVICE_OCR_MIN_CONFIDENCE` |

图片算 1 页，PDF 每页一个元素：

```json
{
  "pages": [
    {
      "page_index": 0,
      "width": 1169,
      "height": 1223,
      "raw_count": 14,
      "paragraphs": ["Yaming went to Mount Huangshan with his family.", "..."],
      "full_text": "Yaming went to Mount Huangshan with his family.\n\n...",
      "lines": [{"text": "Yaming went to Mount Huangshan with", "bbox": [180.0, 38.0, 1111.0, 99.0]}]
    }
  ]
}
```

| 状态码 | 含义 |
| --- | --- |
| 413 | 文件超过大小限制 |
| 422 | 图片无法解码、PDF 无法解析、页数超限、参数不合法 |
| 503 | OCR 没有初始化（应用没有经过正常的启动流程） |
| 500 | 推理失败。OCR 子进程崩溃时请求返回 500，子进程随后自动重建 |

## 配置

用环境变量配置，也可以写在 `.env` 里：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `SERVICE_HOST` / `SERVICE_PORT` | `127.0.0.1` / `8000` | 监听地址；在容器里部署时设为 `0.0.0.0` |
| `SERVICE_OCR_LANG` | `ch` | PaddleOCR 的语言参数 |
| `SERVICE_OCR_MIN_CONFIDENCE` | `0.5` | 文本块置信度阈值 |
| `SERVICE_OCR_MAX_UPLOAD_MB` | `20` | 上传大小上限 |
| `SERVICE_OCR_MAX_PAGES` | `10` | PDF 页数上限。OCR 是串行的，防止一个大 PDF 堵住后面的请求 |
| `SERVICE_OCR_MAX_IMAGE_PIXELS` | `50000000` | 图片像素总数上限 |

## 测试

```bash
uv run pytest -m "not real_model"   # 快速测试，不需要模型，1 秒内
uv run pytest -m real_model         # 真实模型，约 40 秒，首次会下载模型
uv run ruff check src tests
```

## 新增一个服务

1. 在 `src/cool_english/services/<name>/` 下实现 `router.py`（HTTP 层）和业务模块；
2. 在 `main.py` 的 `create_app()` 里 `include_router`，在 `lifespan()` 里创建、释放它的重资源。

## 设计说明

- **OCR 推理在子进程里跑。** Paddle 推理期间一直持有 GIL，放在线程里会把事件循环一起卡住，
  同进程的其他接口全部无响应。子进程有独立的 GIL，崩溃后会在下一次请求时自动重建。
  代价是启动脚本必须把入口放在 `if __name__ == "__main__":` 里（spawn 的要求），
  `uv run cool-english` 和 `uvicorn` 命令都满足。
- **段落整理是纯函数**（`paragraphs.py`），不依赖 PaddleOCR，可以直接单测。
  算法是针对单栏排版的启发式规则：按纵坐标聚行，按缩进和行间距切分段落；多栏版面会被合并到一起。
- `paddleocr` 只在 OCR 子进程里导入，主进程和其他服务不受它的导入耗时影响。
