import os
import re
from typing import Any, Dict, List
from paddleocr import PaddleOCR


class OCRParagraphExtractor:

  def __init__(self, lang: str = "ch"):
    self.ocr = PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        engine="paddle",
    )

  def _extract_raw_items(self, image_path: str) -> List[Dict[str, Any]]:
    items = []

    if hasattr(self.ocr, "predict"):
      results = self.ocr.predict(image_path)
      for res in results:
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        # dt_polys 为四边形坐标 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        polys = res.get("dt_polys", [])
        for text, score, poly in zip(texts, scores, polys):
          items.append(self._format_box(poly, text, float(score)))
    else:
      # 兼容 PaddleOCR 2.x 的 ocr 接口
      results = self.ocr.ocr(image_path, cls=False)
      if results and results[0]:
        for line in results[0]:
          poly, (text, score) = line[0], line[1]
          items.append(self._format_box(poly, text, float(score)))

    return items

  @staticmethod
  def _format_box(poly, text: str, score: float) -> Dict[str, Any]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return {
        "text": text.strip(),
        "score": score,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "y_center": (y_min + y_max) / 2.0,
        "height": max(y_max - y_min, 1.0),
    }

  @staticmethod
  def _smart_join(prev_text: str, curr_text: str) -> str:
    if not prev_text:
      return curr_text
    if not curr_text:
      return prev_text

    last_char = prev_text[-1]
    first_char = curr_text[0]
    if re.match(r"[A-Za-z0-9]", last_char) and re.match(
        r"[A-Za-z0-9]", first_char
    ):
      return f"{prev_text} {curr_text}"
    return f"{prev_text}{curr_text}"

  def recognize_to_paragraphs(
      self, image_path: str, min_confidence: float = 0.5
  ) -> Dict[str, Any]:
    if not os.path.exists(image_path):
      raise FileNotFoundError(f"找不到图片文件: {image_path}")

    raw_items = self._extract_raw_items(image_path)
    items = [
        it
        for it in raw_items
        if it["score"] >= min_confidence and len(it["text"]) > 0
    ]

    if not items:
      return {"paragraphs": [], "full_text": "", "raw_count": 0}

    items.sort(key=lambda x: x["y_center"])

    lines: List[List[Dict[str, Any]]] = []
    for item in items:
      placed = False
      for line in lines:
        avg_y = sum(x["y_center"] for x in line) / len(line)
        avg_h = sum(x["height"] for x in line) / len(line)
        if abs(item["y_center"] - avg_y) < avg_h * 0.55:
          line.append(item)
          placed = True
          break
      if not placed:
        lines.append([item])

    merged_lines = []
    for line in lines:
      line.sort(key=lambda x: x["x_min"])
      line_text = ""
      for seg in line:
        line_text = self._smart_join(line_text, seg["text"])

      merged_lines.append({
          "text": line_text,
          "x_min": min(x["x_min"] for x in line),
          "x_max": max(x["x_max"] for x in line),
          "y_min": min(x["y_min"] for x in line),
          "y_max": max(x["y_max"] for x in line),
          "height": sum(x["height"] for x in line) / len(line),
      })

    merged_lines.sort(key=lambda x: x["y_min"])

    paragraphs: List[str] = []
    current_para = merged_lines[0]["text"]
    prev_line = merged_lines[0]

    for curr_line in merged_lines[1:]:
      vertical_gap = curr_line["y_min"] - prev_line["y_max"]
      avg_height = (prev_line["height"] + curr_line["height"]) / 2.0

      is_large_gap = vertical_gap > avg_height * 0.85
      is_indented = (curr_line["x_min"] - prev_line["x_min"]) > avg_height * 1.5

      if is_large_gap or is_indented:
        paragraphs.append(current_para)
        current_para = curr_line["text"]
      else:
        current_para = self._smart_join(current_para, curr_line["text"])

      prev_line = curr_line

    if current_para:
      paragraphs.append(current_para)

    return {
        "paragraphs": paragraphs,
        "full_text": "\n\n".join(paragraphs),
        "raw_count": len(items),
    }


if __name__ == "__main__":
  test_image = "/Users/ququzone/Desktop/1.jpg"

  extractor = OCRParagraphExtractor(lang="ch")
  result = extractor.recognize_to_paragraphs(test_image, min_confidence=0.6)

  print(f"共识别到 {result['raw_count']} 个有效文本块，整理为 {len(result['paragraphs'])} 个段落：\n")
  print("=" * 40)
  print(result["full_text"])
  print("=" * 40)
