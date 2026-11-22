"""Shared image preparation, text normalization, and result output."""
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
INTENTS = ["COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"]
VN = ["chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"]
KEYWORDS = [["chai"], ["coc", "tach", "ly"], ["thoai", "smartphone"],
            ["sach"], ["chuot"], ["hop", "thung"], ["xe", "oto"]]


def utf8_stdout():
    """Windows ghi stdout bi chuyen huong bang code page ANSI -> loi khi in tieng Viet."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def normalize(question):
    question = unicodedata.normalize("NFD", question.lower()).replace("đ", "d")
    question = "".join(c for c in question if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9_]+", " ", question).strip()


def parser(description):
    result = argparse.ArgumentParser(description=description)
    inputs = result.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path, help="One JPG/PNG/WebP image")
    inputs.add_argument("--images", type=Path, help="Directory of images")
    result.add_argument("--question", default="Trong ảnh có những đồ vật gì?")
    result.add_argument("--output", type=Path, default=ROOT / "results")
    return result


def images(args):
    if args.image:
        if not args.image.is_file():
            raise ValueError(f"Image not found: {args.image}")
        return [args.image]
    if not args.images.is_dir():
        raise ValueError(f"Image directory not found: {args.images}")
    found = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in
                   {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if not found:
        raise ValueError(f"No images found in {args.images}")
    return found


def load_rgb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB").resize((320, 240), Image.Resampling.BILINEAR)


def save_result(folder, path, image, result):
    from PIL import ImageDraw
    folder.mkdir(parents=True, exist_ok=True)
    stem = path.stem + "_" + path.suffix.lstrip(".").lower()
    (folder / (stem + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for detection in result.get("dets", []):
        x1, y1, x2, y2 = detection["b"]
        box = (x1 * 320, y1 * 240, x2 * 320, y2 * 240)
        draw.rectangle(box, outline="#00ff99", width=2)
        label = f"{detection['c']} {detection['s']:.2f}"
        draw.text((box[0], max(0, box[1] - 12)), label, fill="#00ff99", stroke_width=1, stroke_fill="#000000")
    annotated.save(folder / (stem + ".png"))


def make_answer(intent, question, detections):
    """Same answer templates and class keywords as firmware main/logic.c."""
    if intent == "OUT_OF_SCOPE":
        return "Câu hỏi nằm ngoài phạm vi."
    if intent == "LIST":
        present = [i for i, name in enumerate(CLASSES) if any(d["c"] == name for d in detections)]
        return f"Có {len(present)} loại đối tượng" + (": " + ",".join(" " + VN[i] for i in present).lstrip() if present else "") + "."
    words = set(question.split())
    cls = next((i for i, keywords in enumerate(KEYWORDS) if words.intersection(keywords)), None)
    if cls is None:
        return "Không xác định được đối tượng trong câu hỏi."
    found = [d for d in detections if d["c"] == CLASSES[cls]]
    name = VN[cls]
    if intent == "COUNT":
        return f"Có {len(found)} {name}."
    if intent == "EXIST":
        return f"Có {name} trong ảnh." if found else f"Không có {name} trong ảnh."
    if not found:
        return f"Không thấy {name} trong ảnh."
    center = (found[0]["b"][0] + found[0]["b"][2]) / 2
    position = "bên trái" if center < 1 / 3 else "ở giữa" if center < 2 / 3 else "bên phải"
    return f"{name} nằm {position}."
