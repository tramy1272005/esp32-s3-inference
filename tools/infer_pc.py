"""Run the bundled checkpoint (checkpoints/ov7670, the one the firmware embeds) on the computer's CPU."""
import json
import sys
import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType
from common import CLASSES, INTENTS, ROOT, images, load_rgb, make_answer, normalize, parser, save_result, utf8_stdout
import re

CHECKPOINT = "ov7670"   # bo model duy nhat, cung bo main/CMakeLists.txt nhung vao firmware


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def decode(grid, profile, threshold):
    height, width, _ = grid.shape
    sigmoid = lambda value: np.float32(1) / (np.float32(1) + np.exp(-value))
    candidates = []
    for y in range(height):
        for x in range(width):
            value = grid[y, x]
            best = int(value[5:].argmax())
            exponentials = np.exp(value[5:] - value[5+best])
            total = np.float32(0)
            for item in exponentials:
                total += item
            probabilities = exponentials / total
            order = np.argsort(-value[5:], kind="stable")[:profile["topk_classes"]]
            cx = (sigmoid(value[1])*np.float32(profile["center_scale"]) + np.float32(profile["center_bias"]) + np.float32(x)) / np.float32(width)
            cy = (sigmoid(value[2])*np.float32(profile["center_scale"]) + np.float32(profile["center_bias"]) + np.float32(y)) / np.float32(height)
            w, h = sigmoid(value[3]), sigmoid(value[4])
            box = [float(np.clip(item, 0, 1)) for item in [cx-w/np.float32(2), cy-h/np.float32(2), cx+w/np.float32(2), cy+h/np.float32(2)]]
            for cls in order:
                score = float(sigmoid(value[0]) / total if profile["topk_classes"] == 1 else sigmoid(value[0]) * probabilities[cls])
                if score < threshold:
                    continue
                candidates.append({"c": CLASSES[int(cls)], "s": score, "b": box})
    kept = []  # sorted() on dinh: score bang nhau giu thu tu o, giong insertion sort trong main/logic.c
    for detection in sorted(candidates, key=lambda d: d["s"], reverse=True):
        if any(previous["c"] == detection["c"] and overlap(previous["b"], detection["b"]) > profile["nms_iou"] for previous in kept):
            continue
        kept.append(detection)
        if len(kept) == profile["max_detections"]:
            break
    return kept


def load_model(path):
    interpreter = Interpreter(model_path=str(path), num_threads=1,
                              experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    interpreter.allocate_tensors()
    return interpreter, interpreter.get_input_details()[0], interpreter.get_output_details()[0]


def main():
    utf8_stdout()
    cli = parser(__doc__)
    cli.add_argument("--conf", type=float, help="Override the checkpoint's detection confidence threshold")
    args = cli.parse_args()
    directory = ROOT / "checkpoints" / CHECKPOINT
    profile = json.loads((directory / "config.json").read_text())
    threshold = profile["conf_threshold"] if args.conf is None else args.conf
    if not 0 <= threshold <= 1:
        cli.error("--conf must be between 0 and 1")
    det, di, do = load_model(directory / "det_int8.tflite")
    txt, ti, to = load_model(directory / "textcnn_int8.tflite")
    if di["shape"].tolist() != profile["detection_input_shape"] or do["shape"].tolist() != profile["detection_output_shape"]:
        raise ValueError("Checkpoint tensor shapes do not match config.json")
    words = re.findall(r'^\s*"([^"]*)"', (directory / "vocab.cc").read_text(encoding="utf-8"), re.M)
    vocabulary = {word: i+2 for i, word in enumerate(words)}
    question = normalize(args.question)
    ids = np.array([([vocabulary.get(word, 1) for word in question.split()] + [0]*32)[:32]], dtype=ti["dtype"])
    scale, zero = di["quantization"]
    values = np.arange(256, dtype=np.float32) / np.float32(255) / np.float32(scale) + np.float32(zero)
    lut = np.clip(np.where(values >= 0, np.floor(values+.5), np.ceil(values-.5)), -128, 127).astype(di["dtype"])
    for path in images(args):
        image = load_rgb(path)
        start = time.perf_counter()
        det.set_tensor(di["index"], lut[np.asarray(image, dtype=np.uint8)][None])
        det.invoke()
        output = det.get_tensor(do["index"])[0]
        scale, zero = do["quantization"]
        grid = (output.astype(np.float32) - np.float32(zero))*np.float32(scale)
        detections = decode(grid, profile, threshold)
        ms_det = round(1000*(time.perf_counter()-start), 2)
        start = time.perf_counter()
        intent, answer = "", ""
        if question:
            txt.set_tensor(ti["index"], ids)
            txt.invoke()
            intent = INTENTS[int(txt.get_tensor(to["index"])[0].argmax())]
            answer = make_answer(intent, question, detections)
        result = {"mode": "pc", "checkpoint": CHECKPOINT, "image": path.name, "question": question,
                  "ms_det": ms_det, "ms_intent": round(1000*(time.perf_counter()-start), 2),
                  "dets": [{"c": d["c"], "s": round(d["s"], 3), "b": [round(v, 4) for v in d["b"]]} for d in detections],
                  "intent": intent, "answer": answer}
        save_result(args.output / "pc" / CHECKPOINT, path, image, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
