"""Verify bundled checkpoint hashes and the config keys the firmware build reads; stdlib only."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# main/CMakeLists.txt doc cac khoa nay tu checkpoints/<model>/config.json
FIRMWARE_KEYS = ["conf_threshold", "nms_iou", "center_scale", "center_bias", "topk_classes", "max_detections"]


def main():
    errors = []
    try:
        manifest = json.loads((ROOT / "checkpoints/manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"Cannot read checkpoints/manifest.json: {error}")
        return 1
    for name, expected in manifest.items():
        path = ROOT / name
        try:
            data = path.read_bytes()
        except OSError:
            errors.append(f"Missing: {name}")
            continue
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            errors.append(f"Checksum mismatch: {name}")
    for folder in sorted(p for p in (ROOT / "checkpoints").iterdir() if p.is_dir()):
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            errors.append(f"Bad config: {folder.name}/config.json ({error})")
            continue
        missing = [key for key in FIRMWARE_KEYS if not isinstance(config.get(key), (int, float))]
        if missing:
            errors.append(f"{folder.name}/config.json lacks numeric {', '.join(missing)}")
    if errors:
        print("\n".join(errors))
        return 1
    print(f"OK: {len(manifest)} checkpoint files verified; configs have every key the firmware reads.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
