"""Send images to /run; all model inference executes on the ESP32."""
import http.client
import json
import sys
import time
from urllib.parse import urlsplit
from common import images, load_rgb, normalize, parser, save_result, utf8_stdout


def main():
    utf8_stdout()
    cli = parser(__doc__)
    cli.add_argument("--url", default="http://192.168.4.1", help="Address printed by the ESP firmware")
    cli.add_argument("--timeout", type=float, default=30)
    args = cli.parse_args()
    address = urlsplit(args.url)
    if address.scheme != "http" or not address.hostname:
        cli.error("--url must be an http:// ESP address")
    question = normalize(args.question)
    encoded = question.encode("ascii")
    if len(encoded) > 512:
        cli.error("Normalized question exceeds the firmware limit of 512 bytes")
    for path in images(args):
        image = load_rgb(path)
        body = image.tobytes() + encoded
        connection = http.client.HTTPConnection(address.hostname, address.port or 80, timeout=5)
        start = time.perf_counter()
        try:
            connection.connect()
            connection.sock.settimeout(args.timeout)
            connection.request("POST", address.path.rstrip("/") + "/run", body,
                               {"Content-Type": "application/octet-stream", "Accept": "application/json"})
            response = connection.getresponse()
            raw = response.read(65537)
            if len(raw) > 65536:
                raise ValueError("ESP response exceeds 64 KiB")
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {raw[:300].decode('utf-8',errors='replace')}")
            result = json.loads(raw)
            if not isinstance(result, dict) or not {"dets", "intent", "answer", "ms_det", "ms_intent"} <= result.keys():
                raise ValueError("Response does not match the firmware /run API")
            result.update(mode="esp32", image=path.name, question=question,
                          wall_ms=round(1000 * (time.perf_counter() - start), 2))
            save_result(args.output / "esp32", path, image, result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        finally:
            connection.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1)
