"""Screen watcher: webcam -> find laptop display -> OpenAI vision -> phone.

Usage:  python -m screenwatch <command> [-c config.toml]
Commands: cameras | snapshot | calibrate | run | cost | placement
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import costs
from .camera import Camera, list_cameras
from .config import load_calibration, load_config, resolve, save_calibration
from .detect import draw_overlay, find_screen, order_corners, quad_size, warp_screen


def pick_interval(schedule: dict, rng: random.Random = random) -> float:
    """Random wait (seconds) before the next photo, uniform in [min, max]."""
    return rng.uniform(schedule["min_interval_seconds"], schedule["max_interval_seconds"])


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def open_camera(cfg: dict) -> Camera:
    c = cfg["camera"]
    cam = Camera(c["index"], c["width"], c["height"], c["fourcc"], c["flush_frames"], c["exposure"])
    return cam.open(warmup_frames=c["warmup_frames"])


def get_frame(cfg: dict, image_path: str | None) -> np.ndarray:
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise SystemExit(f"Cannot read image {image_path}")
        return frame
    cam = open_camera(cfg)
    try:
        return cam.read()
    finally:
        cam.close()


# ---------------------------------------------------------------- commands
def cmd_cameras(cfg, args):
    cams = list_cameras()
    if not cams:
        raise SystemExit("No cameras found. Is the webcam plugged in and not used by another app?")
    for i, w, h in cams:
        print(f"camera index {i}: default frame {w}x{h}")


def cmd_snapshot(cfg, args):
    frame = get_frame(cfg, args.image)
    out = resolve(cfg, cfg["storage"]["data_dir"]) / "snapshots"
    out.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    cv2.imwrite(str(out / f"{stamp}-frame.png"), frame)
    det = find_screen(frame)
    cv2.imwrite(str(out / f"{stamp}-detect.jpg"), draw_overlay(frame, det.corners if det else None,
                "screen found" if det else "NO SCREEN FOUND"))
    print(f"saved {out / (stamp + '-frame.png')}")
    if det:
        w, h = quad_size(det.corners)
        crop = warp_screen(frame, det.corners, cfg["screen"]["min_output_width"], cfg["screen"]["sharpen"])
        cv2.imwrite(str(out / f"{stamp}-screen.png"), crop)
        print(f"screen found: {w:.0f}x{h:.0f} px in camera image (aspect {det.aspect:.2f}), "
              f"sent as {crop.shape[1]}x{crop.shape[0]} -> {out / (stamp + '-screen.png')}")
    else:
        print("no screen found automatically; use `calibrate` to click the corners")


def cmd_calibrate(cfg, args):
    cal_path = resolve(cfg, cfg["screen"]["calibration_file"])
    frame = get_frame(cfg, args.image)
    det = find_screen(frame)
    if args.auto:
        if det is None:
            raise SystemExit("Auto-detection found no screen. Run `calibrate` without --auto and click the 4 corners.")
        save_calibration(cal_path, det.corners, frame.shape)
        prev = cal_path.with_suffix(".preview.png")
        cv2.imwrite(str(prev), warp_screen(frame, det.corners, cfg["screen"]["min_output_width"],
                                           cfg["screen"]["sharpen"]))
        print(f"saved {cal_path}; check the rectified preview: {prev}")
        return

    # Interactive: needs the GUI build of OpenCV (pip install opencv-python).
    scale = min(1.0, 1280 / frame.shape[1])
    win = "calibrate: ENTER=save  r=re-detect  m=click corners manually  ESC=quit"
    corners = det.corners if det is not None else None
    clicks: list[tuple[float, float]] = []
    manual = det is None

    def on_mouse(event, x, y, flags, param):
        if manual and event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x / scale, y / scale))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        if manual:
            shown = order_corners(clicks) if len(clicks) == 4 else None
            label = f"click the 4 screen corners ({len(clicks)}/4), any order"
            vis = draw_overlay(frame, shown, label)
            for x, y in clicks:
                cv2.circle(vis, (int(x), int(y)), 7, (255, 0, 255), -1)
            if shown is not None:
                corners = shown
        else:
            vis = draw_overlay(frame, corners, "auto-detected - ENTER to accept, m for manual")
        cv2.imshow(win, cv2.resize(vis, None, fx=scale, fy=scale))
        if corners is not None:
            cv2.imshow("rectified preview", warp_screen(frame, corners, 0))
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            raise SystemExit("calibration cancelled, nothing saved")
        if key in (13, 10, 32) and corners is not None:
            save_calibration(cal_path, corners, frame.shape)
            print(f"saved {cal_path}")
            break
        if key == ord("m"):
            manual, clicks, corners = True, [], None
        if key == ord("r"):
            frame = get_frame(cfg, args.image)
            det = find_screen(frame)
            manual, clicks = det is None, []
            corners = det.corners if det else None
    cv2.destroyAllWindows()


def cmd_cost(cfg, args):
    w, h = args.width, args.height
    print(f"Estimated cost for {args.n} images of {w}x{h} px, detail={args.detail}, "
          f"~{args.prompt_tokens} prompt + ~{args.output_tokens} output tokens each "
          f"(prices checked {costs.PRICES_CHECKED}):\n")
    print(f"{'model':<15}{'img tokens':>11}{'per image':>12}{'per ' + str(args.n):>12}")
    for model in costs.MODELS:
        detail = args.detail if args.detail in costs.MODELS[model].detail_limits else "high"
        e = costs.estimate(model, w, h, detail, args.prompt_tokens, args.output_tokens, args.n)
        print(f"{model:<15}{e['image_tokens']:>11}{'$%.5f' % e['per_request']:>12}{'$%.3f' % e['total']:>12}")
    lo, hi = cfg["schedule"]["min_interval_seconds"], cfg["schedule"]["max_interval_seconds"]
    hours = args.n * (lo + hi) / 2 / 3600
    print(f"\n{args.n} images at one every {lo}-{hi} s (avg {(lo + hi) / 2:.0f} s) ≈ {hours:.1f} hours of watching.")


def cmd_placement(cfg, args):
    """How many camera pixels the laptop screen gets at a given distance."""
    w, h = cfg["camera"]["width"], cfg["camera"]["height"]
    diag_half = math.radians(args.fov / 2)
    hfov_half = math.atan(math.tan(diag_half) * w / math.hypot(w, h))
    print(f"Camera {w}x{h}, {args.fov}° diagonal FOV (≈{math.degrees(2 * hfov_half):.0f}° horizontal); "
          f"screen {args.screen_cm} cm wide, showing {args.screen_px} px:\n")
    print(f"{'distance':>9}{'screen width in photo':>24}{'laptop px per photo px':>25}")
    for d in args.distances:
        view_w = 2 * d * math.tan(hfov_half)
        px = w * (args.screen_cm / 100) / view_w
        print(f"{d:>8.2f}m{px:>20.0f} px{args.screen_px / px:>22.1f}x")
    print("\nRule of thumb: text stays readable when each letter is >= ~8 photo pixels tall.\n"
          "Normal 11-13 px laptop text needs the ratio above to be <= ~1.5x.")


def cmd_run(cfg, args):
    scfg, ocfg, ncfg = cfg["screen"], cfg["openai"], cfg["notify"]
    data_dir = resolve(cfg, cfg["storage"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    results_file = data_dir / "results.jsonl"

    analyzer = None
    if not args.dry_run:
        from .analyze import Analyzer
        analyzer = Analyzer(ocfg["model"], ocfg["prompt"], ocfg["detail"],
                            ocfg["reasoning_effort"] or None, ocfg["max_output_tokens"])
    if ocfg["model"] not in costs.MODELS:
        log(f"note: no price data for {ocfg['model']!r}; cost will not be shown")

    ntfy = None
    if ncfg["ntfy_topic"]:
        from .notify import Ntfy
        ntfy = Ntfy(ncfg["ntfy_topic"], ncfg["ntfy_server"], ncfg["ntfy_token"])

    from .web import State, lan_ip, start_server
    state = State()
    dash_url = ""
    if cfg["web"]["enabled"]:
        start_server(state, cfg["web"]["host"], cfg["web"]["port"], cfg["web"]["access_key"])
        key = f"/?key={cfg['web']['access_key']}" if cfg["web"]["access_key"] else "/"
        dash_url = f"http://{lan_ip()}:{cfg['web']['port']}{key}"
        log(f"dashboard: {dash_url}   (open on the iPhone, same Wi-Fi)")

    cam = None if args.image else open_camera(cfg)
    corners = None
    if scfg["mode"] == "fixed":
        first = cv2.imread(args.image) if args.image else cam.read()
        corners = load_calibration(resolve(cfg, scfg["calibration_file"]), first.shape)
    elif scfg["mode"] != "auto":
        raise SystemExit(f"[screen] mode must be 'fixed' or 'auto', got {scfg['mode']!r}")

    lo, hi = cfg["schedule"]["min_interval_seconds"], cfg["schedule"]["max_interval_seconds"]
    max_fail = cfg["schedule"]["max_consecutive_failures"]
    failures, prev_small = 0, None
    state.set_status(f"running · every {lo}-{hi}s · {ocfg['model']}")
    log(f"watching every {lo}-{hi}s (random) with {ocfg['model']} (Ctrl+C to stop)")
    next_t = time.monotonic()
    try:
        while True:
            now = datetime.now()
            entry = {"time": now.strftime("%Y-%m-%d %H:%M:%S")}
            try:
                frame = cv2.imread(args.image) if args.image else cam.read()
                quad = corners
                if quad is None:
                    det = find_screen(frame)
                    if det is None:
                        raise RuntimeError("screen not found in camera image (auto mode). "
                                           "Is the laptop on/visible? Consider mode='fixed' + calibrate.")
                    quad = det.corners
                crop = warp_screen(frame, quad, scfg["min_output_width"], scfg["sharpen"])

                small = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (160, 100)).astype(np.float32)
                diff = float(np.abs(small - prev_small).mean()) if prev_small is not None else None
                if diff is not None and diff < scfg["skip_if_unchanged_below"]:
                    log(f"screen unchanged (diff {diff:.2f}), skipped API call")
                else:
                    prev_small = small
                    from .analyze import encode_png
                    png = encode_png(crop)
                    if cfg["storage"]["save_images"]:
                        day = data_dir / now.strftime("%Y-%m-%d")
                        day.mkdir(exist_ok=True)
                        img_path = day / f"{now:%H%M%S}.png"
                        img_path.write_bytes(png)
                        entry["image"] = str(img_path)
                    entry["size"] = f"{crop.shape[1]}x{crop.shape[0]}"
                    if analyzer is None:
                        entry.update(text=f"(dry run) captured {entry['size']} screen image", cost_usd=0.0)
                    else:
                        a = analyzer.analyze(crop)
                        cost = (costs.request_cost(ocfg["model"], a.input_tokens, a.output_tokens)
                                if ocfg["model"] in costs.MODELS else 0.0)
                        entry.update(text=a.text, input_tokens=a.input_tokens,
                                     output_tokens=a.output_tokens, cost_usd=round(cost, 6), model=a.model)
                    state.add(entry, png)
                    with results_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    log(f"{entry['size']} · ${entry['cost_usd']:.5f} · {entry['text'][:200]}")
                    if ntfy and entry["text"].strip() != ncfg["silent_reply"]:
                        ntfy.send(entry["text"], title=f"Screen {now:%H:%M}", click_url=dash_url)
                failures = 0
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as e:  # reported loudly: console, dashboard, phone
                failures += 1
                msg = f"{type(e).__name__}: {e}"
                log(f"ERROR ({failures}/{max_fail}): {msg}")
                entry["error"] = msg
                state.add(entry, state.latest_png)
                if ntfy and ncfg["notify_errors"]:
                    try:
                        ntfy.send(msg, title="Screen watcher ERROR", priority="high", tags="warning")
                    except Exception as ne:
                        log(f"ERROR: could not send error notification either: {ne}")
                if failures >= max_fail:
                    state.set_status(f"STOPPED after {failures} consecutive errors")
                    raise SystemExit(f"Stopping after {failures} consecutive errors. Last: {msg}")
            if args.once:
                break
            wait = pick_interval(cfg["schedule"])
            log(f"next photo in {wait:.0f}s")
            next_t += wait
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        log("stopped")
    finally:
        if cam:
            cam.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="screenwatch", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="config.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cameras", help="list connected cameras")
    for name, hlp in (("snapshot", "take one photo, try to find the screen, save images"),
                      ("calibrate", "find/click the screen corners once and save them")):
        sp = sub.add_parser(name, help=hlp)
        sp.add_argument("--image", help="use an image file instead of the camera")
        if name == "calibrate":
            sp.add_argument("--auto", action="store_true", help="no window: auto-detect and save")
    r = sub.add_parser("run", help="watch loop: capture -> OpenAI -> phone")
    r.add_argument("--once", action="store_true", help="do one cycle and exit")
    r.add_argument("--dry-run", action="store_true", help="skip the OpenAI call")
    r.add_argument("--image", help="use an image file instead of the camera (testing)")
    c = sub.add_parser("cost", help="estimate OpenAI cost")
    c.add_argument("--width", type=int, default=1920)
    c.add_argument("--height", type=int, default=1080)
    c.add_argument("--n", type=int, default=100)
    c.add_argument("--detail", default="high")
    c.add_argument("--prompt-tokens", type=int, default=300)
    c.add_argument("--output-tokens", type=int, default=400)
    pl = sub.add_parser("placement", help="screen resolution vs camera distance")
    pl.add_argument("--fov", type=float, default=110.0, help="diagonal FOV in degrees (N60: 110)")
    pl.add_argument("--screen-cm", type=float, default=31.0, help="visible screen width (14\" 16:10 ≈ 30 cm)")
    pl.add_argument("--screen-px", type=int, default=1920, help="laptop's horizontal resolution")
    pl.add_argument("--distances", type=float, nargs="+", default=[0.4, 0.5, 0.75, 1.0, 1.5, 2.0])
    args = p.parse_args(argv)

    if args.cmd in ("cost", "placement") and not Path(args.config).exists():
        from .config import DEFAULTS
        cfg = DEFAULTS
    else:
        cfg = load_config(args.config)
    {"cameras": cmd_cameras, "snapshot": cmd_snapshot, "calibrate": cmd_calibrate, "run": cmd_run,
     "cost": cmd_cost, "placement": cmd_placement}[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
