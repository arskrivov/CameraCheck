# CameraCheck (screen-watcher)

A webcam photographs a laptop screen at a random interval of 100–150 seconds. The app finds the screen in the photo,
straightens it, sends it to the OpenAI vision API with your prompt, and delivers the answer to your iPhone.

```
NexiGo N60 ──► OpenCV capture ──► find + un-warp screen ──► OpenAI Responses API
                                                                │
                         iPhone ◄── ntfy push (works anywhere) ◄┤
                         iPhone ◄── LAN web dashboard (same Wi-Fi) ◄┘
```

It runs on the computer the webcam is plugged into (Windows, macOS or Linux, Python 3.11+).

## ⚠️ Read first: distance matters more than anything else

The N60 is a **fixed-focus, 110° wide-angle** camera (per NexiGo's spec sheet). Because the lens
is so wide, a laptop screen far away takes up very few pixels. Run `python -m screenwatch placement`:

| camera → screen | screen width in photo | laptop pixels squeezed into 1 photo pixel |
|---|---|---|
| 0.5 m | ~480 px | 4× |
| 1.0 m | ~240 px | 8× |
| 2.0 m | ~120 px | 16× |

At 1–2 m, normal-size text **cannot be read**: the information is not in the photo, and no
cropping or upscaling can bring it back. What still works at 2 m: colours, big
headings, progress bars, charts, a red error banner, "is a video call open". To read text:

* move the camera to **40–60 cm** (the lens focuses from about 40 cm), and/or
* zoom the laptop's UI to 200–300 % / use huge fonts for the thing being watched, and/or
* use a camera with optical zoom or a narrow lens (or an old phone as the camera).

(If you can run software on the laptop itself, a plain screenshot is far better. This
project is for laptops you can't install anything on.)

## Setup

```bash
cd CameraCheck
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
cp config.example.toml config.toml      # then edit the prompt etc.
```

```bash
export OPENAI_API_KEY=sk-...            # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
```

1. **Find the camera:** `python -m screenwatch cameras`. Put the right index in `[camera] index`.
2. **Test a photo:** `python -m screenwatch snapshot` saves the full frame, a detection overlay and the
   straightened screen to `data/snapshots/`. Look at the `-screen.png`: this is what the model gets.
3. **Calibrate once:** `python -m screenwatch calibrate`. A window shows the auto-detected screen.
   Press **ENTER** to accept, **m** to click the 4 corners yourself, **r** to retake the photo.
   The corners are saved to `calibration.json`. As long as the camera and laptop don't move, this is
   more reliable than detecting every time. (`mode = "auto"` re-detects on every photo instead.)
4. **Try one cycle:** `python -m screenwatch run --once`. Add `--dry-run` to skip the OpenAI call.
5. **Run:** `python -m screenwatch run`. Ctrl+C stops it.

### Getting answers on the iPhone

**Option A: push notifications (recommended, works on any network)**
1. Install the free **ntfy** app from the App Store.
2. Think of a long random topic name, e.g. `screenwatch-k3f9x2q7wd`, and subscribe to it in the app.
3. Put the same name in `config.toml` → `[notify] ntfy_topic`.

The topic name acts as the password: anyone who knows it can read the messages, which travel through
the public ntfy.sh server. For privacy, self-host ntfy and set `ntfy_server`/`ntfy_token`.
If the model answers exactly `NOTHING` (see the prompt), no push is sent. Errors are pushed with high priority.

**Option B: web dashboard (laptop and iPhone on the same Wi-Fi)**
At startup the app prints `dashboard: http://192.168.x.y:8765/`. Open it in Safari, then
Share → *Add to Home Screen*. It refreshes every 10 s and shows all answers, costs and the last image.
Set `[web] access_key` so others on the Wi-Fi can't see your screen; the URL then needs `?key=...`.
The first time, your OS firewall may ask whether to allow Python on the network: allow *private* networks.

Both options can run at the same time.

## Cost

Check with `python -m screenwatch cost` (or `--width 1600 --height 1000 --n 500` …).
Prices are from OpenAI's pricing page on 2026-12-18. The estimate assumes ~300 prompt tokens and ~400 output
tokens (including reasoning) per image. Worst case is a full 1920×1080 image (= 2,448 image tokens on
gpt-5.x):

| model | per image | **per 100 images** |
|---|---|---|
| gpt-5.6-luna | $0.0010 | **$0.10** |
| gpt-5.4-nano | $0.0011 | **$0.11** |
| gpt-5.4-mini (default) | $0.0039 | **$0.39** |
| gpt-5.6-terra | $0.0103 | **$1.03** |
| gpt-5.4 | $0.0129 | **$1.29** |
| gpt-5.6-sol / gpt-5.5 | $0.0257 | **$2.57** |
| gpt-6-astra | $0.0475 | **$4.75** |

At one photo every 100–150 s (random, average 125 s), 100 images ≈ 3.5 hours, so a full 8-hour day ≈ 230 images ≈ **$0.89** with gpt-5.4-mini.
The real cost of each call (from the API's own token counts) is shown in the console, on the dashboard, and
in `data/results.jsonl`. To spend less, set `skip_if_unchanged_below = 3.0`: the API is then skipped when
the screen hasn't changed.

## Files

* `screenwatch/detect.py`: screen detection (brightest display-shaped quadrilateral) + perspective warp
* `screenwatch/camera.py`: webcam capture (MJPG 1080p, flushes stale frames)
* `screenwatch/analyze.py`: OpenAI Responses API call (PNG, `detail` configurable)
* `screenwatch/notify.py`: ntfy push · `screenwatch/web.py`: dashboard · `screenwatch/costs.py`: token/price math
* `data/`: every image sent + `results.jsonl` log (git-ignored)

Tests: `pip install pytest && python -m pytest`. They use synthetic camera scenes and a fake OpenAI server.
