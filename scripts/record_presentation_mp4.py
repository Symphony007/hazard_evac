#!/usr/bin/env python
"""Render a 100% seekable 1920x1080 H.264 MP4 from evacuation_demo_presentation.html.

Uses headless Chrome/Edge over Chrome DevTools Protocol to step the presentation
timeline frame-by-frame deterministically (50 s active evacuation + 3.5 s final
comparison card) and pipes lossless PNG frames into ffmpeg with frequent
keyframes (-g fps) and -movflags +faststart so scrubbing/seeking works in every
video player and PowerPoint slide.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def find_browser_binary() -> str:
    """Locate Chrome or Microsoft Edge binary on Windows/macOS/Linux."""
    candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError("Could not locate Chrome or Edge executable for headless rendering.")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get_page_ws_url(port: int, timeout_s: float = 15.0) -> str:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/json"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            for t in targets:
                if t.get("type") == "page" and "webSocketDebuggerUrl" in t:
                    return str(t["webSocketDebuggerUrl"])
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Chrome DevTools page target did not appear on port {port}")


async def _cdp_call(ws, msg_id: list[int], method: str, params: dict | None = None) -> dict:
    msg_id[0] += 1
    cid = msg_id[0]
    await ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
    while True:
        raw = await ws.recv()
        data = json.loads(raw)
        if data.get("id") == cid:
            if "error" in data:
                raise RuntimeError(f"CDP error for {method}: {data['error']}")
            return data.get("result", {})


async def render_video_async(
    html_path: Path,
    out_mp4: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    duration_s: float = 50.0,
    end_hold_s: float = 3.5,
) -> None:
    browser_bin = find_browser_binary()
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    port = _free_port()
    tmp_dir = Path(tempfile.mkdtemp(prefix="pres_chrome_"))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    file_url = html_path.resolve().as_uri()

    chrome_cmd = [
        browser_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={tmp_dir}",
        f"--window-size={width},{height}",
        file_url,
    ]
    chrome_proc = subprocess.Popen(
        chrome_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "image2pipe",
        "-vcodec", "png",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-crf", "18",
        "-g", str(fps),
        "-keyint_min", str(fps),
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    ffmpeg_proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        ws_url = _get_page_ws_url(port)
        async with websockets.connect(ws_url, max_size=32 * 1024 * 1024) as ws:
            mid = [0]
            await _cdp_call(ws, mid, "Page.enable")
            await _cdp_call(ws, mid, "Runtime.enable")
            await _cdp_call(
                ws,
                mid,
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": width,
                    "height": height,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )

            # Wait for Leaflet map + tiles to settle
            for _ in range(30):
                res = await _cdp_call(
                    ws,
                    mid,
                    "Runtime.evaluate",
                    {"expression": "typeof window.__renderFrameAt === 'function' && document.readyState === 'complete'"},
                )
                if res.get("result", {}).get("value") is True:
                    break
                await asyncio.sleep(0.25)

            # Give basemap tiles extra time to finish loading cleanly
            await asyncio.sleep(4.0)

            info = await _cdp_call(
                ws,
                mid,
                "Runtime.evaluate",
                {"expression": "window.__renderFrameAt(0, false)", "returnByValue": True},
            )
            stop_time_s = float(info["result"]["value"]["stopTimeS"])

            n_active_frames = int(round(duration_s * fps))
            n_end_frames = int(round(end_hold_s * fps))
            total_frames = n_active_frames + n_end_frames
            print(
                f"[record] Rendering {total_frames} frames ({duration_s:.0f}s active + "
                f"{end_hold_s:.1f}s summary @ {fps} fps, {width}x{height})..."
            )
            t0 = time.perf_counter()

            for i in range(n_active_frames):
                t_sim = stop_time_s * (i / max(1, n_active_frames - 1))
                await _cdp_call(
                    ws,
                    mid,
                    "Runtime.evaluate",
                    {"expression": f"window.__renderFrameAt({t_sim:.3f}, false)"},
                )
                shot = await _cdp_call(ws, mid, "Page.captureScreenshot", {"format": "png"})
                png_bytes = base64.b64decode(shot["data"])
                assert ffmpeg_proc.stdin is not None
                ffmpeg_proc.stdin.write(png_bytes)

                if (i + 1) % (fps * 10) == 0:
                    pct = 100.0 * (i + 1) / total_frames
                    print(f"  [record] {i + 1}/{total_frames} frames ({pct:.0f}%)")

            # Capture the final comparison card once and hold cleanly for end_hold_s
            await _cdp_call(
                ws,
                mid,
                "Runtime.evaluate",
                {"expression": f"window.__renderFrameAt({stop_time_s:.3f}, true)"},
            )
            await asyncio.sleep(0.35)
            end_shot = await _cdp_call(ws, mid, "Page.captureScreenshot", {"format": "png"})
            end_png = base64.b64decode(end_shot["data"])
            assert ffmpeg_proc.stdin is not None
            for _ in range(n_end_frames):
                ffmpeg_proc.stdin.write(end_png)

            ffmpeg_proc.stdin.close()
            _, ff_err = ffmpeg_proc.communicate()
            if ffmpeg_proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed ({ffmpeg_proc.returncode}): {ff_err.decode('utf-8', 'replace')}")

            dt = time.perf_counter() - t0
            mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
            print(f"[record] Saved seekable MP4 -> {out_mp4} ({mb:.2f} MB) in {dt:.1f}s")

    finally:
        try:
            chrome_proc.terminate()
            chrome_proc.wait(timeout=5)
        except Exception:
            try:
                chrome_proc.kill()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record seekable H.264 MP4 from presentation HTML.")
    parser.add_argument("--html", default="outputs/demo/evacuation_demo_presentation.html")
    parser.add_argument("--out", default="outputs/demo/evacuation_demo_presentation.mp4")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=50.0)
    parser.add_argument("--end-hold", type=float, default=3.5)
    args = parser.parse_args()

    asyncio.run(
        render_video_async(
            html_path=PROJECT_ROOT / args.html,
            out_mp4=PROJECT_ROOT / args.out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            duration_s=args.duration,
            end_hold_s=args.end_hold,
        )
    )


if __name__ == "__main__":
    main()
