#!/usr/bin/env python3
import sys

from playwright.sync_api import sync_playwright


DEFAULT_URL = "http://127.0.0.1:5180/capture.html?captureTestRig=human&skipPoseTracker=1&captureDebugApi=1"
MIN_ALIGNMENT_DOT = 0.82


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1100})
        logs = []
        page.on("console", lambda message: logs.append((message.type, message.text)))
        page.on("pageerror", lambda error: logs.append(("pageerror", str(error))))
        page.goto(url, wait_until="domcontentloaded", timeout=15000)
        page.wait_for_function(
            """() => {
                const status = document.getElementById('preview-model-status');
                return Number.parseInt(status?.dataset.mappedBoneCount ?? '0', 10) > 0 &&
                    window.__mesh2motionCaptureApp;
            }""",
            timeout=5000
        )
        diagnostics = page.evaluate(
            """async () => {
                return window.__mesh2motionCaptureApp.applySyntheticPose();
            }"""
        )
        browser.close()

    print("alignment_dots=" + repr(diagnostics))
    if logs:
        print("recent_console_logs=" + repr(logs[-10:]))

    failed = {
        name: value for name, value in diagnostics.items()
        if value is None or value < MIN_ALIGNMENT_DOT
    }
    if failed:
        print("FAIL: mapped model bones did not follow captured segment directions: " + repr(failed))
        return 1

    print("PASS: mapped Mesh2Motion bones align with synthetic captured skeleton directions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
