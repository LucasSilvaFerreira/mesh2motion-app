#!/usr/bin/env python3
import sys
from io import BytesIO

from PIL import Image
from playwright.sync_api import sync_playwright


DEFAULT_URL = "http://127.0.0.1:5180/capture.html?captureTestRig=human&skipPoseTracker=1"


def pixels(image):
    if hasattr(image, "get_flattened_data"):
        return image.get_flattened_data()
    return image.getdata()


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
                return Number.parseInt(status?.dataset.meshCount ?? '0', 10) > 0;
            }""",
            timeout=15000
        )

        rect = page.evaluate(
            """() => {
                const canvas = document.getElementById('preview-canvas');
                const status = document.getElementById('preview-model-status');
                const bounds = canvas.getBoundingClientRect();
                return {
                    x: Math.floor(bounds.x),
                    y: Math.floor(bounds.y),
                    width: Math.floor(bounds.width),
                    height: Math.floor(bounds.height),
                    status: status?.textContent ?? '',
                    canvasWidth: canvas.width,
                    canvasHeight: canvas.height,
                    hasDebugOverlay: document.getElementById('preview-debug-overlay') !== null,
                    modelName: status?.dataset.modelName ?? '',
                    meshCount: Number.parseInt(status?.dataset.meshCount ?? '0', 10),
                    mappedBoneCount: Number.parseInt(status?.dataset.mappedBoneCount ?? '0', 10),
                    restPoseBoneCount: Number.parseInt(status?.dataset.restPoseBoneCount ?? '0', 10),
                    driverVisible: status?.dataset.driverVisible ?? ''
                };
            }"""
        )

        image = Image.open(BytesIO(page.screenshot(full_page=False))).convert("RGBA")
        browser.close()

    crop = image.crop((
        rect["x"],
        rect["y"],
        rect["x"] + rect["width"],
        rect["y"] + rect["height"],
    ))

    width, height = crop.size
    model_window = crop.crop((
        int(width * 0.28),
        int(height * 0.08),
        int(width * 0.72),
        int(height * 0.88),
    ))

    visible_model_pixels = 0
    non_dark_preview_pixels = 0
    brightest_luminance = 0
    sample_colors = {}
    for red, green, blue, alpha in pixels(crop):
        if alpha < 180:
            continue
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        brightest_luminance = max(brightest_luminance, luminance)
        if not (red < 40 and green < 55 and blue < 70):
            non_dark_preview_pixels += 1
        key = (red // 32 * 32, green // 32 * 32, blue // 32 * 32)
        sample_colors[key] = sample_colors.get(key, 0) + 1

    for red, green, blue, alpha in pixels(model_window):
        if alpha < 180:
            continue
        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        chroma = max(red, green, blue) - min(red, green, blue)
        is_dark_capture_background = red < 40 and green < 55 and blue < 70
        is_grid_blue = blue > red + 25 and green > red + 10 and luminance < 115
        if not is_dark_capture_background and not is_grid_blue and (luminance > 72 or chroma > 38):
            visible_model_pixels += 1

    print(f"status={rect['status']}")
    print(f"preview_rect={rect['width']}x{rect['height']}")
    print(f"canvas_buffer={rect['canvasWidth']}x{rect['canvasHeight']}")
    print(f"model_name={rect['modelName']}")
    print(f"mesh_count={rect['meshCount']}")
    print(f"mapped_bone_count={rect['mappedBoneCount']}")
    print(f"rest_pose_bone_count={rect['restPoseBoneCount']}")
    print(f"driver_visible={rect['driverVisible']}")
    print(f"has_debug_overlay={rect['hasDebugOverlay']}")
    print(f"non_dark_preview_pixels={non_dark_preview_pixels}")
    print(f"brightest_luminance={brightest_luminance:.1f}")
    print(f"top_preview_colors={sorted(sample_colors.items(), key=lambda item: item[1], reverse=True)[:8]}")
    print(f"visible_model_pixels={visible_model_pixels}")
    if logs:
        print("recent_console_logs=" + repr(logs[-10:]))

    if rect["width"] < 200 or rect["height"] < 200:
        print("FAIL: preview panel is too small")
        return 1

    if rect["hasDebugOverlay"]:
        print("FAIL: debug overlay canvas should not be present")
        return 1

    if rect["meshCount"] <= 0:
        print("FAIL: default Mesh2Motion human mesh did not load")
        return 1

    if rect["mappedBoneCount"] <= 0:
        print("FAIL: default Mesh2Motion human bones are not mapped for capture")
        return 1

    if rect["restPoseBoneCount"] < rect["mappedBoneCount"]:
        print("FAIL: original T-pose/rest pose was not stored for mapped bones")
        return 1

    if rect["driverVisible"] != "false":
        print("FAIL: internal blocky driver should be hidden when the Mesh2Motion model is visible")
        return 1

    if visible_model_pixels < 1500:
        crop.save("/private/tmp/mesh2motion-capture-preview-fail.png")
        print("debug_screenshot=/private/tmp/mesh2motion-capture-preview-fail.png")
        print("FAIL: default Mesh2Motion human is not visibly rendered in mapped-character panel")
        return 1

    print("PASS: default Mesh2Motion human is visible and its original T-pose is stored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
