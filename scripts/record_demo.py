import ctypes
import json
import os
import pathlib
import subprocess
import time
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(r"C:\Users\52771\Documents\Inteligencia Artificial\practica1-ia")
TEMP = pathlib.Path(r"C:\Users\52771\AppData\Local\Temp\opencode")
RAW = TEMP / "demo_final_raw.mp4"
FF = r"C:\Users\52771\AppData\Local\Temp\opencode\venv-video\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe"
PY = r"C:\Users\52771\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\python.exe"
FAST = os.environ.get("DEMO_FAST") == "1"
OUTPUT = ROOT / "outputs" / ("demo_practica1_fast.mp4" if FAST else "demo_practica1.mp4")
TIMES = ROOT / "outputs" / ("demo_timestamps_fast.json" if FAST else "demo_timestamps.json")

ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)


def wait(seconds):
    time.sleep(0.25 if FAST else seconds)


def health():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=1) as response:
            return response.status == 200
    except Exception:
        return False


streamlit = subprocess.Popen(
    [PY, "-m", "streamlit", "run", "src/app.py", "--server.headless", "true", "--server.port", "8501", "--browser.gatherUsageStats", "false"],
    cwd=ROOT,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
ffmpeg = None

try:
    for _ in range(80):
        if health():
            break
        time.sleep(0.5)
    else:
        raise RuntimeError("Streamlit no inició en el puerto 8501")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="chrome",
            headless=False,
            args=[
                "--start-maximized",
                "--new-window",
                "--lang=es-ES",
                "--disable-features=TranslateUI",
                "--disable-translate",
            ],
        )
        context = browser.new_context(no_viewport=True, locale="es-ES")
        page = context.new_page()
        page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
        page.locator("textarea").first.wait_for()
        page.keyboard.press("Escape")
        page.set_default_timeout(15000)
        try:
            page.keyboard.press("Control+Equal")
            page.keyboard.press("Control+Equal")
        except Exception:
            pass

        ffmpeg = subprocess.Popen(
            [FF, "-y", "-f", "gdigrab", "-framerate", "25", "-draw_mouse", "1", "-rtbufsize", "100M", "-offset_x", "0", "-offset_y", "0", "-video_size", "1920x1080", "-i", "desktop", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", "-an", str(RAW)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t0 = time.monotonic()
        events = {}

        def stamp(name):
            events[name] = round(time.monotonic() - t0, 2)

        def focus():
            page.bring_to_front()
            hwnd = ctypes.windll.user32.FindWindowW("Chrome_WidgetWin_1", None)
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 3)
                ctypes.windll.user32.SetForegroundWindow(hwnd)
            ctypes.windll.user32.SetCursorPos(1850, 1030)

        def pause(seconds):
            focus()
            wait(seconds)

        def classify(name, text, expected, value=None):
            focus()
            stamp(name + "_inicio")
            area = page.locator("textarea").first
            area.click()
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            area.press_sequentially(text, delay=110)
            stamp(name + "_escrito")
            page.get_by_role("button", name="Clasificar").click()
            page.wait_for_timeout(400)
            page.get_by_text(expected).wait_for()
            if value is not None:
                page.get_by_text(value).wait_for()
            stamp(name + "_resultado")
            page.wait_for_timeout(1500)
            stamp(name + "_explicacion")

        wait(2)
        stamp("intro")
        pause(32)

        page.get_by_text("Cómo se decide").click()
        stamp("regla_inicio")
        pause(22)
        stamp("regla_fin")

        page.get_by_text("Cómo se decide").click()
        stamp("interfaz_inicio")
        pause(16)
        stamp("interfaz_fin")

        classify(
            "consulta",
            "Tengo una duda: ¿la garantía de la bicicleta incluye el cambio de piezas?",
            "Clase: Consulta",
            "0.000",
        )
        pause(38)

        classify(
            "queja",
            "Mi cafetera se rompió y nadie me ha dado respuesta en dos días; requiero una solución.",
            "Clase: Queja",
            "1.000",
        )
        pause(38)

        classify(
            "ood",
            "The item arrived damaged and I demand a refund",
            "Fuera de dominio: no clasifico esta entrada.",
        )
        pause(32)

        stamp("cierre")
        pause(16)
        wait(2)
        stamp("fin")

        try:
            ffmpeg.communicate(input=b"q\n", timeout=30)
        except subprocess.TimeoutExpired:
            ffmpeg.kill()
            ffmpeg.wait()
        ffmpeg = None
        context.close()
        browser.close()

    OUTPUT.write_bytes(RAW.read_bytes())
    TIMES.write_text(json.dumps(events, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(OUTPUT)
    print(OUTPUT.stat().st_size)
    print(TIMES)
finally:
    if ffmpeg is not None:
        try:
            ffmpeg.communicate(input=b"q\n", timeout=15)
        except subprocess.TimeoutExpired:
            ffmpeg.kill()
    streamlit.terminate()
    try:
        streamlit.wait(timeout=10)
    except subprocess.TimeoutExpired:
        streamlit.kill()
