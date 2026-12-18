"""Opens StoryCraft in its own app window once the backend answers.
The window allows sound to start by itself, so the intro music plays as soon as the page opens.
It uses Chrome, or Edge when Chrome is missing, with the user's normal profile; otherwise the default browser."""
import os
import shutil
import subprocess
import time
import urllib.request
import webbrowser

URL = "http://127.0.0.1:8000"


def wait_for_backend(seconds=120):
    for _ in range(seconds * 2):
        try:
            urllib.request.urlopen(URL + "/health", timeout=1)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def find_browser():
    pf, pf86, local = os.environ.get("ProgramFiles", ""), os.environ.get("ProgramFiles(x86)", ""), os.environ.get("LOCALAPPDATA", "")
    places = [os.path.join(pf, r"Google\Chrome\Application\chrome.exe"), os.path.join(pf86, r"Google\Chrome\Application\chrome.exe"),
              os.path.join(local, r"Google\Chrome\Application\chrome.exe"),
              os.path.join(pf86, r"Microsoft\Edge\Application\msedge.exe"), os.path.join(pf, r"Microsoft\Edge\Application\msedge.exe")]
    for p in places:
        if p and os.path.exists(p):
            return p
    return shutil.which("chrome") or shutil.which("google-chrome") or shutil.which("msedge")


def main():
    if not wait_for_backend():
        return
    exe = find_browser()
    if not exe:
        webbrowser.open(URL)
        return
    # The normal browser profile is used, so the window shows the same saved stories as the browser.
    # Sound can start by itself when the browser was closed before; otherwise the music starts at the first click.
    try:
        subprocess.Popen([exe, f"--app={URL}", "--autoplay-policy=no-user-gesture-required",
                          "--no-first-run", "--no-default-browser-check", "--window-size=1366,860"])
    except Exception:
        webbrowser.open(URL)


if __name__ == "__main__":
    main()
