"""Builds docs/PROJECT_JOURNAL.pdf from docs/journal/journal.html.

Run from anywhere:  python docs/journal/build_pdf.py
Needs Microsoft Edge or Google Chrome installed (used in headless mode to print).
"""
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
HTML = HERE / "journal.html"
PDF = HERE.parent / "PROJECT_JOURNAL.pdf"

CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]


def find_browser():
    for c in CANDIDATES:
        if pathlib.Path(c).exists() or shutil.which(c):
            return c
    sys.exit("No Edge or Chrome found to print the PDF.")


def main():
    browser = find_browser()
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=5000",
           f"--print-to-pdf={PDF}", HTML.as_uri()]
    subprocess.run(cmd, check=True, timeout=120)
    print("wrote", PDF, f"({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
