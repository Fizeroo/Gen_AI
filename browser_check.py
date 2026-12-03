"""Drive the running Streamlit site in a real browser (Edge via Playwright) and save screenshots.

    python browser_check.py --url http://127.0.0.1:8531 --out screenshots

Needs ``pip install playwright`` in any environment (it is not an app dependency) and an
installed Microsoft Edge or Chrome (``--channel chrome``). Records wall time from pressing
Enter until the assistant's reply is visible, for each turn, into ``<out>/browser_run.json``.
"""
import argparse
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

FIRST = "Я хочу пойти в горы в ала арчу, но я новичок и ничего не знаю"
SECOND = "На три часа, в субботу"


def shot(page, path):
    """Streamlit scrolls inside its main block, so grow the viewport to the content first."""
    size = page.viewport_size
    height = page.evaluate(
        "Math.max(...[...document.querySelectorAll('[data-testid=\"stMain\"], [data-testid=\"stAppScrollToBottomContainer\"], section')]"
        ".map(e => e.scrollHeight), document.body.scrollHeight)")
    page.set_viewport_size({"width": size["width"], "height": min(int(height) + 140, 12000)})
    page.wait_for_timeout(600)
    page.screenshot(path=path, full_page=True)
    page.set_viewport_size(size)
    page.wait_for_timeout(300)


def send(page, text, timeout=120_000):
    before = page.locator('[data-testid="stChatMessage"]').count()
    box = page.locator('[data-testid="stChatInputTextArea"]')
    box.fill(text)
    started = time.perf_counter()
    box.press("Enter")
    # user message + assistant message appear; wait until the run finishes
    page.wait_for_function(
        f"document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= {before + 2}",
        timeout=timeout)
    first_visible = time.perf_counter() - started
    page.wait_for_selector('[data-testid="stSpinner"]', state="detached", timeout=timeout)
    page.wait_for_timeout(300)
    done = time.perf_counter() - started
    reply = page.locator('[data-testid="stChatMessage"]').last.inner_text()
    return {"user": text, "assistant_visible_s": round(first_visible, 2), "complete_s": round(done, 2),
            "reply": reply}


def run(url, out, channel):
    out.mkdir(parents=True, exist_ok=True)
    log = {"url": url, "runs": []}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel, headless=True)
        for name, viewport in (("wide", {"width": 1366, "height": 900}),
                               ("narrow", {"width": 390, "height": 844})):
            page = browser.new_page(viewport=viewport, locale="ru-RU")
            started = time.perf_counter()
            page.goto(url)
            page.wait_for_selector('[data-testid="stChatInputTextArea"]', timeout=60_000)
            loaded = round(time.perf_counter() - started, 2)
            shot(page, out / f"{name}-start.png")
            turns = [send(page, FIRST), send(page, SECOND)]
            shot(page, out / f"{name}-card.png")
            log["runs"].append({"viewport": name, "page_ready_s": loaded, "turns": turns})
            if name == "wide":
                page.locator('[data-testid="stBaseButton-tertiary"]', has_text="Начать заново").click()
                page.wait_for_timeout(800)
                turns = [send(page, "Как оплачивается вход?")]
                shot(page, out / "wide-payment.png")
                log["runs"].append({"viewport": name, "scenario": "payment", "turns": turns})
                page.get_by_text("Сравнить исторические экспедиции").click()
                page.wait_for_selector('[data-testid="stMetric"]', timeout=60_000)
                page.wait_for_timeout(1500)
                shot(page, out / "wide-expeditions.png")
            page.close()
        browser.close()
    (out / "browser_run.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8531")
    parser.add_argument("--out", type=Path, default=Path("screenshots"))
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    log = run(args.url, args.out, args.channel)
    for item in log["runs"]:
        for turn in item["turns"]:
            print(item["viewport"], turn["user"][:40], turn["assistant_visible_s"], turn["complete_s"])


if __name__ == "__main__":
    main()
