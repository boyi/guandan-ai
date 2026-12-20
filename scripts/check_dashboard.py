"""Optional browser integration test. Requires Playwright and local Chrome."""

from pathlib import Path
from threading import Thread
import sys

from playwright.sync_api import sync_playwright

from guandan.dashboard import Dashboard, ThreadingHTTPServer

server = ThreadingHTTPServer(("127.0.0.1", 0), Dashboard)
server.root = Path("experiments")
Thread(target=server.serve_forever, daemon=True).start()
errors = []
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport=dict(width=1366, height=900))
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(8000)
    page.goto(f"http://127.0.0.1:{server.server_port}/?id=" + sys.argv[1])
    page.locator(".stat").first.wait_for()
    page.screenshot(path="/private/tmp/gd-overview.png")

    def show(i):
        page.locator("nav button").nth(i).click()

    show(1)
    page.locator("#round").wait_for()
    show(2)
    page.locator("#seat").select_option("0")
    assert page.locator(".hidden").count() == 3
    page.locator("#next").click()
    page.locator("#prev").click()
    page.locator("#jump").select_option("4")
    page.screenshot(path="/private/tmp/gd-replay.png")
    page.locator(".primary").click()
    page.locator("tr.mark").wait_for()
    page.screenshot(path="/private/tmp/gd-sample.png")
    assert "TD 误差" in page.locator("#body").inner_text()
    show(4)
    page.locator("tbody tr").first.wait_for()
    if sys.argv[1] == "EXP-006":
        page.get_by_text("追加评估", exact=False).wait_for()
    show(5)
    page.locator("#compare").wait_for()
    page.locator("#compare").select_option("EXP-004")
    page.get_by_text("固定开局", exact=False).wait_for()
    page.set_viewport_size(dict(width=390, height=844))
    for i in range(6):
        show(i)
        page.wait_for_timeout(120)
        assert page.evaluate(
            "document.documentElement.scrollWidth<=window.innerWidth"
        ), i
    page.locator("#run").select_option("EXP-001")
    show(4)
    page.get_by_text("逐状态动态规划").wait_for()
    page.goto(
        f"http://127.0.0.1:{server.server_port}/?id={sys.argv[1]}&turn=4&view=sample"
    )
    page.locator("tr.mark").wait_for()
    assert "第 2 次决策" in page.locator("#body").inner_text()
    browser.close()
server.shutdown()
assert not errors, errors
print("6 views, seat mode, navigation, trace, comparison, mobile and DP verified")
