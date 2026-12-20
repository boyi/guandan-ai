"""Optional browser integration test. Requires Playwright and local Chrome."""

import json
from pathlib import Path
from threading import Thread
import sys

from playwright.sync_api import sync_playwright

from guandan.dashboard import Dashboard, ThreadingHTTPServer


def check_table(page, game):
    """Verify the actual screen geometry and cards of the four viewpoints."""

    def seat_order(s):
        return ["ABCD"[(s + j) % 4] for j in range(4)]

    def position(side):
        rect = page.locator("." + side + " .identity").bounding_box()
        return rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2

    def verify(seat, turn):
        info = page.locator(".card-table")
        sides = ["south", "east", "north", "west"]
        assert [
            info.locator("." + d).get_attribute("data-player") for d in sides
        ] == seat_order(seat)
        south, east, north, west = map(position, sides)
        assert north[1] < east[1] < south[1] and north[1] < west[1] < south[1]
        assert west[0] < north[0] < east[0] and west[0] < south[0] < east[0]
        counts = game["hands"][seat].copy()
        for e in game["history"][:turn]:
            if e["player"] == seat:
                for c in filter(None, e["action_id"].split(":")[2].split(",")):
                    counts[int(c)] -= 1
        seen = info.locator(".rack [data-card]").evaluate_all(
            "els => els.map(el => Number(el.dataset.card))"
        )
        assert sorted(seen) == [c for c, n in enumerate(counts) for _ in range(n)]
        assert info.locator(".backs").count() == 3
        assert page.locator(".hand").count() == 0
        assert (
            page.locator(".acting-now").get_attribute("data-player")
            == "ABCD"[game["history"][turn]["player"]]
        )
        assert page.locator(".tape button").count() == turn + 1

    assert page.locator("#seat").input_value() == "0"
    verify(0, 0)
    first = game["history"][0]["action_id"].split(":")[2].split(",")
    assert page.locator(".raised").count() == len(first)
    page.locator("#own").click()
    verify(0, 4)
    for seat in [1, 2, 3, 0]:
        page.locator(".east button").click()
        verify(seat, 4)
    page.locator("#seat").select_option("all")
    assert page.locator(".hand").count() == 3
    page.locator("#seat").select_option("0")
    page.keyboard.press("ArrowLeft")
    verify(0, 3)
    page.keyboard.press("ArrowRight")
    verify(0, 4)
    page.locator("#play").click()
    page.locator("#slider[value='5']").wait_for()
    page.locator("#play").click()
    verify(0, 5)
    page.locator("#slider").press("End")
    page.locator(".final").wait_for()
    assert page.locator("#next").is_disabled()
    assert page.locator("#play").is_disabled()
    page.locator("#jump").select_option("4")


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
    with (server.root / sys.argv[1] / "replay.jsonl").open() as f:
        game = json.loads(next(f))
    check_table(page, game)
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
    show(2)
    verify_width = page.locator(".card-table").bounding_box()["width"]
    assert verify_width <= 390
    page.locator(".north button").click()
    assert page.locator(".south").get_attribute("data-player") == "C"
    page.locator("#run").select_option("EXP-001")
    show(4)
    page.get_by_text("逐状态动态规划").wait_for()
    show(2)
    page.locator(".felt").wait_for()
    assert page.locator("#seat").count() == 0
    page.goto(
        f"http://127.0.0.1:{server.server_port}/?id={sys.argv[1]}&turn=4&view=sample"
    )
    page.locator("tr.mark").wait_for()
    assert "第 2 次决策" in page.locator("#body").inner_text()
    browser.close()
server.shutdown()
assert not errors, errors
print("6 views, seat mode, navigation, trace, comparison, mobile and DP verified")
