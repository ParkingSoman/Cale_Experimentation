"""Offline browser smoke test for the captured geometry report."""

from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True, channel="chrome")
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(Path(sys.argv[1]).resolve().as_uri())
    assert page.locator(".bar").count() == 5, errors
    for label in ("16", "32", "64", "128"):
        page.get_by_role("button", name=label, exact=True).click()
        assert label + " dimensions" in page.locator("#difference").inner_text()
    for w in (380, 1280):
        page.set_viewport_size({"width": w, "height": 900})
        page.get_by_role("button", name="uncertainty", exact=True).click()
        page.locator("#heat button").last.click()
        assert "Stream 3" in page.locator("#detail").inner_text()
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    if len(sys.argv) > 2:
        page.goto(Path(sys.argv[2]).resolve().as_uri())
        assert page.locator("#cards article").count() == 4, errors
        page.locator("summary").click()
        assert page.locator("#edits article").count() == 6
        assert page.locator("#routes .route div").count() == 80
        page.locator("select").select_option("2")
        assert "contradiction" in page.locator("select option:checked").inner_text()
        for w in (380, 1280):
            page.set_viewport_size({"width": w, "height": 900})
            for button in page.locator("#groups button").all():
                button.click()
                assert page.evaluate(
                    "document.documentElement.scrollWidth<=window.innerWidth"
                )
    assert not errors, errors
    print(
        "Passed all width controls, mobile and desktop layout, skill and stream selection"
    )
    browser.close()
