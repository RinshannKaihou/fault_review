"""Offline Playwright smoke tests for the built site. No model or HTTP server required."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright

BASE = "http://localhost/"
SNAPSHOT = "document.querySelector('#map-frame').contentWindow.lifecycleBridge.read()"
STATES = {"ready": ("detailed", "精细图"), "basic": ("basic", "基础图"), "partial": ("partial", "字段不齐")}


def check_states(page, stats, examples):
    """Compare each graph filter to the search index, including off-page rows."""
    frame = page.frame_locator("#map-frame")
    apply = page.locator("#map-search")
    chip = page.locator("#map-filter")
    results = page.locator("#results")
    for state, (field, label) in STATES.items():
        rows = [d for d in examples if d["lifecycle_state"] == state]
        expected = [d["id"] for d in rows]
        assert len(expected) == stats[field], state
        if not expected:
            continue
        frame.locator("#state").select_option(state)
        ids = page.evaluate(SNAPSHOT)["ids"]
        assert sorted(ids) == sorted(expected), state
        frame.locator("#cases [data-id]").first.click()
        selected = page.evaluate(SNAPSHOT)["selected"]
        assert selected in expected
        expect(frame.locator("#dag")).to_have_count(int(state == "ready"))
        if state == "ready":
            frame.locator('[data-layer="basic"]').click()
            expect(frame.locator(".basicGraph")).to_be_visible()
            assert page.evaluate(SNAPSHOT)["ids"] == ids
            frame.locator('[data-layer="detail"]').click()
            expect(frame.locator("#dag")).to_be_visible()
            assert page.evaluate(SNAPSHOT)["selected"] == selected
        elif state == "partial":
            expect(frame.locator(".basicGraph.partial .missing").first).to_be_visible()
        else:
            expect(frame.locator(".basicGraph:not(.partial)")).to_be_visible()
        frame.locator("[data-source]").click()
        expect(page.locator("#sheet .graph-state")).to_have_text(label)
        page.go_back()
        expect(apply).to_be_enabled()
        assert page.evaluate(SNAPSHOT)["ids"] == ids
        apply.click()
        expect(chip).to_contain_text("调整范围")
        expect(chip).to_contain_text(label)
        expect(results).to_contain_text(f"共 {len(expected):,} 条")
        expect(results.locator(".graph-state").first).to_have_text(label)
        # Exercise real pagination without repeatedly painting thousands of rows.
        if results.locator(".more").count():
            results.locator(".more").click()
        keys = results.locator(".hit").evaluate_all("els=>els.map(e=>e.dataset.key.split('/')[1])")
        assert keys == expected[:100], state
        if len(expected) > len(keys):
            page.locator("#q").fill(expected[-1])
            page.locator("#q").press("Enter")
            expect(results.locator(".hit").first).to_have_attribute(
                "data-key", f'{rows[-1]["repo"]}/{rows[-1]["id"]}')
        chip.get_by_text("调整范围").click()
        expect(apply).to_be_enabled()
        expect(frame.locator("#state")).to_have_value(state)
        assert page.evaluate(SNAPSHOT)["ids"] == ids
        frame.locator("#reset").click()

    # A withdrawn detailed graph also belongs to basic or partial.
    if stats["stale"]:
        frame.locator("#state").select_option("stale")
        ids = page.evaluate(SNAPSHOT)["ids"]
        assert len(set(ids)) == len(ids) == stats["stale"]
        assert set(ids) <= {d["id"] for d in examples if d["lifecycle_state"] != "ready"}
        apply.click()
        expect(chip).to_contain_text("精细图已过期")
        expect(results).to_contain_text(f"共 {len(ids):,} 条")
        page.go_back()
        expect(apply).to_be_enabled()
        frame.locator("#reset").click()


def check_mobile(page, stats):
    """Exercise the real filter, source and results on a narrow phone."""
    page.set_viewport_size({"width": 320, "height": 640})
    page.goto(BASE + "#view=map")
    frame = page.frame_locator("#map-frame")
    apply = page.locator("#map-search")
    expect(apply).to_be_enabled()
    if stats["detailed"]:
        expect(frame.locator("#dag [data-node]").first).to_be_in_viewport(ratio=0.5)
    fits = "el => el.scrollWidth <= el.clientWidth"
    assert frame.locator("html").evaluate(fits), "graph wider than the phone"
    for state in ("partial", "basic"):
        if not stats[state]:
            continue
        frame.locator("#reset").click()
        frame.locator("#state").select_option(state)
        frame.locator("#flow [data-mode=case]").click()
        expect(frame.locator("[data-source]")).to_be_visible()
        if state == "basic":
            expect(frame.locator(".basicGraph")).to_be_visible()
        assert frame.locator("html").evaluate(fits), f"{state} source overflows"
    selected = page.evaluate(SNAPSHOT)["selected"]
    frame.locator("[data-source]").click()
    sheet = page.locator("#sheet")
    expect(sheet).to_contain_text(selected)
    expect(sheet).to_be_focused()
    for width in (320, 390):
        page.set_viewport_size({"width": width, "height": 640})
        assert sheet.evaluate(fits), f"long evidence URL overflows the entry at {width}px"
    page.go_back()
    expect(apply).to_be_enabled()
    assert page.evaluate(SNAPSHOT)["selected"] == selected
    apply.click()
    expect(page.locator("#map-filter")).to_contain_text("调整范围")
    expect(page.locator("#results .hit").first).to_be_visible()
    for width in (390, 320):
        page.set_viewport_size({"width": width, "height": 640})
        assert page.locator("#results").evaluate(fits), f"long summary overflows at {width}px"
        assert page.locator("html").evaluate(fits), f"page overflows at {width}px"


def check(page, dist):
    """Serve only local static assets, including the built graph and search data."""
    errors, requested = [], []

    def local(route):
        if not route.request.url.startswith(BASE):
            route.abort()
            return
        name = urlsplit(route.request.url).path[1:] or "index.html"
        requested.append(name)
        path = (dist / name).resolve()
        if dist in path.parents and path.is_file():
            route.fulfill(path=path)
        else:
            route.fulfill(status=404, body="missing")

    page.route("**/*", local)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(10000)
    page.goto(BASE, wait_until="networkidle")
    assert "lifecycle.html" not in requested, "search should not load the graph"
    docs = json.loads((dist / "data/docs.json").read_text(encoding="utf-8"))
    examples = [d for d in docs if d.get("lifecycle")]
    stats = json.loads((dist / "data/meta.json").read_text(encoding="utf-8"))["lifecycle"]
    assert len(examples) == stats["cases"] == stats["graphs"] + stats["partial"]
    assert stats["graphs"] == stats["detailed"] + stats["basic"]
    assert 0 <= stats["stale"] <= stats["basic"] + stats["partial"]
    assert all(d["lifecycle_state"] in STATES for d in examples)
    note = page.locator(".browse-prompt .small-note")
    expect(note).to_contain_text(f'图谱收录 {stats["cases"]:,} 条活跃故障')
    for field, label in STATES.values():
        text = f'{stats[field]:,} 条字段不齐' if field == "partial" else f'{label} {stats[field]:,} 条'
        if stats[field]:
            expect(note).to_contain_text(text)
        else:
            expect(note).not_to_contain_text(text)
    first, other = examples[0]["id"], examples[-1]["id"]
    results = page.locator("#results")
    chip = page.locator("#map-filter")
    frame = page.frame_locator("#map-frame")
    apply = page.locator("#map-search")
    page.locator("#q").fill(first)
    page.locator("#q").press("Enter")
    results.locator(".hit").first.click()
    link = page.locator(".locate-btn")
    expect(link).to_have_attribute("href", "lifecycle.html#id=" + first)
    link.click()
    expect(apply).to_be_enabled()
    assert page.evaluate(SNAPSHOT)["selected"] == first
    assert "view=map" in page.url
    for width in [1440, 390, 320]:
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("""() => {
          const root=document.documentElement, box=document.querySelector('#map-frame').getBoundingClientRect();
          return root.scrollWidth<=innerWidth && root.scrollHeight<=innerHeight &&
            Math.abs(box.bottom-innerHeight)<2 && box.height>innerHeight*.70;
        }"""), width
    page.set_viewport_size({"width": 1280, "height": 880})
    frame.locator("[data-source]").click()
    expect(page.locator("#sheet")).to_contain_text(first)
    expect(page.locator("#sheet")).to_be_focused()
    page.go_back()
    expect(apply).to_be_enabled()
    assert page.evaluate(SNAPSHOT)["selected"] == first
    # Nested navigation must consume exactly one browser history entry.
    frame.locator('nav [data-mode="all"]').click()
    assert not page.evaluate(SNAPSHOT)["selected"]
    page.go_back()
    page.wait_for_function("id => " + SNAPSHOT + ".selected===id", arg=first)
    page.go_forward()
    page.wait_for_function("() => !" + SNAPSHOT + ".selected")
    # Cross-domain edges can repeat a case. Bring back de-duplicated IDs
    # from a real flow selection, independent of the displayed list page.
    if frame.locator(".ribbon").count():
        frame.locator(".ribbon").first.press("Enter")
        ids = page.evaluate(SNAPSHOT)["ids"]
        assert ids and len(ids) == len(set(ids))
        apply.click()
        expect(chip).to_contain_text("调整范围")
        expect(results).to_contain_text(f"共 {len(ids):,} 条")
        page.go_back()
        expect(apply).to_be_enabled()
        assert page.evaluate(SNAPSHOT)["ids"] == ids
    frame.locator("#reset").click()
    expect(frame.locator('nav [data-mode="catalog"]')).to_have_attribute("aria-pressed", "true")
    # Narrow by one cause and then by one effect. Each count promises distinct
    # cases from the previous set, even when a case has multiple labels.
    ids = page.evaluate(SNAPSHOT)["ids"]
    for side in ("cause", "effect"):
        bar = frame.locator(f'.tagBar[data-tag="{side}"]').first
        count = int(bar.locator("code").inner_text().replace(",", ""))
        bar.click()
        subset = page.evaluate(SNAPSHOT)["ids"]
        assert len(subset) == len(set(subset)) == count
        assert set(subset) <= set(ids)
        ids = subset
    apply.click()
    expect(chip).to_contain_text("调整范围")
    expect(results).to_contain_text(f"共 {len(ids):,} 条")
    page.go_back()
    expect(apply).to_be_enabled()
    assert page.evaluate(SNAPSHOT)["ids"] == ids
    frame.locator("#reset").click()
    frame.locator("#state").select_option(examples[0]["lifecycle_state"])
    frame.locator("#q").fill(first)
    page.wait_for_function("id => " + SNAPSHOT + ".ids.includes(id)", arg=first)
    ids = page.evaluate(SNAPSHOT)["ids"]
    assert first in ids and other not in ids
    apply.click()
    expect(chip).to_contain_text("调整范围")
    assert not page.locator("#q").input_value()
    scoped_url = page.url
    page.reload(wait_until="networkidle")
    expect(chip).to_contain_text("调整范围")
    expect(chip).to_contain_text(STATES[examples[0]["lifecycle_state"]][1])
    while results.locator(".more").count():
        results.locator(".more").click()
    keys = results.locator(".hit").evaluate_all("els=>els.map(e=>e.dataset.key.split('/')[1])")
    assert sorted(keys) == sorted(ids), "scope must survive a hard reload"
    page.locator("#q").fill(other)
    page.locator("#q").press("Enter")
    expect(results).to_contain_text("不在当前图谱范围")
    expect(results.locator('[data-key$="/' + other + '"]')).to_have_count(0)

    chip.get_by_text("调整范围").click()
    frame.locator("#q").fill("nosuchlifecyclecasexyz")
    page.wait_for_function("() => " + SNAPSHOT + ".ids.length===0")
    apply.click()
    expect(results).to_contain_text("共 0 条")
    expect(results.locator(".hit")).to_have_count(0)
    page.go_back()
    expect(apply).to_be_enabled()
    frame.locator("#reset").click()
    check_states(page, stats, examples)
    all_ids = page.evaluate(SNAPSHOT)["ids"]
    assert set(all_ids) == {d["id"] for d in examples}
    apply.click()
    expect(chip).to_contain_text("调整范围")
    assert len(page.url) < 400, "URL must not enumerate individual cases"
    expect(results).to_contain_text(f"共 {len(all_ids):,} 条")
    scope = parse_qs(urlsplit(scoped_url).fragment)["scope"][0]
    old = scope.split(".", 1)[1][:64]
    page.goto(scoped_url.replace(old, "0" * 64))
    expect(chip).to_contain_text("不一致")
    expect(results.locator(".hit")).to_have_count(0)
    page.goto(BASE + "#cscope=1&cmod=m_kv&all=1")
    expect(chip).to_contain_text("旧版")
    expect(results.locator(".hit")).to_have_count(0)
    chip.get_by_text("清除范围").click()
    expect(chip).to_be_hidden()
    expect(results.locator(".hit").first).to_be_visible()
    page.goto(BASE + "#view=map&cscope=1&cmod=m_kv")
    expect(page.locator("#map-status")).to_contain_text("旧版")
    expect(apply).to_be_disabled()
    page.locator("#map-status button").click()
    expect(apply).to_be_enabled()
    if frame.locator("#dag").count():
        frame.locator("#dag [data-edge]").last.click()
        state = page.evaluate(SNAPSHOT)
        assert parse_qs(urlsplit(page.url).fragment)["graph"] == [state["hash"]]
        page.reload(wait_until="networkidle")
        expect(apply).to_be_enabled()
        assert page.evaluate(SNAPSHOT)["hash"] == state["hash"]
    check_mobile(page, stats)
    assert not errors, errors
    print("Lifecycle tiers, navigation, mobile layout, scope and legacy URL checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path(__file__).resolve().parents[1] / "dist")
    parser.add_argument("--channel", help="Installed Chromium channel, e.g. chrome")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        try:
            check(browser.new_page(), args.dist.resolve())
        finally:
            browser.close()
