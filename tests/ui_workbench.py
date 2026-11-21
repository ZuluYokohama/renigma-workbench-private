"""Browser smoke tests for a running, rebuilt local workbench."""

from argparse import ArgumentParser
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def ready(page):
    expect(page.get_by_text("Local service connected", exact=True)).to_be_visible(timeout=15_000)


def show(page, name):
    page.get_by_role("navigation").get_by_role("button", name=name, exact=True).click()


def run(page, button="Run analysis", timeout=45_000):
    with page.expect_response(lambda response: response.request.method == "POST"
                              and response.url.endswith("/api/jobs")) as pending:
        page.get_by_role("button", name=button, exact=True).click()
    submitted = pending.value
    assert submitted.ok, submitted.text()
    job_id = submitted.json()["id"]
    selected = page.locator(f'button.history-row.selected[title="{job_id}"]')
    try:
        expect(selected).to_be_visible(timeout=timeout)
        terminal = page.locator(".tabs .status:is(.completed, .failed, .cancelled)")
        expect(terminal).to_be_visible(timeout=timeout)
        expect(terminal).to_have_class("status completed")
    except AssertionError as error:
        raise RuntimeError(f"Run {job_id}: {page.locator('#output-panel').inner_text()}") from error
    return job_id


def check(base, screenshots):
    external = []
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 950}, device_scale_factor=2)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: external.append(request.url) if request.url.startswith(("http:", "https:"))
                and not request.url.startswith(base + "/") else None)
        page.goto(base + "/", wait_until="domcontentloaded")
        ready(page)
        expect(page.get_by_role("heading", name="Network analysis", exact=True)).to_be_visible()
        if screenshots:
            page.screenshot(path=screenshots / "ui-workbench-start.png", full_page=True, scale="css")

        output_tab = page.get_by_role("tab", name="Results", exact=True)
        output_tab.focus()
        output_tab.press("ArrowRight")
        expect(page.get_by_role("tab", name="Input preview", exact=True)).to_be_focused()
        page.get_by_role("tab", name="Input preview", exact=True).press("Home")
        expect(output_tab).to_be_focused()
        run(page)
        expect(page.get_by_role("heading", name="Run results", exact=True)).to_be_visible()

        expect(page.get_by_role("heading", name="Relationship network", exact=True)).to_be_visible()
        assert page.locator("canvas").first.evaluate(
            "(canvas) => Math.abs(canvas.width - canvas.clientWidth * window.devicePixelRatio) <= 2"
        )
        timeline = page.get_by_role("slider", name="relation timeline position", exact=True)
        expect(timeline).to_be_visible()
        timeline.fill("2")
        expect(timeline).to_have_value("2")
        page.get_by_role("button", name="Play relation timeline", exact=True).click()
        page.get_by_role("button", name="Pause relation timeline", exact=True).click()
        if screenshots:
            page.screenshot(path=screenshots / "ui-workbench-layered.png", full_page=True, scale="css")

        page.get_by_role("tab", name="Evidence", exact=True).click()
        expect(page.get_by_role("heading", name="Run provenance", exact=True)).to_be_visible()
        with page.expect_download() as pending:
            page.get_by_role("button", name="Export run bundle").click()
        export = pending.value
        assert export.suggested_filename.endswith(".zip"), export.suggested_filename

        show(page, "Graph laboratory")
        page.get_by_role("button", name="Upload", exact=True).click()
        data = b"time,pressure,rotation,depth\n" + b"\n".join(
            f"{i},{i + (i % 3)},{(i % 5)**2},{i*i+i%4}".encode() for i in range(64)
        )
        page.get_by_label("Sensor measurements", exact=True).set_input_files(
            {"name": "workbench-ui-input.csv", "mimeType": "text/csv", "buffer": data}
        )
        expect(page.get_by_role("heading", name="Selected inputs", exact=True)).to_be_visible()
        expect(page.get_by_text("time,pressure,rotation,depth", exact=True)).to_be_visible()
        page.get_by_role("button", name="Example", exact=True).click()
        page.get_by_label("Operation", exact=True).select_option("precision")
        page.get_by_role("button", name="CPU", exact=True).click()
        run(page)
        expect(page.locator(".backend-line strong")).to_have_text("CPU")
        expect(page.get_by_role("heading", name="Affinity matrix", exact=True)).to_be_visible()

        has_gpu = bool(page.request.get(base + "/api/capabilities").json()["gpu"]["available"])
        if has_gpu:
            page.get_by_role("button", name="Require GPU", exact=True).click()
            run(page)
            expect(page.locator(".backend-line strong")).to_have_text("GPU")
            expect(page.get_by_role("heading", name="Affinity matrix", exact=True)).to_be_visible()
            if screenshots:
                page.screenshot(path=screenshots / "ui-workbench-gpu.png", full_page=True, scale="css")

        show(page, "Adaptive search")
        run(page)
        expect(page.get_by_role("heading", name="Walk-forward equity", exact=True)).to_be_visible()
        show(page, "OrbitLock")
        run(page)
        expect(page.get_by_role("heading", name="Run results", exact=True)).to_be_visible()
        show(page, "VeriSeam")
        run(page)
        expect(page.get_by_role("heading", name="Run results", exact=True)).to_be_visible()

        show(page, "Spatial dynamics")
        spatial_id = run(page)
        expect(page.get_by_role("heading", name="Cartesian trajectory", exact=True)).to_be_visible()
        expect(page.get_by_role("heading", name="Clock residual by checkpoint", exact=True)).to_be_visible()
        trajectory = page.get_by_role("slider", name="trajectory position", exact=True)
        expect(trajectory).to_be_visible()
        end = trajectory.get_attribute("max")
        assert end is not None
        expect(trajectory).to_have_attribute("aria-valuetext", "Physical time 0.6")
        trajectory.fill("0")
        expect(trajectory).to_have_attribute("aria-valuetext", "Physical time 0")
        page.get_by_role("button", name="Play trajectory", exact=True).click()
        expect(trajectory).not_to_have_value("0")
        page.get_by_role("button", name="Pause trajectory", exact=True).click()
        trajectory.fill(end)
        if screenshots:
            page.screenshot(path=screenshots / "ui-workbench-spatial.png", full_page=True, scale="css")
        show(page, "Planar dynamics")
        page.get_by_role("button", name="CPU", exact=True).click()
        run(page)
        expect(page.get_by_role("heading", name="Planar outcome by initial condition", exact=True)).to_be_visible()
        if has_gpu:
            page.get_by_role("button", name="Require GPU", exact=True).click()
            run(page)
            expect(page.locator(".backend-line strong")).to_have_text("GPU")
            page.get_by_label("Operation", exact=True).select_option("verify")
            run(page, "Verify close pass")
            expect(page.locator(".backend-line strong")).to_have_text("GPU")

        page.set_viewport_size({"width": 1010, "height": 850})
        expect(page.get_by_role("heading", name="Planar dynamics", exact=True)).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
        assert not external, external
        page_150 = browser.new_page(viewport={"width": 1010, "height": 850}, device_scale_factor=1.5)
        page_150.goto(base + "/", wait_until="domcontentloaded")
        ready(page_150)
        page_150.locator(f'button.history-row[title="{spatial_id}"]').click()
        expect(page_150.get_by_role("heading", name="Cartesian trajectory", exact=True)).to_be_visible()
        expect(page_150.get_by_role("slider", name="trajectory position", exact=True)).to_be_enabled()
        assert page_150.locator("canvas").first.evaluate(
            "(canvas) => Math.abs(canvas.width - canvas.clientWidth * window.devicePixelRatio) <= 2"
        )
        assert page_150.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        browser.close()
    print("Workbench browser smoke passed. GPU workflow:", has_gpu)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8769")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    check(args.base.rstrip("/"), args.screenshots)
