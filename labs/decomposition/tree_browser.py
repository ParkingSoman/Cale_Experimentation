"""Offline rendering checks. No generated module runs in the driver or its origin."""

import json
import re
import sys
import mimetypes
import urllib.parse
from pathlib import Path
from playwright.sync_api import sync_playwright

BOOT = """
let tick=0, callbacks=new Map(), job=0, seed=2001;
Math.random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
window.requestAnimationFrame=f=>{callbacks.set(++job,f);return job};
window.cancelAnimationFrame=k=>callbacks.delete(k);
Object.defineProperty(performance,'now',{value:()=>tick*1000/60});
Date.now=()=>1700000000000+Math.round(tick*1000/60);
window.stepFrames=n=>{for(let t=0;t<n;t++){
 tick++;let c=callbacks;callbacks=new Map();
 for(let f of c.values()){try{f(performance.now())}catch(e){window.frameError=String(e)}}}
 return callbacks.size};
window.snap=()=>{
 let h=123;
 const add=x=>{for(let i=0;i<x.length;i++)h=(Math.imul(h,31)+x[i])|0};
 for(let c of document.querySelectorAll('canvas')){
 let ctx=c.getContext('2d');if(ctx)add(ctx.getImageData(0,0,c.width,c.height).data)}
 for(let v of document.querySelectorAll('svg'))add(new TextEncoder().encode(v.outerHTML));
 return {h,txt:document.body.innerText.slice(0,3200),error:window.frameError,
 overflow:Math.max(0,document.documentElement.scrollWidth-innerWidth)}
}
"""


def inspect(browser, root, output, follow):
    ws = root.resolve()
    ctx = browser.new_context(
        viewport=dict(width=1280, height=880),
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    errors = []
    external = []

    def intercept(route):
        url = urllib.parse.urlsplit(route.request.url)
        if url.netloc == "task.invalid" and url.scheme == "https":
            f = (ws / urllib.parse.unquote(url.path).lstrip("/")).resolve()
            if f.is_relative_to(ws) and f.is_file() and f.stat().st_size < 12 << 20:
                return route.fulfill(
                    body=f.read_bytes(),
                    content_type=mimetypes.guess_type(f)[0] or "text/plain",
                )
        external.append(route.request.url[:180])
        route.abort()

    ctx.route("**/*", intercept)
    ctx.route_web_socket("**/*", lambda socket: socket.close())
    p = ctx.new_page()
    p.set_default_timeout(3500)
    p.on("pageerror", lambda exc: errors.append(str(exc)[:200]))
    p.on("dialog", lambda d: d.dismiss())
    p.add_init_script(BOOT)

    def fresh():
        p.goto("https://task.invalid/index.html", wait_until="load")

    def snap(n):
        return p.evaluate("n=>({pending:stepFrames(n),...snap()})", n)

    def button(pattern):
        return p.get_by_role("button", name=re.compile(pattern, re.I)).first

    def click(pattern):
        b = button(pattern)
        if not b.count():
            return False
        b.click(force=True)
        return True

    def motion(key):
        snap(16)
        frames = [snap(8) for _ in range(4)]
        out[key] = frames
        return moving(frames)

    def moving(frames):
        # A glowing trail can fade even as the model is stationary. Require
        # visible movement AND changing live telemetry to count as advancing.
        return len({s["h"] for s in frames}) > 1 and len({s["txt"] for s in frames}) > 1

    out = dict(errors=errors, external=external)
    try:
        fresh()
        s0 = snap(1)
        s = snap(40)
        p.screenshot(path=str(output / "desktop.png"), full_page=True, timeout=6000)
        t = snap(60)
        out.update(initial=s0, running=s, later=t)
        checks = dict(
            animation=s["h"] != t["h"] and t["pending"] > 0,
            numbers=re.findall(r"[-+]?\d+\.?\d*", s["txt"])
            != re.findall(r"[-+]?\d+\.?\d*", t["txt"]),
        )
        out["checks"] = checks
        out["buttons"] = p.locator("button").all_text_contents()
        out["fields"] = p.locator("input[type=range]").evaluate_all(
            "a=>a.map(x=>[x.id,x.min,x.max,x.value])"
        )
        checks["pause"] = click("pause|stop|❚|⏸|Ⅱ") and not motion("afterPause")
        checks["resume"] = click("play|start|run|resume|▶|►|continue") and motion(
            "afterResume"
        )
        fresh()
        snap(41)
        no_reset = snap(1)["h"]
        fresh()
        snap(41)
        reset_clicked = click("reset|restart|↺|⟲")
        after = snap(1)["h"]
        checks["reset"] = reset_clicked and after != no_reset
        out["resetHashes"] = [s0["h"], no_reset, after]
        if follow:
            fresh()
            snap(41)
            p.evaluate(
                """()=>{window.keyLog=[];window.addEventListener('keydown',e=>window.keyLog.push([e.code,e.target.tagName]))}"""
            )
            p.keyboard.press("Space")
            snap(16)
            paused = [snap(8) for _ in range(4)]
            p.keyboard.press("Space")
            snap(16)
            resumed = [snap(8) for _ in range(4)]
            out["keyboard"] = dict(
                keys=p.evaluate("window.keyLog"), paused=paused, resumed=resumed
            )
            checks["space"] = not moving(paused) and moving(resumed)
            fresh()
            snap(41)
            p.keyboard.press("r")
            b = snap(1)
            checks["keyR"] = b["h"] != no_reset and b["h"] == after
            out["resetHashes"].append(b["h"])
        fresh()
        snap(1)
        ctrl = snap(40)
        out["repeatable"] = ctrl["h"] == s["h"]
        effects = []
        for j in range(min(len(out["fields"]), 6)):
            fresh()
            snap(1)
            p.locator("input[type=range]").nth(j).evaluate("""x=>{
                x.value=(Number(x.value)>(Number(x.min)+Number(x.max))/2)?x.min:x.max;
                for(let e of ['input','change'])x.dispatchEvent(new Event(e,{bubbles:true}))}""")
            effects.append(snap(40)["h"] != ctrl["h"])
        out["effects"] = effects
        checks["sliders"] = sum(effects) >= 2 and out["repeatable"]
        p.set_viewport_size(dict(width=390, height=844))
        fresh()
        cell = snap(30)
        checks["mobile"] = cell["overflow"] <= 2
        p.screenshot(path=str(output / "mobile.png"), full_page=True, timeout=6000)
        checks["runtime"] = not errors and not any(
            x.get("error") for x in (s0, s, t, cell)
        )
        checks["offline"] = not external
        out["screen"] = all(checks.values())
    except Exception as exc:
        out["failure"] = str(exc)[:600]
        out["screen"] = False
    finally:
        ctx.close()
    return out


def main(paths):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="chrome", headless=True, chromium_sandbox=True
        )
        for filename in paths:
            f = Path(filename)
            result = json.loads(f.read_text())
            base = Path(result["artifact"]) if "artifact" in result else f.parent
            for part in ("original", "work"):
                dest = base / ("review-" + part)
                dest.mkdir(exist_ok=True)
                ws = base / part
                out = (
                    inspect(browser, ws, dest, part == "work")
                    if (ws / "index.html").is_file()
                    else {"screen": False, "failure": "missing index.html"}
                )
                target = dest / "result.json"
                if target.exists() and not (dest / "initial.json").exists():
                    (dest / "initial.json").write_bytes(target.read_bytes())
                target.write_text(json.dumps(out, indent=2))
                print(
                    f.parent.parent.parent.name,
                    part,
                    out.get("checks"),
                    out.get("failure"),
                    out.get("errors"),
                    flush=True,
                )
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1:])
