"""Extra G1 test. Measure actual canvas centers at the stable vertical equilibrium."""

import hashlib
import json
from pathlib import Path
import sys
from tree_browser import BOOT, sync_playwright
from tree_scores import OUT, load

SAMPLE = """() => {
  const v = typeof state === 'object' ? state : S;
  Object.assign(v, {th1:0, th2:0, w1:0, w2:0});
  const points=[];
  const proto=CanvasRenderingContext2D.prototype, arc=proto.arc;
  proto.arc=function(x,y,...tail) {
    const loc=new DOMPoint(x,y).matrixTransform(this.getTransform());
    points.push([loc.x,loc.y]);
    return arc.call(this,x,y,...tail);
  };
  try { draw(); } finally { proto.arc=arc; }
  return points;
}"""


def probe(browser, f):
    script = f.read_bytes()
    context = browser.new_context(
        viewport=dict(width=1280, height=880),
        service_workers="block",
        accept_downloads=False,
        permissions=[],
    )
    try:
        target = "https://task.invalid/index.html"
        context.route(
            "**/*",
            lambda route: (
                route.fulfill(body=script, content_type="text/html")
                if route.request.url == target
                else route.abort()
            ),
        )
        context.route_web_socket("**/*", lambda socket: socket.close())
        page = context.new_page()
        page.set_default_timeout(5000)
        page.on("dialog", lambda d: d.dismiss())
        page.add_init_script(BOOT)
        page.goto(target)
        centers = page.evaluate(SAMPLE)
        assert len(centers) == 3, centers
        (x, y), (a, b), (c, d) = centers
        return dict(
            source=hashlib.sha256(script).hexdigest(),
            centers=centers,
            down=bool(y < b < d and max(abs(a - x), abs(c - x)) < 1e-5),
        )
    finally:
        context.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome", headless=True, chromium_sandbox=True
        )
        receipts = {}
        for name in sys.argv[1:]:
            root = OUT / name / "seed73/G1_Creative_Animation"
            if (root / "result.json").exists():
                folder = Path(load(root / "result.json")["artifact"])
            else:
                folder = next(root.glob("*/work/index.html")).parents[1]
            for part in ("original", "work"):
                path = folder / part / "index.html"
                if path.exists():
                    result = probe(browser, path)
                    receipts[name + "/" + part] = result
                    print(name, part, result)
        browser.close()
    (OUT / "live/vertical.json").write_text(json.dumps(receipts, indent=1))
