# Demos & Check-Ins — Agent Reference

## Contents

- `demos/topia-minus/` — Self-contained HTML/Three.js/canvas animation and automated video renderer:
  - `index.html`, `film.js`, `sculpture.js`, `brand/`, `vendor/` — Visual scenes and assets.
  - `render.py`, `score.py`, `finish.py`, `check.py` — Frame capture, synthesized soundtrack, muxing, and QA scripts.
- `demos/checkins/week1/` — `explainer.html`, `make_audio.py`, `render_video.py`, `cale_week1_explainer.mp4`.
- `demos/checkins/week2/` — `render_week2_chart.py`, `week2_reasoning_core_chart.png`.
- `demos/checkins/week3/` — `explainer.html`, `make_audio.py`, `render_video.py`, `cale_week3_explainer.mp4`.

## Media Hygiene Rules

- Keep source code (`*.html`, `*.js`, `*.py`, small `*.png` charts, and compact `<10 MB` Discord-sized MP4s) tracked.
- Never commit uncompressed `.wav` renders, `>100 MB` full-res `.mp4` masters, `.zip` source bundles, or `qa/` frame dumps—all are ignored by root `.gitignore`.
- Every numeric claim shown in a demo or check-in must match verified JSON/transcript evidence from `labs/`.
