---
name: cale-product
description: >-
  Use this skill when building, designing, reviewing, or demoing the Cale local
  AI runtime, desktop/web apps, installer, chat UI, or brand screens. Encodes
  enduring Cale product architecture, UX rules, licensing constraints, and the
  Carrot-in-sunglasses brand identity.
---

# Cale Product & Brand Guide

## 1. Product Vision & Success Equation
Cale is **one shared local AI runtime** that a consumer downloads once. After install it is invisible: any app built for Cale works on that computer immediately, with no per-app model downloads, no sign-up, and no cloud fees.

**Success equation (judge every design by this):**
> `(app types that work well) × (consumer environments each one runs in)`

- **Write once, run everywhere:** Apps state relative goals (e.g., *"first word in about a second"*); Cale picks the right size per computer and per call. Apps never hard-code hardware logic.
- **Same feel everywhere:** The app should feel equally responsive on a new Mac and an older laptop; only the intelligence level shifts smoothly to match the computer.

## 2. Non-Negotiable UX & Architecture Rules
- **Never bundle Cale inside an app:** Cale is a shared system install; an app is a lightweight client calling Cale over plain HTTP (`docs/API.md`).
- **Consumers never see tech jargon:** No tokens/sec, model sizes, "fitting", Terminal commands, localhost URLs, address bars, console windows, or even the word "model" in consumer screens. If a consumer screen looks technical, it failed.
- **No commands in demos:** The presenter types nothing; anything requiring a terminal command is a product gap to fix.
- **Cale Hub is developer-only:** Never show developer diagnostics to consumers or in consumer demos.
- **Real native app feel:** Cale has its own windows and chat (AnythingLLM, MIT license, rebranded as Cale — never strip Open WebUI branding since its license caps brand removal at 50 users).
- **Never block window startup on AI loading:** Opening Cale or an app is instant; messages sent while the model warms up wait cleanly with a friendly indicator.
- **Machine-independent engineering (`docs/PRINCIPLES.md`):** Measure this computer once at install (`cale tune`), never hard-code machine-specific constants (`docs/CONSTANTS.md`), never silently make behavior-changing trade-offs per machine, return clear errors on unsupported fields, and refuse configurations predicted to crash/freeze the computer.
- **Prototype note:** Gemma 3n is the current prototype model; the long-term engine is our calculated Matryoshka/neuron-tree model so logic must never hard-code a fixed size or layer count.

## 3. Brand Identity (`cale/brand/README.md`)
- **Look & vibe:** Cartoony, warm, and down-to-earth (never sci-fi or "supertech").
- **Mascot:** A carrot in sunglasses (`cale/brand/carrot.svg`, `carrot.png`). The old green kale look is retired.
- **Palette:**
  - Carrot `#f58a1f` (primary buttons, progress bar, links — always pair with Outline Brown text, never white).
  - Outline Brown `#3b2314` (text and thick cartoon outlines).
  - Cream `#fff1d6` (backgrounds).
  - Sky `#8fd3f4` (app icons, soft accents).
  - Leaf `#4aa34f` (carrot leaves only, never a theme color).
  - Soil `#8a5a3b` (setup ground) & Ink `#1b1722` (sunglasses).
- **Voice:** Short, warm, plain English (*"Planting Cale"*, *"You are all set"*).
- **Scope:** Applies to Cale's own screens and chat only; third-party apps keep their own look.

## 4. Verification & Browser Checks
- For any live web app, local UI preview, or download/install flow check, use Antigravity's built-in `browser` subagent (never curl/scrape or legacy external browser tools).
- Reference docs: `docs/PRINCIPLES.md`, `docs/API.md`, `docs/CONSTANTS.md`, `cale/README.md`, `demo/README.md`.
