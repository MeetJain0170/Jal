# JalDrishti — Frontend Design Specification (`DESIGN.md`)

Structured using principles from **[pbakaus/impeccable](https://github.com/pbakaus/impeccable)** and **[Leonxlnx/taste-skill](https://github.com/Leonxlnx/taste-skill)** (`design-taste-frontend`).

---

## 1. Design Dials (`taste-skill`)

| Dial | Setting | Rationale |
|---|---|---|
| `DESIGN_VARIANCE` | **7 / 10** | Editorial asymmetric header + primary Before/After comparison centerpiece followed by structured uneven telemetry pairs (never 3-identical-card templates). |
| `MOTION_INTENSITY` | **4 / 10** | Calm, instrument-grade micro-interactions only (comparison scrubber, crisp tab transitions, progress sweep, subtle radar/sonar ring while inferring). Zero bobbing cards, zero decorative creature-canvas distraction. Respects `prefers-reduced-motion`. |
| `VISUAL_DENSITY` | **5 / 10** | Precision oceanographic workstation: generous breathing room around visual imagery, tight tabular-numeral (`tabular-nums`) readouts for metrics. |

---

## 2. Substrate & Color Tokens (Single Accent Lock + WCAG AA ≥ 4.5:1)

- **Substrate**: Deep abyssal slate-navy (tinted cool neutral, zero purple/violet gradients, depth via surface elevation steps + 1px hairlines instead of heavy neon glows).
  - `--bg-canvas: #060d14` (page substrate)
  - `--bg-surface: #0b1621` (primary panels)
  - `--bg-elevated: #102030` (interactive wells, sub-cells, hover states)
  - `--border-subtle: rgba(168, 206, 228, 0.11)`
  - `--border-strong: rgba(168, 206, 228, 0.22)`
- **Single Primary Accent** (saturation < 75%, reserved for active states, scrubber handle, focus rings, primary CTA):
  - `--accent: #2dd4bf` (bioluminescent seafoam teal)
  - `--accent-soft: rgba(45, 212, 191, 0.12)`
- **Semantic Status Colors** (used *strictly* for operational alert levels & RGB optical attenuation):
  - Nominal / Green: `#34d399`
  - Caution / Yellow: `#fbbf24`
  - Threat / Red: `#f87171`
- **Accessible Ink Hierarchy** (all ≥ 4.5:1 against `#0b1621`):
  - `--ink-1: #edf5f9` (~16.2:1)
  - `--ink-2: #a3bccd` (~8.9:1)
  - `--ink-3: #7c9cb2` (~5.8:1 — passes WCAG AA!)

---

## 3. Typography System (Anti-Inter)

- **Display / Headings**: `'Space Grotesk', sans-serif` — geometric precision, tight display tracking (`-0.03em`), strong scale contrast against body copy.
- **UI Body**: `'IBM Plex Sans', sans-serif` — scientific-instrument clarity, zero italic-everywhere clutter.
- **Telemetry / Metrics / Code**: `'JetBrains Mono', monospace` with `font-variant-numeric: tabular-nums` so numbers (PSNR, SSIM, UIQM, confidence %, visibility m) align cleanly without jitter.

---

## 4. Spatial Thesis & Anti-Slop Checklist (`impeccable`)

1. **Images are the hero**: The Before/After interactive comparison slider takes primary full-width billing right below the pipeline strip, with an instant toggle between **Hybrid AI U-Net** and **Classical OpenCV** plus a **Split View / Side-by-Side** toggle.
2. **Zero card-inside-card nesting**: Flat hairline-divided sections inside panels rather than nested rounded glass boxes.
3. **Zero floating/bobbing UI**: Removed all infinite `float-a/b/c` keyframe animations on cards/nav/hero and removed the 5 competing canvas loops (duplicate inline script + `animation.js`).
4. **Zero dead code / `!important` hacks**: All styles live cleanly in `static/css/styles.css`; zero inline `<style>` dumps or `if (false)` legacy blocks.
5. **Zero-friction portfolio experience**: 3 curated underwater sample scenes right inside the intake panel allow 1-click live testing from LinkedIn or a personal website, with toast feedback on every action.
