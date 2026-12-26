# JalDrishti | Frontend Design Specification (`DESIGN.md`)

Structured using principles from **[pbakaus/impeccable](https://github.com/pbakaus/impeccable)**, **[Leonxlnx/taste-skill](https://github.com/Leonxlnx/taste-skill)** (`design-taste-frontend`), **[figma/sds](https://github.com/figma/sds)** (two-tier Primitive -> Semantic token architecture), and **OKLCH + APCA dark-mode color theory**.

---

## 1. Design Dials (`taste-skill`)

| Dial | Setting | Rationale |
|---|---|---|
| `DESIGN_VARIANCE` | **7 / 10** | Asymmetric editorial Home intake unifying Image, Video, and Live ROV Webcam over uneven telemetry pairs. |
| `MOTION_INTENSITY` | **4 / 10** | Calm instrument-grade micro-interactions: sliding segmented-control thumb (`220ms`), ocean-shimmer loading skeletons, split scrubber, and `requestVideoFrameCallback` 60fps HUD. Respects `prefers-reduced-motion`. |
| `VISUAL_DENSITY` | **5 / 10** | Decluttered 4-zone topbar, flattened single-surface intake (no card-in-card borders), `tabular-nums` alignment, and mobile accordions. |

---

## 2. Two-Tier Figma SDS Token System (`static/css/tokens.css`)

- **Tier 1 Primitives (`--jd-p-*`)**: Theme-agnostic OKLCH scales for Abyssal Ocean (`H=225`), Coastal Paper (`H=218`), Bioluminescent Teal (`H=182`), Reef Coral-Amber (`H=42`), 8px spacing rhythm, and `110ms / 180ms / 280ms / 380ms` motion tokens.
- **Tier 2 Semantic Tokens (`--jd-*`)**:
  - **60% Dominant Floor:** `--jd-bg-canvas` (`oklch(14% 0.018 225)` in Abyss; `oklch(97.5% 0.007 218)` in Daylight) — zero pure `#000` smearing.
  - **30% Stepped Elevation Surfaces:** `+4.5% L` per layer (`18% -> 22.5% -> 28%`) with low neutral chroma (`C <= 0.024`).
  - **10% Split-Complementary Accents:** `~7%` Seafoam Teal (`H=182`) + `~3%` Reef Coral-Amber (`H=42`) reserved strictly for primary CTAs, drop halos, and live recording indicators.
  - **Ink & Status:** Soft off-white primary ink (`oklch(92% 0.010 215)`, APCA `Lc >= 75`, zero `#fff` halation) and equal-weight OKLCH status hues (`Green H=155`, `Yellow H=82`, `Red H=24`).

---

## 3. Adaptive Responsive Matrix

- **Desktop / Ultrawide (`>= 1200px`):** 4-zone topbar, 2-column asymmetric intake, full-width interactive Before/After stage, 7-column metric strip, `1.25fr / 1fr` Detection & Telemetry row, inline feedback popover, and Developer Survey Q&A drawer.
- **Laptop / Tablet (`768px - 1199px`):** Single-column intake with 4-across unified sample cards, 4-column metric grid, stacked full-width detection canvas.
- **Mobile (`<= 767px`, verified to `360px`):** 44×44px touch targets (`touch-action: none`), collapsible secondary accordions, and sticky bottom quick-action dock.
