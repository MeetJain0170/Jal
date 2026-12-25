# JalDrishti | Frontend Design Specification (`DESIGN.md`)

Structured using principles from **[pbakaus/impeccable](https://github.com/pbakaus/impeccable)**, **[Leonxlnx/taste-skill](https://github.com/Leonxlnx/taste-skill)** (`design-taste-frontend`), and **[Basic Color Theory for Web Developers](https://dev.to/nikacodes/basic-color-theory-for-web-developers-15a0)** (`@nikacodes`).

---

## 1. Design Dials (`taste-skill`)

| Dial | Setting | Rationale |
|---|---|---|
| `DESIGN_VARIANCE` | **7 / 10** | Asymmetric editorial Home intake unifying Image, Video, and Live ROV Webcam over uneven telemetry pairs. |
| `MOTION_INTENSITY` | **4 / 10** | Calm instrument-grade micro-interactions (spring tab feedback, split scrubber, full-screen drop veil, `requestVideoFrameCallback` 60fps canvas HUD). Respects `prefers-reduced-motion`. |
| `VISUAL_DENSITY` | **5 / 10** | Precision oceanographic workstation with `tabular-nums` alignment and collapsible secondary panels on mobile. |

---

## 2. 60-30-10 Split-Complementary Deep Ocean HSL System

| Proportion | Hue & Token Ladder | Usage |
|---|---|---|
| **60% Dominant** | **Abyssal Ocean (`207°`)** — `hsl(207, 54%, 5%)` | Page canvas, bathymetric substrate, media wells |
| **30% Structural** | **Stepped Ocean Slate (`207°`)** — `L: 7% / 9% / 13%`, hairline borders `hsla(204, 48%, 78%, 0.12 / 0.24)` | Panels, topbar, metric strips, controls |
| **~7% Primary Accent** | **Bioluminescent Seafoam Teal (`173°`)** — `hsl(173, 66%, 50%)` | Active states, scrubber dividers, optical metrics, confirmed detections |
| **~3% Split-Complement** | **Warm Reef Coral-Amber (`22°`)** — `hsl(22, 86%, 60%)` | High-focus CTAs (`Choose Image or Video`, `New Media`), drag-drop halo, `VIDEO · 5S` card badge, Live Feed status |

All ink tokens (`--ink-1`, `--ink-2`, `--ink-3`) meet **WCAG AA (>= 4.5:1)** contrast against `--bg-surface`, and operational alerts always pair color with explicit badges/labels.

---

## 3. Adaptive Responsive Matrix

- **Desktop / Ultrawide (`>= 1200px`):** 2-column asymmetric intake, full-width interactive Before/After stage, 7-column metric strip, `1.25fr / 1fr` Detection & Telemetry row.
- **Laptop / Tablet (`768px - 1199px`):** Single-column intake with 4-across unified sample cards, 4-column metric grid, stacked full-width detection canvas.
- **Mobile (`<= 767px`, verified to `360px`):** 44×44px touch targets on buttons & scrubbers (`touch-action: none`), collapsible secondary accordions (`Depth`, `Water Optics`, `AI Brief`, `Swimlanes`) so Restoration + Pixel-Mask Detection sit above the fold, and a sticky bottom quick-action dock.
