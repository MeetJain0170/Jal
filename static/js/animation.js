/**
 * animation.js | Bathymetric Contours + Interactive Marine Life
 * ─────────────────────────────────────────────────────────────────────────────
 * Single 30fps-capped requestAnimationFrame loop driving:
 *   • Subtle bathymetric depth contour lines
 *   • Cute interactive marine creatures (fish, jellyfish, manta, shark, school, octopus)
 *     with cursor-flee physics, parallax depth layers, and rising bubble trails
 *
 * Automatically pauses when the browser tab is hidden and respects
 * prefers-reduced-motion. Toggleable via window.setMarineBgEnabled(bool).
 * ─────────────────────────────────────────────────────────────────────────────
 */

export function initAnimation() {
  const canvas = document.getElementById('bathymetry-canvas');
  if (!canvas) return;

  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let creaturesEnabled = !prefersReduced;
  window.setMarineBgEnabled = (enabled) => {
    creaturesEnabled = Boolean(enabled);
  };
  window.isMarineBgEnabled = () => creaturesEnabled;

  let width = 0;
  let height = 0;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  resize();
  window.addEventListener('resize', resize, { passive: true });

  const cursor = { x: width * 0.5, y: height * 0.5 };
  window.addEventListener('mousemove', (e) => {
    cursor.x = e.clientX;
    cursor.y = e.clientY;
  }, { passive: true });

  /* ── Helpers ── */
  const lerp = (a, b, t) => a + (b - a) * t;
  function lighten(hex, amt) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${Math.min(255, r + amt)},${Math.min(255, g + amt)},${Math.min(255, b + amt)},1)`;
  }

  /* ── Bubble Pool ── */
  const POOL_SIZE = 70;
  function makeBubble(ambient) {
    return {
      active: true,
      ambient,
      x: Math.random() * (width || 1440),
      y: ambient ? Math.random() * (height || 900) : 0,
      r: ambient ? 1 + Math.random() * 2.4 : 0.6 + Math.random() * 1.5,
      speed: ambient ? 0.25 + Math.random() * 0.45 : 0.45 + Math.random() * 0.55,
      drift: (Math.random() - 0.5) * 0.25,
      alpha: ambient ? 0.06 + Math.random() * 0.14 : 0.16 + Math.random() * 0.18,
      life: ambient ? Infinity : 1200 + Math.random() * 800,
      born: performance.now(),
      wobble: Math.random() * Math.PI * 2,
      wobbleSpeed: 0.02 + Math.random() * 0.02,
    };
  }
  const bubbles = Array.from({ length: POOL_SIZE }, () => makeBubble(true));

  function spawnFishBubble(x, y, size) {
    const b = bubbles.find(item => !item.active || (!item.ambient && performance.now() - item.born > item.life));
    if (!b) return;
    Object.assign(b, {
      active: true,
      ambient: false,
      x,
      y,
      r: 0.6 + size * 0.03,
      speed: 0.4 + Math.random() * 0.5,
      drift: (Math.random() - 0.5) * 0.35,
      alpha: 0.22,
      life: 1100 + Math.random() * 700,
      born: performance.now(),
      wobble: Math.random() * Math.PI * 2,
      wobbleSpeed: 0.03,
    });
  }

  /* ── Creature Primitives (anatomically detailed & bioluminescent) ── */
  const PALETTES = {
    fish:      ['#1e96b8', '#1582a2', '#20a8a8', '#179bb0', '#2aa8bc'],
    jellyfish: ['#2dd4bf', '#38bdf8', '#22d3ee', '#67e8f9'],
    manta:     ['#145e7d', '#114d69', '#196f91'],
    shark:     ['#285b75', '#214c63', '#2e6782'],
    school:    ['#22b8cf', '#1ea4bd', '#32c5d8'],
    octopus:   ['#4c62a8', '#3c5496', '#5668ad'],
  };

  const LAYER_PROPS = [
    { alphaScale: 0.45, speedScale: 0.65, sizeScale: 0.62 },
    { alphaScale: 0.72, speedScale: 0.85, sizeScale: 0.85 },
    { alphaScale: 0.94, speedScale: 1.0,  sizeScale: 1.02 },
  ];

  function drawFish(x, y, size, color, facingLeft, alpha, phase, tilt) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y);
    if (facingLeft) ctx.scale(-1, 1);
    ctx.rotate(tilt * (facingLeft ? -1 : 1));

    const tailSweep = Math.sin(phase * 1.15) * size * 0.24;
    const finFlutter = Math.sin(phase * 1.4) * size * 0.06;

    // Forked caudal (tail) fin
    ctx.beginPath();
    ctx.moveTo(-size * 0.48, 0);
    ctx.quadraticCurveTo(-size * 0.72, -size * 0.14 + tailSweep * 0.5, -size * 0.98, -size * 0.30 + tailSweep);
    ctx.quadraticCurveTo(-size * 0.80, tailSweep * 0.35, -size * 0.76, tailSweep * 0.2);
    ctx.quadraticCurveTo(-size * 0.80, tailSweep * 0.35, -size * 0.96, size * 0.28 + tailSweep);
    ctx.quadraticCurveTo(-size * 0.72, size * 0.14 + tailSweep * 0.5, -size * 0.48, 0);
    ctx.closePath();
    ctx.fillStyle = lighten(color, 10);
    ctx.globalAlpha = alpha * 0.82;
    ctx.fill();
    ctx.globalAlpha = alpha;

    // Dorsal fin
    ctx.beginPath();
    ctx.moveTo(-size * 0.16, -size * 0.20);
    ctx.quadraticCurveTo(size * 0.04, -size * 0.44, size * 0.22, -size * 0.20);
    ctx.closePath();
    ctx.fillStyle = lighten(color, 26);
    ctx.fill();

    // Anal fin
    ctx.beginPath();
    ctx.moveTo(-size * 0.26, size * 0.15);
    ctx.quadraticCurveTo(-size * 0.14, size * 0.30, -size * 0.02, size * 0.18);
    ctx.closePath();
    ctx.fillStyle = lighten(color, 18);
    ctx.fill();

    // Streamlined fusiform body (Bezier silhouette)
    const bodyGrad = ctx.createLinearGradient(0, -size * 0.24, 0, size * 0.24);
    bodyGrad.addColorStop(0, lighten(color, 40));
    bodyGrad.addColorStop(0.45, color);
    bodyGrad.addColorStop(1, lighten(color, -18));

    ctx.beginPath();
    ctx.moveTo(size * 0.56, 0); // snout
    ctx.bezierCurveTo(size * 0.42, -size * 0.22, size * 0.02, -size * 0.28, -size * 0.52, -size * 0.04);
    ctx.lineTo(-size * 0.52, size * 0.04);
    ctx.bezierCurveTo(size * 0.02, size * 0.28, size * 0.42, size * 0.22, size * 0.56, 0);
    ctx.closePath();
    ctx.fillStyle = bodyGrad;
    ctx.fill();

    // Iridescent lateral sheen & subtle reef bands
    ctx.save();
    ctx.clip();
    ctx.fillStyle = 'rgba(220, 250, 255, 0.10)';
    ctx.beginPath();
    ctx.ellipse(size * 0.08, size * 0.03, size * 0.36, size * 0.09, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = 'rgba(0, 20, 35, 0.16)';
    ctx.lineWidth = Math.max(1, size * 0.045);
    [-0.18, -0.02, 0.14].forEach((bx) => {
      ctx.beginPath();
      ctx.moveTo(size * bx, -size * 0.26);
      ctx.quadraticCurveTo(size * (bx - 0.04), 0, size * bx, size * 0.26);
      ctx.stroke();
    });
    ctx.restore();

    // Pectoral fin
    ctx.beginPath();
    ctx.moveTo(size * 0.18, size * 0.05);
    ctx.quadraticCurveTo(size * 0.02, size * 0.24 + finFlutter, -size * 0.04, size * 0.14 + finFlutter);
    ctx.closePath();
    ctx.fillStyle = lighten(color, 30);
    ctx.globalAlpha = alpha * 0.78;
    ctx.fill();
    ctx.globalAlpha = alpha;

    // Gill operculum arc
    ctx.beginPath();
    ctx.arc(size * 0.22, 0, size * 0.14, -0.8, 0.9);
    ctx.strokeStyle = 'rgba(0, 20, 35, 0.35)';
    ctx.lineWidth = Math.max(0.8, size * 0.022);
    ctx.stroke();

    // Realistic eye (iris + pupil + highlight)
    ctx.beginPath();
    ctx.arc(size * 0.36, -size * 0.04, size * 0.068, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(200, 240, 250, 0.78)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(size * 0.37, -size * 0.04, size * 0.044, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(2, 12, 22, 0.95)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(size * 0.385, -size * 0.055, size * 0.018, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.fill();

    ctx.restore();
  }

  function drawJellyfish(x, y, size, color, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    // Authentic swimming pulse: quick contraction, slow graceful glide
    const pulse = Math.sin(phase * 0.85);
    const bellW = size * (0.52 - pulse * 0.07);
    const bellH = size * (0.40 + pulse * 0.06);
    const bob = -pulse * size * 0.07;
    ctx.translate(x, y + bob);

    // Soft bioluminescent aura
    const aura = ctx.createRadialGradient(0, -bellH * 0.25, size * 0.05, 0, 0, size * 0.95);
    aura.addColorStop(0, 'rgba(45, 212, 191, 0.16)');
    aura.addColorStop(0.55, 'rgba(56, 189, 248, 0.06)');
    aura.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(0, 0, size * 0.95, 0, Math.PI * 2);
    ctx.fill();

    // Marginal tentacles (10 fine trailing filaments behind bell)
    for (let i = 0; i < 10; i++) {
      const frac = i / 9 - 0.5;
      const tx = frac * bellW * 1.75;
      const len = size * (0.88 + Math.sin(i * 1.9) * 0.28);
      const w1 = Math.sin(phase * 0.9 + i * 0.7) * size * 0.14;
      const w2 = Math.sin(phase * 0.9 + i * 0.7 - 1.3) * size * 0.22;
      ctx.beginPath();
      ctx.moveTo(tx, bellH * 0.06);
      ctx.bezierCurveTo(
        tx + w1, len * 0.35,
        tx + w2, len * 0.70,
        tx + w2 * 1.15, len
      );
      ctx.strokeStyle = lighten(color, 45);
      ctx.lineWidth = (i % 2 === 0) ? 1.1 : 0.7;
      ctx.globalAlpha = alpha * (0.32 + (1 - Math.abs(frac)) * 0.25);
      ctx.stroke();
    }

    // 4 ruffled central oral arms (ribbon-like, thicker & brighter)
    for (let i = 0; i < 4; i++) {
      const ox = (i - 1.5) * bellW * 0.26;
      const armLen = size * (0.68 + (i % 2) * 0.14);
      const sw1 = Math.sin(phase + i * 1.1) * size * 0.12;
      const sw2 = Math.cos(phase * 0.8 + i * 1.4) * size * 0.16;
      ctx.beginPath();
      ctx.moveTo(ox, bellH * 0.04);
      ctx.bezierCurveTo(ox + sw1, armLen * 0.38, ox - sw2, armLen * 0.72, ox + sw2 * 0.6, armLen);
      ctx.strokeStyle = lighten(color, 70);
      ctx.lineWidth = Math.max(1.6, size * 0.055);
      ctx.lineCap = 'round';
      ctx.globalAlpha = alpha * 0.52;
      ctx.stroke();
    }

    // Translucent bell umbrella dome with scalloped rim
    ctx.globalAlpha = alpha;
    const bellGrad = ctx.createRadialGradient(0, -bellH * 0.35, bellW * 0.08, 0, 0, bellW * 1.15);
    bellGrad.addColorStop(0, 'rgba(210, 252, 255, 0.55)');
    bellGrad.addColorStop(0.45, lighten(color, 35));
    bellGrad.addColorStop(0.85, color);
    bellGrad.addColorStop(1, 'rgba(14, 70, 100, 0.25)');

    ctx.beginPath();
    ctx.moveTo(-bellW, 0);
    ctx.bezierCurveTo(-bellW * 0.95, -bellH * 1.25, bellW * 0.95, -bellH * 1.25, bellW, 0);
    // Scalloped lower margin
    const scallops = 6;
    for (let s = scallops; s >= 1; s--) {
      const xStart = -bellW + ((2 * bellW) * s) / scallops;
      const xEnd = -bellW + ((2 * bellW) * (s - 1)) / scallops;
      const xMid = (xStart + xEnd) * 0.5;
      ctx.quadraticCurveTo(xMid, bellH * 0.16, xEnd, 0);
    }
    ctx.closePath();
    ctx.globalAlpha = alpha * 0.72;
    ctx.fillStyle = bellGrad;
    ctx.fill();

    // Glowing rim edge
    ctx.strokeStyle = 'rgba(180, 250, 255, 0.55)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Inner glowing clover gonads (classic moon-jellyfish detail)
    ctx.globalAlpha = alpha * 0.55;
    [-0.18, 0.18].forEach((gx) => {
      ctx.beginPath();
      ctx.ellipse(bellW * gx, -bellH * 0.42, bellW * 0.13, bellH * 0.16, gx * 1.4, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(220, 255, 252, 0.7)';
      ctx.fill();
    });

    // Specular dome highlight
    ctx.globalAlpha = alpha * 0.38;
    ctx.beginPath();
    ctx.ellipse(-bellW * 0.25, -bellH * 0.62, bellW * 0.28, bellH * 0.12, -0.35, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    ctx.restore();
  }

  function drawManta(x, y, size, color, facingLeft, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y + Math.sin(phase * 0.55) * size * 0.05);
    if (facingLeft) ctx.scale(-1, 1);

    // Traveling wing wave from root to tip
    const wingUp = Math.sin(phase * 0.9) * size * 0.18;
    const tipLag = Math.sin(phase * 0.9 - 0.7) * size * 0.22;

    // Long whip tail
    ctx.beginPath();
    ctx.moveTo(-size * 0.48, 0);
    ctx.quadraticCurveTo(-size * 0.88, size * 0.06, -size * 1.32, size * 0.01);
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.4, size * 0.038);
    ctx.lineCap = 'round';
    ctx.stroke();

    // Main sweeping pectoral wings + cephalic lobes (horns)
    const bg = ctx.createRadialGradient(size * 0.08, 0, 0, 0, 0, size * 0.85);
    bg.addColorStop(0, lighten(color, 38));
    bg.addColorStop(0.6, color);
    bg.addColorStop(1, lighten(color, -14));

    ctx.beginPath();
    // Mouth & cephalic horns
    ctx.moveTo(size * 0.62, -size * 0.08);
    ctx.quadraticCurveTo(size * 0.76, -size * 0.16, size * 0.72, -size * 0.05);
    // Upper wing
    ctx.bezierCurveTo(size * 0.38, -size * 0.22, size * 0.05, -size * 0.68 + wingUp, -size * 0.18, -size * 0.64 + tipLag);
    ctx.bezierCurveTo(-size * 0.34, -size * 0.36 + wingUp * 0.5, -size * 0.42, -size * 0.10, -size * 0.56, 0);
    // Lower wing
    ctx.bezierCurveTo(-size * 0.42, size * 0.10, -size * 0.34, size * 0.36 - wingUp * 0.5, -size * 0.18, size * 0.64 - tipLag);
    ctx.bezierCurveTo(size * 0.05, size * 0.68 - wingUp, size * 0.38, size * 0.22, size * 0.72, size * 0.05);
    ctx.quadraticCurveTo(size * 0.76, size * 0.16, size * 0.62, size * 0.08);
    ctx.quadraticCurveTo(size * 0.54, 0, size * 0.62, -size * 0.08);
    ctx.closePath();
    ctx.fillStyle = bg;
    ctx.fill();

    // Pale dorsal shoulder markings
    ctx.fillStyle = 'rgba(200, 240, 255, 0.14)';
    ctx.beginPath();
    ctx.ellipse(size * 0.18, -size * 0.14, size * 0.22, size * 0.07, -0.3, 0, Math.PI * 2);
    ctx.ellipse(size * 0.18, size * 0.14, size * 0.22, size * 0.07, 0.3, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  function drawShark(x, y, size, color, facingLeft, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y + Math.sin(phase * 0.45) * size * 0.025);
    if (facingLeft) ctx.scale(-1, 1);

    const sw = Math.sin(phase * 1.25) * size * 0.14;

    // Swept pectoral fins (behind body)
    ctx.beginPath();
    ctx.moveTo(size * 0.18, size * 0.11);
    ctx.quadraticCurveTo(size * 0.04, size * 0.44, -size * 0.14, size * 0.42);
    ctx.quadraticCurveTo(-size * 0.02, size * 0.22, size * 0.02, size * 0.14);
    ctx.closePath();
    ctx.fillStyle = lighten(color, -10);
    ctx.fill();

    // Tall curved dorsal fin
    ctx.beginPath();
    ctx.moveTo(size * 0.02, -size * 0.16);
    ctx.bezierCurveTo(size * 0.06, -size * 0.54, size * 0.22, -size * 0.54, size * 0.32, -size * 0.17);
    ctx.closePath();
    ctx.fillStyle = lighten(color, 8);
    ctx.fill();

    // Secondary dorsal & anal fins
    ctx.beginPath();
    ctx.moveTo(-size * 0.44, -size * 0.08);
    ctx.lineTo(-size * 0.52, -size * 0.20);
    ctx.lineTo(-size * 0.34, -size * 0.10);
    ctx.closePath();
    ctx.fill();

    // Heterocercal caudal tail (longer upper lobe)
    ctx.beginPath();
    ctx.moveTo(-size * 0.64, 0);
    ctx.quadraticCurveTo(-size * 0.86, -size * 0.20 + sw * 0.6, -size * 1.06, -size * 0.36 + sw);
    ctx.quadraticCurveTo(-size * 0.88, -size * 0.08 + sw * 0.3, -size * 0.84, sw * 0.2);
    ctx.quadraticCurveTo(-size * 0.90, size * 0.14 + sw * 0.4, -size * 0.96, size * 0.22 + sw);
    ctx.quadraticCurveTo(-size * 0.78, size * 0.10 + sw * 0.3, -size * 0.64, 0);
    ctx.closePath();
    ctx.fillStyle = lighten(color, 10);
    ctx.fill();

    // Counter-shaded hydrodynamic shark body
    const bodyGrad = ctx.createLinearGradient(0, -size * 0.24, 0, size * 0.22);
    bodyGrad.addColorStop(0, lighten(color, -8));
    bodyGrad.addColorStop(0.55, color);
    bodyGrad.addColorStop(0.75, 'rgba(185, 220, 232, 0.85)');
    bodyGrad.addColorStop(1, 'rgba(210, 235, 242, 0.9)');

    ctx.beginPath();
    ctx.moveTo(size * 0.78, 0);
    ctx.bezierCurveTo(size * 0.54, -size * 0.22, -size * 0.12, -size * 0.24, -size * 0.68, -size * 0.04);
    ctx.lineTo(-size * 0.68, size * 0.04);
    ctx.bezierCurveTo(-size * 0.12, size * 0.20, size * 0.54, size * 0.17, size * 0.78, 0);
    ctx.closePath();
    ctx.fillStyle = bodyGrad;
    ctx.fill();

    // 5 subtle gill slits
    ctx.strokeStyle = 'rgba(0, 15, 28, 0.35)';
    ctx.lineWidth = Math.max(0.8, size * 0.018);
    for (let g = 0; g < 5; g++) {
      const gx = size * (0.28 + g * 0.035);
      ctx.beginPath();
      ctx.moveTo(gx, -size * 0.05);
      ctx.lineTo(gx - size * 0.01, size * 0.07);
      ctx.stroke();
    }

    // Eye
    ctx.beginPath();
    ctx.arc(size * 0.54, -size * 0.045, size * 0.032, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(2, 10, 18, 0.92)';
    ctx.fill();

    ctx.restore();
  }

  function drawSchool(cx, cy, color, facingLeft, alpha, phase, tilt) {
    [[0, 0, 1], [48, -16, 0.9], [48, 18, 0.9], [96, 0, 0.85], [96, -30, 0.8], [96, 32, 0.8]]
      .forEach(([ox, oy, sc], i) => {
        const waveY = Math.sin(phase + i * 0.4) * 4;
        drawFish(cx + (facingLeft ? ox : -ox), cy + oy + waveY, 15 * sc, color, facingLeft, alpha * 0.85, phase + i * 0.25, tilt * 0.5);
      });
  }

  function drawOctopus(x, y, size, color, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    const pulse = Math.sin(phase * 0.55);
    ctx.translate(x, y + pulse * size * 0.06);

    // 8 tapering curved tentacles with suckers
    for (let i = 0; i < 8; i++) {
      const spread = (i - 3.5) * 0.24;
      const sway = Math.sin(phase + i * 0.65) * size * 0.16;
      const curl = Math.cos(phase * 0.8 + i * 0.9) * size * 0.12;
      const sx = spread * size * 0.28;
      const sy = size * 0.04;
      const mx = sx + sway;
      const my = size * 0.52;
      const ex = sx + sway * 1.25 + curl;
      const ey = size * 0.96 + Math.sin(phase + i) * size * 0.10;

      // Tapered tentacle polygon
      const w0 = size * 0.085;
      ctx.beginPath();
      ctx.moveTo(sx - w0, sy);
      ctx.quadraticCurveTo(mx - w0 * 0.45, my, ex, ey);
      ctx.quadraticCurveTo(mx + w0 * 0.45, my, sx + w0, sy);
      ctx.closePath();
      ctx.fillStyle = lighten(color, 12 + (i % 2) * 8);
      ctx.fill();

      // Tiny pale suckers along tentacle
      ctx.fillStyle = 'rgba(220, 235, 255, 0.25)';
      for (let k = 1; k <= 4; k++) {
        const t = k / 5;
        const px = (1 - t) * (1 - t) * sx + 2 * (1 - t) * t * mx + t * t * ex;
        const py = (1 - t) * (1 - t) * sy + 2 * (1 - t) * t * my + t * t * ey;
        ctx.beginPath();
        ctx.arc(px, py, size * 0.018 * (1 - t * 0.5), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Bulbous organic mantle
    const mg = ctx.createRadialGradient(-size * 0.1, -size * 0.42, size * 0.05, 0, -size * 0.25, size * 0.62);
    mg.addColorStop(0, lighten(color, 44));
    mg.addColorStop(0.6, color);
    mg.addColorStop(1, lighten(color, -14));

    ctx.beginPath();
    ctx.moveTo(0, -size * 0.68);
    ctx.bezierCurveTo(size * 0.56, -size * 0.56, size * 0.44, -size * 0.04, size * 0.18, size * 0.06);
    ctx.quadraticCurveTo(0, size * 0.10, -size * 0.18, size * 0.06);
    ctx.bezierCurveTo(-size * 0.44, -size * 0.04, -size * 0.56, -size * 0.56, 0, -size * 0.68);
    ctx.closePath();
    ctx.fillStyle = mg;
    ctx.fill();

    // Expressive eyes with horizontal octopus pupils
    [-size * 0.16, size * 0.16].forEach((ex) => {
      ctx.beginPath();
      ctx.ellipse(ex, -size * 0.10, size * 0.075, size * 0.06, 0, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(220, 240, 250, 0.82)';
      ctx.fill();
      ctx.fillStyle = 'rgba(10, 18, 30, 0.92)';
      ctx.fillRect(ex - size * 0.045, -size * 0.112, size * 0.09, size * 0.024);
    });

    ctx.restore();
  }

  function spawnCreature() {
    const types = ['fish', 'fish', 'fish', 'fish', 'jellyfish', 'jellyfish', 'manta', 'shark', 'school', 'octopus'];
    const type = types[Math.floor(Math.random() * types.length)];
    const fromLeft = Math.random() > 0.5;
    const layer = (type === 'shark' || type === 'manta') ? 2 : Math.floor(Math.random() * 3);
    const lp = LAYER_PROPS[layer];
    const baseSize = type === 'shark' ? 58 + Math.random() * 28
      : type === 'manta' ? 48 + Math.random() * 28
      : type === 'octopus' ? 36 + Math.random() * 22
      : type === 'jellyfish' ? 28 + Math.random() * 22
      : type === 'school' ? 20 + Math.random() * 8
      : 22 + Math.random() * 28;
    const size = baseSize * lp.sizeScale;
    const y = (height || 900) * (0.08 + Math.random() * 0.84);
    const speedPx = (24 + Math.random() * 26) * lp.speedScale;
    const dist = (width || 1440) + size * 5;
    const pal = PALETTES[type] || PALETTES.fish;
    return {
      type,
      fromLeft,
      layer,
      y,
      size,
      color: pal[Math.floor(Math.random() * pal.length)],
      alpha: (0.48 + Math.random() * 0.28) * lp.alphaScale,
      startX: fromLeft ? -size * 3 : (width || 1440) + size * 3,
      endX: fromLeft ? (width || 1440) + size * 3 : -size * 3,
      duration: (dist / speedPx) * 1000,
      startTime: performance.now(),
      phase: Math.random() * Math.PI * 2,
      phaseSpeed: 0.025 + Math.random() * 0.035,
      waveAmp: 8 + Math.random() * 18,
      waveFreq: 0.0002 + Math.random() * 0.0003,
      baseSpeed: speedPx,
      px: fromLeft ? -size * 3 : (width || 1440) + size * 3,
      py: y,
      vx: (fromLeft ? 1 : -1) * (speedPx / 30),
      vy: 0,
      targetVx: (fromLeft ? 1 : -1) * (speedPx / 30),
      targetVy: 0,
      tilt: 0,
      fleePhase: 0,
      bubbleTimer: 0,
    };
  }

  const creatures = [];
  for (let i = 0; i < 16; i++) {
    const c = spawnCreature();
    const frac = Math.random();
    c.px = c.startX + (c.endX - c.startX) * frac;
    c.startTime = performance.now() - frac * c.duration;
    creatures.push(c);
  }

  let parallaxX = 0;
  let parallaxY = 0;
  const LINE_COUNT = 6;

  function drawFrame(now) {
    ctx.clearRect(0, 0, width, height);

    // 1. Subtle bathymetric contour lines
    ctx.lineWidth = 1;
    for (let i = 0; i < LINE_COUNT; i++) {
      const ratio = (i + 1) / (LINE_COUNT + 1);
      const baseY = height * (0.14 + ratio * 0.74);
      const alpha = 0.025 + (1 - Math.abs(ratio - 0.5) * 2) * 0.035;
      ctx.beginPath();
      ctx.strokeStyle = `rgba(45, 212, 191, ${alpha.toFixed(3)})`;
      const step = Math.max(28, Math.floor(width / 36));
      for (let x = 0; x <= width + step; x += step) {
        const y = baseY + Math.sin(x * 0.0022 + now * 0.00025 + i * 0.9) * 16;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    if (!creaturesEnabled) return;

    // 2. Rising bubbles
    bubbles.forEach((b) => {
      if (!b.active) return;
      if (!b.ambient) {
        const age = (now - b.born) / b.life;
        if (age >= 1) { b.active = false; return; }
        b.alpha = 0.20 * (1 - age);
      }
      b.y -= b.speed * 1.4;
      b.x += b.drift + Math.sin(b.wobble) * 0.3;
      b.wobble += b.wobbleSpeed;
      if (b.ambient && b.y < -10) { b.y = height + 10; b.x = Math.random() * width; }
      const a = Math.max(0, b.alpha);
      ctx.beginPath();
      ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(120,220,255,${a})`;
      ctx.lineWidth = 0.6;
      ctx.stroke();
    });

    // 3. Interactive marine creatures
    parallaxX = lerp(parallaxX, (cursor.x / Math.max(width, 1) - 0.5) * 16, 0.06);
    parallaxY = lerp(parallaxY, (cursor.y / Math.max(height, 1) - 0.5) * 9, 0.06);
    creatures.sort((a, b) => a.layer - b.layer);

    for (let i = creatures.length - 1; i >= 0; i--) {
      const c = creatures[i];
      const t = (now - c.startTime) / c.duration;
      if (t >= 1) {
        creatures[i] = spawnCreature();
        continue;
      }

      const baseX = c.startX + (c.endX - c.startX) * t;
      const baseY = c.y + Math.sin(now * c.waveFreq) * c.waveAmp;

      const dx = c.px - cursor.x;
      const dy = c.py - cursor.y;
      const dist = Math.hypot(dx, dy) || 1;
      const detectR = c.size * 7;

      if (dist < detectR) {
        const strength = Math.pow(1 - dist / detectR, 1.8) * 3.0;
        c.targetVx = lerp(c.targetVx, (c.fromLeft ? 1 : -1) * (c.baseSpeed / 30) + (dx / dist) * c.baseSpeed * 0.07 * strength, 0.16);
        c.targetVy = lerp(c.targetVy, (dy / dist) * c.baseSpeed * 0.05 * strength, 0.14);
        c.fleePhase = Math.min(1, c.fleePhase + 0.1);
      } else {
        c.targetVx = lerp(c.targetVx, (c.fromLeft ? 1 : -1) * (c.baseSpeed / 30), 0.05);
        c.targetVy = lerp(c.targetVy, 0, 0.04);
        c.fleePhase = Math.max(0, c.fleePhase - 0.03);
      }

      c.vx = lerp(c.vx, c.targetVx, 0.12);
      c.vy = lerp(c.vy, c.targetVy, 0.1);
      const pw = Math.min(1, c.fleePhase * 2);
      c.px = lerp(baseX, c.px + c.vx, pw * 0.32);
      c.py = lerp(baseY, Math.max(height * 0.05, Math.min(height * 0.95, c.py + c.vy)), pw * 0.32);
      c.tilt = lerp(c.tilt, c.vy * 0.02, 0.14);
      c.phase += c.phaseSpeed * (1 + c.fleePhase * 1.4);

      if (c.type === 'fish' || c.type === 'school') {
        c.bubbleTimer++;
        const rate = c.fleePhase > 0.3 ? 4 : 16;
        if (c.bubbleTimer % rate === 0 && Math.random() < 0.55) {
          spawnFishBubble(c.px + (c.fromLeft ? -c.size * 0.55 : c.size * 0.55), c.py, c.size);
        }
      }

      let edgeFade = 1;
      if (t < 0.05) edgeFade = t / 0.05;
      if (t > 0.95) edgeFade = (1 - t) / 0.05;
      const pScale = [0.8, 0.4, 0.15][c.layer];
      const rx = c.px + parallaxX * pScale;
      const ry = c.py + parallaxY * pScale;

      ctx.save();
      ctx.globalAlpha = edgeFade;
      switch (c.type) {
        case 'fish':      drawFish(rx, ry, c.size, c.color, !c.fromLeft, c.alpha, c.phase, c.tilt); break;
        case 'jellyfish': drawJellyfish(rx, ry, c.size, c.color, c.alpha, c.phase); break;
        case 'manta':     drawManta(rx, ry, c.size, c.color, !c.fromLeft, c.alpha, c.phase); break;
        case 'shark':     drawShark(rx, ry, c.size, c.color, !c.fromLeft, c.alpha, c.phase); break;
        case 'school':    drawSchool(rx, ry, c.color, !c.fromLeft, c.alpha, c.phase, c.tilt); break;
        case 'octopus':   drawOctopus(rx, ry, c.size, c.color, c.alpha, c.phase); break;
      }
      ctx.restore();
    }
  }

  drawFrame(performance.now());
  if (prefersReduced) return;

  let lastDraw = 0;
  function tick(now) {
    if (!document.hidden && now - lastDraw >= 33) {
      lastDraw = now;
      drawFrame(now);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
