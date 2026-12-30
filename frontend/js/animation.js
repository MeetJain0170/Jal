/**
 * animation.js | Bathymetric Contours + 60fps Vibrant Marine Ecosystem
 * ─────────────────────────────────────────────────────────────────────────────
 * High-efficiency requestAnimationFrame loop running at native display refresh:
 *   - Capped canvas DPR (<=1.5) & zero per-frame gradient/clip allocations
 *   - Pre-baked bioluminescent glow sprite + pre-computed creature color shades
 *   - 32 vibrant reef creatures (tangs, chromis, schools, jellyfish, sea turtles,
 *     manta rays, sharks, octopuses) with delta-time cursor evasion & parallax
 * ─────────────────────────────────────────────────────────────────────────────
 */

export function initAnimation() {
  const canvas = document.getElementById('bathymetry-canvas');
  if (!canvas) return;

  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ctx = canvas.getContext('2d', { alpha: true });
  if (!ctx) return;

  let creaturesEnabled = !prefersReduced;
  window.setMarineBgEnabled = (enabled) => {
    creaturesEnabled = Boolean(enabled);
  };
  window.isMarineBgEnabled = () => creaturesEnabled;

  let width = 0;
  let height = 0;
  const dpr = Math.min(window.devicePixelRatio || 1, 1.5);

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

  let isDaylight = document.documentElement.getAttribute('data-theme') === 'daylight';
  new MutationObserver(() => {
    isDaylight = document.documentElement.getAttribute('data-theme') === 'daylight';
  }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  const cursor = { x: width * 0.5, y: height * 0.5, sx: width * 0.5, sy: height * 0.5, active: false, glow: 0 };

  // Zero-allocation fixed ring buffer for concentric click ripples
  const RIPPLE_POOL = 8;
  const ripples = Array.from({ length: RIPPLE_POOL }, () => ({ active: false, x: 0, y: 0, born: 0, duration: 720, maxR: 150 }));
  let rippleHead = 0;

  window.addEventListener('pointermove', (e) => {
    cursor.x = e.clientX;
    cursor.y = e.clientY;
    cursor.active = true;
  }, { passive: true });

  window.addEventListener('pointerleave', () => {
    cursor.active = false;
  }, { passive: true });

  window.addEventListener('pointerdown', (e) => {
    const cx = e.clientX;
    const cy = e.clientY;
    const now = performance.now();
    cursor.x = cx;
    cursor.y = cy;
    cursor.sx = cx;
    cursor.sy = cy;
    cursor.active = true;

    // Trigger pre-allocated concentric water ripple (0 GC allocations)
    const rp = ripples[rippleHead];
    rippleHead = (rippleHead + 1) % RIPPLE_POOL;
    rp.active = true;
    rp.x = cx;
    rp.y = cy;
    rp.born = now;
    rp.duration = 740;
    rp.maxR = 160;

    // Startle nearby creatures so they bank, whip around, and dart away
    const scareR = 480;
    const scareR2 = scareR * scareR;
    for (let i = 0; i < creatures.length; i++) {
      const c = creatures[i];
      const dx = c.px - cx;
      const dy = c.py - cy;
      const distSq = dx * dx + dy * dy;
      if (distSq < scareR2) {
        const dist = Math.sqrt(distSq) || 1;
        const proximity = Math.pow(1 - dist / scareR, 0.8);
        const burst = (3.8 + proximity * 5.8) * (LAYER_PROPS[c.layer]?.speedScale || 1);
        const inv = 1 / dist;
        const nx = dx * inv;
        const ny = dy * inv;
        c.vx = nx * burst;
        c.vy = ny * burst * 0.82;
        c.targetVx = nx * (burst * 0.72);
        c.targetVy = ny * (burst * 0.56);
        c.facingLeft = c.vx < 0;
        c.scaredUntil = now + 1300 + proximity * 800;
        c.fleePhase = 1;
        if (c.type === 'fish' || c.type === 'school') {
          spawnFishBubble(c.px, c.py, c.size * 1.25);
        }
      }
    }
  }, { passive: true });

  /* ── Helpers & Color Pre-Computation (0 runtime gradient allocations) ── */
  const lerp = (a, b, t) => a + (b - a) * t;
  function shiftHex(hex, amt) {
    const r = Math.max(0, Math.min(255, parseInt(hex.slice(1, 3), 16) + amt));
    const g = Math.max(0, Math.min(255, parseInt(hex.slice(3, 5), 16) + amt));
    const b = Math.max(0, Math.min(255, parseInt(hex.slice(5, 7), 16) + amt));
    return `rgb(${r},${g},${b})`;
  }
  function hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16);
    const g = parseInt(hex.slice(3, 5), 16);
    const b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  // Pre-rendered bioluminescent halo sprite (stamped via fast drawImage)
  const haloCanvas = document.createElement('canvas');
  haloCanvas.width = 96;
  haloCanvas.height = 96;
  const hctx = haloCanvas.getContext('2d');
  if (hctx) {
    const g = hctx.createRadialGradient(48, 48, 4, 48, 48, 48);
    g.addColorStop(0, 'rgba(56, 232, 212, 0.24)');
    g.addColorStop(0.5, 'rgba(56, 189, 248, 0.08)');
    g.addColorStop(1, 'rgba(0, 0, 0, 0)');
    hctx.fillStyle = g;
    hctx.fillRect(0, 0, 96, 96);
  }

  /* ── Bubble Pool ── */
  const POOL_SIZE = 76;
  function makeBubble(ambient) {
    return {
      active: true,
      ambient,
      x: Math.random() * (width || 1440),
      y: ambient ? Math.random() * (height || 900) : 0,
      r: ambient ? 0.9 + Math.random() * 2.2 : 0.7 + Math.random() * 1.4,
      speed: ambient ? 0.30 + Math.random() * 0.45 : 0.50 + Math.random() * 0.55,
      drift: (Math.random() - 0.5) * 0.22,
      alpha: ambient ? 0.08 + Math.random() * 0.14 : 0.22,
      life: ambient ? Infinity : 1100 + Math.random() * 700,
      born: performance.now(),
      wobble: Math.random() * Math.PI * 2,
      wobbleSpeed: 0.025 + Math.random() * 0.02,
    };
  }
  const bubbles = Array.from({ length: POOL_SIZE }, () => makeBubble(true));

  function spawnFishBubble(x, y, size) {
    const now = performance.now();
    const b = bubbles.find(item => !item.active || (!item.ambient && now - item.born > item.life));
    if (!b) return;
    b.active = true;
    b.ambient = false;
    b.x = x;
    b.y = y;
    b.r = 0.65 + size * 0.028;
    b.speed = 0.42 + Math.random() * 0.45;
    b.drift = (Math.random() - 0.5) * 0.3;
    b.alpha = 0.24;
    b.life = 1000 + Math.random() * 650;
    b.born = now;
    b.wobble = Math.random() * Math.PI * 2;
    b.wobbleSpeed = 0.032;
  }

  /* ── Vibrant Reef Color Palettes (Harmonized with 60-30-10 Ocean System) ── */
  const PALETTES = {
    fish: [
      { body: '#ff7b54', fin: '#ffb26b', belly: '#ffd8a8', stripe: 'rgba(18,28,45,0.22)' }, // Clown / Coral Tang
      { body: '#2dd4bf', fin: '#5eead4', belly: '#ccf7f2', stripe: 'rgba(8,36,48,0.20)' },  // Seafoam Chromis
      { body: '#38bdf8', fin: '#fbbf24', belly: '#bae6fd', stripe: 'rgba(12,24,52,0.26)' }, // Royal Blue Tang (Yellow Fin)
      { body: '#fbbf24', fin: '#fde68a', belly: '#fef3c7', stripe: 'rgba(42,24,8,0.22)' },  // Golden Butterflyfish
      { body: '#fb7185', fin: '#fda4af', belly: '#ffe4e6', stripe: 'rgba(40,12,26,0.20)' }, // Rose Reef Anthias
      { body: '#34d399', fin: '#6ee7b7', belly: '#d1fae5', stripe: 'rgba(8,40,30,0.20)' },  // Emerald Wrasse
    ],
    jellyfish: [
      { body: '#2dd4bf', fin: '#99f6e4', belly: '#e6fffb', glow: 'rgba(45,212,191,0.22)' },
      { body: '#38bdf8', fin: '#bae6fd', belly: '#f0f9ff', glow: 'rgba(56,189,248,0.22)' },
      { body: '#a78bfa', fin: '#ddd6fe', belly: '#f5f3ff', glow: 'rgba(167,139,250,0.24)' },
      { body: '#f472b6', fin: '#fbcfe8', belly: '#fdf2f8', glow: 'rgba(244,114,182,0.22)' },
    ],
    manta: [
      { body: '#146282', fin: '#38bdf8', belly: '#bae6fd' },
      { body: '#17758a', fin: '#2dd4bf', belly: '#ccfbf1' },
    ],
    shark: [
      { body: '#2b617d', fin: '#3b7999', belly: '#d8ecf2' },
      { body: '#23526b', fin: '#346b87', belly: '#cbe5ee' },
    ],
    turtle: [
      { body: '#158068', fin: '#2dd4bf', belly: '#fde68a' },
      { body: '#1b6e78', fin: '#38bdf8', belly: '#fed7aa' },
    ],
    school: [
      { body: '#22d3ee', fin: '#67e8f9', belly: '#cffafe', stripe: 'rgba(8,36,48,0.16)' },
      { body: '#fbbf24', fin: '#fde047', belly: '#fef9c3', stripe: 'rgba(30,20,6,0.16)' },
      { body: '#fb7185', fin: '#fda4af', belly: '#ffe4e6', stripe: 'rgba(35,10,20,0.16)' },
      { body: '#34d399', fin: '#6ee7b7', belly: '#d1fae5', stripe: 'rgba(6,36,24,0.16)' },
    ],
    octopus: [
      { body: '#7c5cbf', fin: '#a78bfa', belly: '#ede9fe' },
      { body: '#e0647a', fin: '#fda4af', belly: '#ffe4e6' },
    ],
  };

  /* ── Deeper Sunlit-Shallows Palettes for Light-Blue Daylight Mode ── */
  const DAYLIGHT_PALETTES = {
    fish: [
      { body: '#e04f26', fin: '#f97316', belly: '#fed7aa', stripe: 'rgba(12,24,42,0.34)' },  // Coral Tang
      { body: '#0d8a80', fin: '#14b8a6', belly: '#99f6e4', stripe: 'rgba(8,36,48,0.30)' },   // Lagoon Chromis
      { body: '#0369a1', fin: '#f59e0b', belly: '#7dd3fc', stripe: 'rgba(10,20,48,0.36)' },  // Royal Blue Tang
      { body: '#d97706', fin: '#fbbf24', belly: '#fef08a', stripe: 'rgba(42,24,8,0.34)' },   // Golden Butterflyfish
      { body: '#db2777', fin: '#f472b6', belly: '#fbcfe8', stripe: 'rgba(40,12,26,0.30)' },  // Rose Reef Anthias
      { body: '#059669', fin: '#10b981', belly: '#a7f3d0', stripe: 'rgba(8,40,30,0.30)' },   // Emerald Wrasse
    ],
    jellyfish: [
      { body: '#0e7490', fin: '#06b6d4', belly: '#cffafe', glow: 'rgba(14,116,144,0.22)' },
      { body: '#1d4ed8', fin: '#3b82f6', belly: '#dbeafe', glow: 'rgba(29,78,216,0.20)' },
      { body: '#6d28d9', fin: '#8b5cf6', belly: '#ede9fe', glow: 'rgba(109,40,217,0.22)' },
      { body: '#be185d', fin: '#ec4899', belly: '#fce7f3', glow: 'rgba(190,24,93,0.20)' },
    ],
    manta: [
      { body: '#0c4a6e', fin: '#0284c7', belly: '#bae6fd' },
      { body: '#115e59', fin: '#0d9488', belly: '#99f6e4' },
    ],
    shark: [
      { body: '#1e3a5f', fin: '#2c5282', belly: '#cbd5e1' },
      { body: '#1e4058', fin: '#2b5b7a', belly: '#bae6fd' },
    ],
    turtle: [
      { body: '#0f6653', fin: '#0d9488', belly: '#fcd34d' },
      { body: '#155e75', fin: '#0284c7', belly: '#fdba74' },
    ],
    school: [
      { body: '#0284c7', fin: '#38bdf8', belly: '#bae6fd', stripe: 'rgba(8,36,48,0.26)' },
      { body: '#d97706', fin: '#f59e0b', belly: '#fde68a', stripe: 'rgba(30,20,6,0.26)' },
      { body: '#e11d48', fin: '#fb7185', belly: '#fecdd3', stripe: 'rgba(35,10,20,0.26)' },
      { body: '#059669', fin: '#34d399', belly: '#a7f3d0', stripe: 'rgba(6,36,24,0.26)' },
    ],
    octopus: [
      { body: '#5b21b6', fin: '#7c3aed', belly: '#ddd6fe' },
      { body: '#be123c', fin: '#e11d48', belly: '#fecdd3' },
    ],
  };

  function resolvePalette(c, isDaylight) {
    if (!isDaylight) return c.pal;
    const list = DAYLIGHT_PALETTES[c.type];
    if (!list || !list.length) return c.pal;
    const idx = c.palIdx ?? 0;
    return list[idx % list.length];
  }

  const LAYER_PROPS = [
    { alphaScale: 0.42, speedScale: 0.62, sizeScale: 0.58 },
    { alphaScale: 0.72, speedScale: 0.85, sizeScale: 0.84 },
    { alphaScale: 0.96, speedScale: 1.04, sizeScale: 1.02 },
  ];

  function drawFish(x, y, size, pal, faceScale, alpha, phase, tilt) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y);
    const sx = Math.abs(faceScale) < 0.14 ? (faceScale < 0 ? -0.14 : 0.14) : faceScale;
    ctx.scale(sx, 1);
    ctx.rotate(tilt * (sx < 0 ? -1 : 1));

    const tailSweep = Math.sin(phase * 1.2) * size * 0.24;
    const finFlutter = Math.sin(phase * 1.5) * size * 0.06;

    // Forked caudal fin
    ctx.beginPath();
    ctx.moveTo(-size * 0.48, 0);
    ctx.quadraticCurveTo(-size * 0.72, -size * 0.14 + tailSweep * 0.5, -size * 0.98, -size * 0.30 + tailSweep);
    ctx.quadraticCurveTo(-size * 0.78, tailSweep * 0.25, -size * 0.96, size * 0.28 + tailSweep);
    ctx.quadraticCurveTo(-size * 0.72, size * 0.14 + tailSweep * 0.5, -size * 0.48, 0);
    ctx.fillStyle = pal.fin;
    ctx.globalAlpha = alpha * 0.86;
    ctx.fill();
    ctx.globalAlpha = alpha;

    // Dorsal + anal fins
    ctx.beginPath();
    ctx.moveTo(-size * 0.16, -size * 0.20);
    ctx.quadraticCurveTo(size * 0.04, -size * 0.45, size * 0.22, -size * 0.20);
    ctx.fillStyle = pal.fin;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(-size * 0.26, size * 0.15);
    ctx.quadraticCurveTo(-size * 0.14, size * 0.31, -size * 0.02, size * 0.18);
    ctx.fill();

    // Fusiform body
    ctx.beginPath();
    ctx.moveTo(size * 0.56, 0);
    ctx.bezierCurveTo(size * 0.42, -size * 0.22, size * 0.02, -size * 0.28, -size * 0.52, -size * 0.04);
    ctx.lineTo(-size * 0.52, size * 0.04);
    ctx.bezierCurveTo(size * 0.02, size * 0.28, size * 0.42, size * 0.22, size * 0.56, 0);
    ctx.fillStyle = pal.body;
    ctx.fill();

    // Iridescent belly highlight (no clip allocation!)
    ctx.beginPath();
    ctx.ellipse(size * 0.04, size * 0.07, size * 0.36, size * 0.10, 0, 0, Math.PI * 2);
    ctx.fillStyle = pal.belly;
    ctx.globalAlpha = alpha * 0.34;
    ctx.fill();

    // Reef bands
    if (pal.stripe) {
      ctx.strokeStyle = pal.stripe;
      ctx.lineWidth = Math.max(1, size * 0.045);
      ctx.globalAlpha = alpha * 0.65;
      ctx.beginPath();
      ctx.moveTo(size * 0.12, -size * 0.18);
      ctx.quadraticCurveTo(size * 0.08, 0, size * 0.12, size * 0.18);
      ctx.moveTo(-size * 0.10, -size * 0.17);
      ctx.quadraticCurveTo(-size * 0.14, 0, -size * 0.10, size * 0.17);
      ctx.stroke();
    }

    // Pectoral fin
    ctx.globalAlpha = alpha * 0.85;
    ctx.beginPath();
    ctx.moveTo(size * 0.18, size * 0.05);
    ctx.quadraticCurveTo(size * 0.02, size * 0.24 + finFlutter, -size * 0.04, size * 0.14 + finFlutter);
    ctx.closePath();
    ctx.fillStyle = pal.fin;
    ctx.fill();

    // Crisp eye
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(size * 0.36, -size * 0.04, size * 0.066, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(225, 248, 255, 0.88)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(size * 0.37, -size * 0.04, size * 0.042, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(4, 14, 24, 0.96)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(size * 0.385, -size * 0.055, size * 0.017, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    ctx.restore();
  }

  function drawJellyfish(x, y, size, pal, alpha, phase) {
    ctx.save();
    const pulse = Math.sin(phase * 0.9);
    const bellW = size * (0.52 - pulse * 0.07);
    const bellH = size * (0.40 + pulse * 0.06);
    const bob = -pulse * size * 0.07;
    ctx.translate(x, y + bob);

    // Pre-baked halo sprite (fast drawImage)
    ctx.globalAlpha = alpha * 0.55;
    ctx.drawImage(haloCanvas, -size * 0.95, -size * 0.95, size * 1.9, size * 1.9);

    // 7 fine trailing tentacles (batched)
    ctx.strokeStyle = pal.fin;
    ctx.lineWidth = 0.9;
    ctx.globalAlpha = alpha * 0.42;
    ctx.beginPath();
    for (let i = 0; i < 7; i++) {
      const frac = i / 6 - 0.5;
      const tx = frac * bellW * 1.7;
      const len = size * (0.86 + Math.sin(i * 1.9) * 0.25);
      const w1 = Math.sin(phase * 0.95 + i * 0.7) * size * 0.14;
      const w2 = Math.sin(phase * 0.95 + i * 0.7 - 1.3) * size * 0.22;
      ctx.moveTo(tx, bellH * 0.06);
      ctx.bezierCurveTo(tx + w1, len * 0.35, tx + w2, len * 0.70, tx + w2 * 1.15, len);
    }
    ctx.stroke();

    // 3 ruffled oral arms
    ctx.lineWidth = Math.max(1.5, size * 0.052);
    ctx.lineCap = 'round';
    ctx.strokeStyle = pal.belly;
    ctx.globalAlpha = alpha * 0.56;
    ctx.beginPath();
    for (let i = 0; i < 3; i++) {
      const ox = (i - 1) * bellW * 0.32;
      const armLen = size * (0.68 + (i % 2) * 0.14);
      const sw1 = Math.sin(phase + i * 1.1) * size * 0.12;
      const sw2 = Math.cos(phase * 0.8 + i * 1.4) * size * 0.15;
      ctx.moveTo(ox, bellH * 0.04);
      ctx.bezierCurveTo(ox + sw1, armLen * 0.38, ox - sw2, armLen * 0.72, ox + sw2 * 0.6, armLen);
    }
    ctx.stroke();

    // Scalloped translucent dome
    ctx.beginPath();
    ctx.moveTo(-bellW, 0);
    ctx.bezierCurveTo(-bellW * 0.95, -bellH * 1.25, bellW * 0.95, -bellH * 1.25, bellW, 0);
    for (let s = 5; s >= 1; s--) {
      const xStart = -bellW + ((2 * bellW) * s) / 5;
      const xEnd = -bellW + ((2 * bellW) * (s - 1)) / 5;
      ctx.quadraticCurveTo((xStart + xEnd) * 0.5, bellH * 0.15, xEnd, 0);
    }
    ctx.closePath();
    ctx.globalAlpha = alpha * 0.72;
    ctx.fillStyle = pal.body;
    ctx.fill();
    ctx.strokeStyle = pal.belly;
    ctx.lineWidth = 1.15;
    ctx.stroke();

    // Inner glow dome highlight
    ctx.globalAlpha = alpha * 0.45;
    ctx.beginPath();
    ctx.ellipse(0, -bellH * 0.48, bellW * 0.48, bellH * 0.24, 0, 0, Math.PI * 2);
    ctx.fillStyle = pal.belly;
    ctx.fill();

    ctx.restore();
  }

  function drawSeaTurtle(x, y, size, pal, facingLeft, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y + Math.sin(phase * 0.5) * size * 0.04);
    if (facingLeft) ctx.scale(-1, 1);

    const strokeFlip = Math.sin(phase * 0.75) * size * 0.22;
    // Front wing-like flippers
    ctx.beginPath();
    ctx.moveTo(size * 0.18, -size * 0.10);
    ctx.quadraticCurveTo(size * 0.08, -size * 0.58 + strokeFlip, -size * 0.22, -size * 0.52 + strokeFlip);
    ctx.quadraticCurveTo(-size * 0.06, -size * 0.22, size * 0.04, -size * 0.12);
    ctx.fillStyle = pal.fin;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(size * 0.18, size * 0.10);
    ctx.quadraticCurveTo(size * 0.08, size * 0.58 - strokeFlip, -size * 0.22, size * 0.52 - strokeFlip);
    ctx.quadraticCurveTo(-size * 0.06, size * 0.22, size * 0.04, size * 0.12);
    ctx.fill();

    // Rear flippers
    ctx.beginPath();
    ctx.ellipse(-size * 0.46, -size * 0.14, size * 0.14, size * 0.07, -0.4, 0, Math.PI * 2);
    ctx.ellipse(-size * 0.46, size * 0.14, size * 0.14, size * 0.07, 0.4, 0, Math.PI * 2);
    ctx.fill();

    // Head
    ctx.beginPath();
    ctx.ellipse(size * 0.48, 0, size * 0.16, size * 0.11, 0, 0, Math.PI * 2);
    ctx.fillStyle = pal.fin;
    ctx.fill();

    // Carapace shell + amber scutes
    ctx.beginPath();
    ctx.ellipse(-size * 0.04, 0, size * 0.40, size * 0.28, 0, 0, Math.PI * 2);
    ctx.fillStyle = pal.body;
    ctx.fill();
    ctx.strokeStyle = pal.belly;
    ctx.lineWidth = Math.max(1, size * 0.04);
    ctx.globalAlpha = alpha * 0.48;
    ctx.stroke();

    ctx.beginPath();
    ctx.ellipse(-size * 0.04, 0, size * 0.20, size * 0.13, 0, 0, Math.PI * 2);
    ctx.fillStyle = pal.belly;
    ctx.globalAlpha = alpha * 0.30;
    ctx.fill();

    ctx.restore();
  }

  function drawManta(x, y, size, pal, facingLeft, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y + Math.sin(phase * 0.55) * size * 0.05);
    if (facingLeft) ctx.scale(-1, 1);

    const wingUp = Math.sin(phase * 0.9) * size * 0.18;
    const tipLag = Math.sin(phase * 0.9 - 0.7) * size * 0.22;

    ctx.beginPath();
    ctx.moveTo(-size * 0.48, 0);
    ctx.quadraticCurveTo(-size * 0.88, size * 0.06, -size * 1.32, size * 0.01);
    ctx.strokeStyle = pal.body;
    ctx.lineWidth = Math.max(1.4, size * 0.038);
    ctx.lineCap = 'round';
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(size * 0.62, -size * 0.08);
    ctx.quadraticCurveTo(size * 0.76, -size * 0.16, size * 0.72, -size * 0.05);
    ctx.bezierCurveTo(size * 0.38, -size * 0.22, size * 0.05, -size * 0.68 + wingUp, -size * 0.18, -size * 0.64 + tipLag);
    ctx.bezierCurveTo(-size * 0.34, -size * 0.36 + wingUp * 0.5, -size * 0.42, -size * 0.10, -size * 0.56, 0);
    ctx.bezierCurveTo(-size * 0.42, size * 0.10, -size * 0.34, size * 0.36 - wingUp * 0.5, -size * 0.18, size * 0.64 - tipLag);
    ctx.bezierCurveTo(size * 0.05, size * 0.68 - wingUp, size * 0.38, size * 0.22, size * 0.72, size * 0.05);
    ctx.quadraticCurveTo(size * 0.76, size * 0.16, size * 0.62, size * 0.08);
    ctx.quadraticCurveTo(size * 0.54, 0, size * 0.62, -size * 0.08);
    ctx.closePath();
    ctx.fillStyle = pal.body;
    ctx.fill();

    ctx.fillStyle = pal.fin;
    ctx.globalAlpha = alpha * 0.34;
    ctx.beginPath();
    ctx.ellipse(size * 0.18, -size * 0.14, size * 0.22, size * 0.07, -0.3, 0, Math.PI * 2);
    ctx.ellipse(size * 0.18, size * 0.14, size * 0.22, size * 0.07, 0.3, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  function drawShark(x, y, size, pal, faceScale, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(x, y + Math.sin(phase * 0.45) * size * 0.025);
    const sx = Math.abs(faceScale) < 0.16 ? (faceScale < 0 ? -0.16 : 0.16) : faceScale;
    ctx.scale(sx, 1);

    const sw = Math.sin(phase * 1.25) * size * 0.14;

    ctx.beginPath();
    ctx.moveTo(size * 0.18, size * 0.11);
    ctx.quadraticCurveTo(size * 0.04, size * 0.44, -size * 0.14, size * 0.42);
    ctx.quadraticCurveTo(-size * 0.02, size * 0.22, size * 0.02, size * 0.14);
    ctx.fillStyle = pal.body;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(size * 0.02, -size * 0.16);
    ctx.bezierCurveTo(size * 0.06, -size * 0.54, size * 0.22, -size * 0.54, size * 0.32, -size * 0.17);
    ctx.fillStyle = pal.fin;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(-size * 0.64, 0);
    ctx.quadraticCurveTo(-size * 0.86, -size * 0.20 + sw * 0.6, -size * 1.06, -size * 0.36 + sw);
    ctx.quadraticCurveTo(-size * 0.84, sw * 0.2, -size * 0.96, size * 0.22 + sw);
    ctx.quadraticCurveTo(-size * 0.78, size * 0.10 + sw * 0.3, -size * 0.64, 0);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(size * 0.78, 0);
    ctx.bezierCurveTo(size * 0.54, -size * 0.22, -size * 0.12, -size * 0.24, -size * 0.68, -size * 0.04);
    ctx.lineTo(-size * 0.68, size * 0.04);
    ctx.bezierCurveTo(-size * 0.12, size * 0.20, size * 0.54, size * 0.17, size * 0.78, 0);
    ctx.fillStyle = pal.body;
    ctx.fill();

    ctx.beginPath();
    ctx.ellipse(size * 0.08, size * 0.08, size * 0.52, size * 0.08, 0, 0, Math.PI * 2);
    ctx.fillStyle = pal.belly;
    ctx.globalAlpha = alpha * 0.42;
    ctx.fill();

    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(size * 0.54, -size * 0.045, size * 0.032, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(2, 10, 18, 0.95)';
    ctx.fill();

    ctx.restore();
  }

  const SCHOOL_OFFSETS = [
    [0, 0, 1],
    [42, -16, 0.92],
    [42, 18, 0.92],
    [86, 0, 0.88],
    [86, -32, 0.82],
    [86, 34, 0.82],
    [130, -14, 0.78],
    [130, 16, 0.78],
  ];

  function drawSchool(cx, cy, pal, faceScale, alpha, phase, tilt) {
    const dir = faceScale < 0 ? 1 : -1;
    for (let i = 0; i < SCHOOL_OFFSETS.length; i++) {
      const [ox, oy, sc] = SCHOOL_OFFSETS[i];
      const waveY = Math.sin(phase + i * 0.45) * 4.5;
      drawFish(cx + dir * ox, cy + oy + waveY, 15.5 * sc, pal, faceScale, alpha * 0.88, phase + i * 0.25, tilt * 0.5);
    }
  }

  function drawOctopus(x, y, size, pal, alpha, phase) {
    ctx.save();
    ctx.globalAlpha = alpha;
    const pulse = Math.sin(phase * 0.55);
    ctx.translate(x, y + pulse * size * 0.06);

    const w0 = size * 0.08;
    for (let i = 0; i < 6; i++) {
      const spread = (i - 2.5) * 0.26;
      const sway = Math.sin(phase + i * 0.7) * size * 0.16;
      const curl = Math.cos(phase * 0.8 + i * 0.9) * size * 0.12;
      const sx = spread * size * 0.28;
      const ex = sx + sway * 1.25 + curl;
      const ey = size * 0.92 + Math.sin(phase + i) * size * 0.10;
      ctx.beginPath();
      ctx.moveTo(sx - w0, size * 0.04);
      ctx.quadraticCurveTo(sx + sway - w0 * 0.4, size * 0.5, ex, ey);
      ctx.quadraticCurveTo(sx + sway + w0 * 0.4, size * 0.5, sx + w0, size * 0.04);
      ctx.fillStyle = pal.fin;
      ctx.fill();
    }

    ctx.beginPath();
    ctx.moveTo(0, -size * 0.66);
    ctx.bezierCurveTo(size * 0.56, -size * 0.54, size * 0.44, -size * 0.04, size * 0.18, size * 0.06);
    ctx.quadraticCurveTo(0, size * 0.10, -size * 0.18, size * 0.06);
    ctx.bezierCurveTo(-size * 0.44, -size * 0.04, -size * 0.56, -size * 0.54, 0, -size * 0.66);
    ctx.fillStyle = pal.body;
    ctx.fill();

    [-size * 0.16, size * 0.16].forEach((ex) => {
      ctx.beginPath();
      ctx.ellipse(ex, -size * 0.10, size * 0.075, size * 0.06, 0, 0, Math.PI * 2);
      ctx.fillStyle = pal.belly;
      ctx.fill();
      ctx.fillStyle = 'rgba(10, 18, 30, 0.94)';
      ctx.fillRect(ex - size * 0.042, -size * 0.112, size * 0.084, size * 0.024);
    });

    ctx.restore();
  }

  /* ── Rich 32-Creature Population Bucketed by Depth Layer ── */
  const CREATURE_TYPES = [
    'fish', 'fish', 'fish', 'fish', 'fish', 'fish', 'fish',
    'school', 'school', 'school',
    'jellyfish', 'jellyfish', 'jellyfish',
    'turtle', 'turtle',
    'manta', 'shark', 'octopus',
  ];

  function spawnCreature() {
    const type = CREATURE_TYPES[Math.floor(Math.random() * CREATURE_TYPES.length)];
    const fromLeft = Math.random() > 0.5;
    const layer = (type === 'shark' || type === 'manta') ? 2 : Math.floor(Math.random() * 3);
    const lp = LAYER_PROPS[layer];
    const baseSize = type === 'shark' ? 60 + Math.random() * 26
      : type === 'manta' ? 50 + Math.random() * 24
      : type === 'turtle' ? 32 + Math.random() * 14
      : type === 'octopus' ? 36 + Math.random() * 18
      : type === 'jellyfish' ? 28 + Math.random() * 20
      : type === 'school' ? 20 + Math.random() * 7
      : 20 + Math.random() * 26;
    const size = baseSize * lp.sizeScale;
    const y = (height || 900) * (0.06 + Math.random() * 0.88);
    const speedPx = (28 + Math.random() * 32) * lp.speedScale;
    const dist = (width || 1440) + size * 6;
    const palList = PALETTES[type] || PALETTES.fish;
    const palIdx = Math.floor(Math.random() * palList.length);
    const pal = palList[palIdx];
    return {
      type,
      fromLeft,
      facingLeft: !fromLeft,
      faceScale: fromLeft ? 1 : -1,
      orbitR: 38 + size * 1.4 + Math.random() * 54,
      orbitDir: Math.random() > 0.5 ? 1 : -1,
      layer,
      y,
      size,
      pal,
      palIdx,
      alpha: (0.52 + Math.random() * 0.30) * lp.alphaScale,
      startX: fromLeft ? -size * 3.5 : (width || 1440) + size * 3.5,
      endX: fromLeft ? (width || 1440) + size * 3.5 : -size * 3.5,
      duration: (dist / speedPx) * 1000,
      startTime: performance.now(),
      phase: Math.random() * Math.PI * 2,
      phaseSpeed: 0.045 + Math.random() * 0.035,
      waveAmp: 8 + Math.random() * 18,
      waveFreq: 0.00035 + Math.random() * 0.00035,
      baseSpeed: speedPx,
      px: fromLeft ? -size * 3.5 : (width || 1440) + size * 3.5,
      scaredUntil: 0,
      py: y,
      vx: (fromLeft ? 1 : -1) * (speedPx / 60),
      vy: 0,
      targetVx: (fromLeft ? 1 : -1) * (speedPx / 60),
      targetVy: 0,
      tilt: 0,
      fleePhase: 0,
      bubbleTimer: 0,
    };
  }

  const CREATURE_COUNT = 32;
  const creatures = [];
  for (let i = 0; i < CREATURE_COUNT; i++) {
    const c = spawnCreature();
    const frac = Math.random();
    c.px = c.startX + (c.endX - c.startX) * frac;
    c.startTime = performance.now() - frac * c.duration;
    creatures.push(c);
  }

  let parallaxX = 0;
  let parallaxY = 0;
  const LINE_COUNT = 5;
  const layers = [[], [], []];

  let prevNow = performance.now();

  function drawFrame(now) {
    const dt = Math.min(34, Math.max(4, now - prevNow)) / 16.667; // 1.0 @ 60fps
    prevNow = now;

    ctx.clearRect(0, 0, width, height);

    // 1. Subtle bathymetric contour lines (single batched path stroke per wave)
    ctx.lineWidth = 1;
    const step = Math.max(36, Math.floor(width / 28));
    for (let i = 0; i < LINE_COUNT; i++) {
      const ratio = (i + 1) / (LINE_COUNT + 1);
      const baseY = height * (0.14 + ratio * 0.74);
      const alpha = isDaylight
        ? 0.055 + (1 - Math.abs(ratio - 0.5) * 2) * 0.065
        : 0.025 + (1 - Math.abs(ratio - 0.5) * 2) * 0.032;
      ctx.beginPath();
      ctx.strokeStyle = isDaylight
        ? `rgba(12, 110, 140, ${alpha.toFixed(3)})`
        : `rgba(45, 212, 191, ${alpha.toFixed(3)})`;
      for (let x = 0; x <= width + step; x += step) {
        const y = baseY + Math.sin(x * 0.0022 + now * 0.0003 + i * 0.9) * 15;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    if (!creaturesEnabled) return;

    // 2. Rising bubbles (batched path!)
    ctx.lineWidth = isDaylight ? 0.9 : 0.65;
    for (let i = 0; i < bubbles.length; i++) {
      const b = bubbles[i];
      if (!b.active) continue;
      if (!b.ambient) {
        const age = (now - b.born) / b.life;
        if (age >= 1) { b.active = false; continue; }
        b.alpha = 0.22 * (1 - age);
      }
      b.y -= b.speed * 0.85 * dt;
      b.x += (b.drift + Math.sin(b.wobble) * 0.22) * dt;
      b.wobble += b.wobbleSpeed * dt;
      if (b.ambient && b.y < -10) { b.y = height + 10; b.x = Math.random() * width; }
      ctx.beginPath();
      ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
      ctx.strokeStyle = isDaylight
        ? `rgba(12, 102, 138, ${Math.min(0.42, b.alpha * 1.65).toFixed(2)})`
        : `rgba(130, 226, 255, ${b.alpha.toFixed(2)})`;
      ctx.stroke();
    }

    // 2.4 Subtle bioluminescent cursor shimmer (zero-allocation pre-baked halo sprite)
    cursor.sx = lerp(cursor.sx, cursor.x, 0.18 * dt);
    cursor.sy = lerp(cursor.sy, cursor.y, 0.18 * dt);
    cursor.glow = lerp(cursor.glow, cursor.active ? 1 : 0, 0.08 * dt);
    if (cursor.glow > 0.02) {
      ctx.save();
      ctx.globalAlpha = cursor.glow * (isDaylight ? 0.24 : 0.42);
      ctx.drawImage(haloCanvas, cursor.sx - 44, cursor.sy - 44, 88, 88);
      ctx.restore();
    }

    // 2.5 Concentric click water ripples (zero-allocation ring buffer)
    for (let i = 0; i < RIPPLE_POOL; i++) {
      const rp = ripples[i];
      if (!rp.active) continue;
      const age = (now - rp.born) / rp.duration;
      if (age >= 1) { rp.active = false; continue; }
      const easeOut = 1 - Math.pow(1 - age, 3);
      const r1 = 8 + rp.maxR * easeOut;
      const a1 = (1 - age) * (isDaylight ? 0.34 : 0.30);
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, r1, 0, Math.PI * 2);
      ctx.lineWidth = 1.45 * (1 - age * 0.5);
      ctx.strokeStyle = isDaylight
        ? `rgba(12, 116, 148, ${a1.toFixed(3)})`
        : `rgba(94, 234, 212, ${a1.toFixed(3)})`;
      ctx.stroke();

      // Delayed secondary echo ring
      if (age > 0.14) {
        const age2 = (age - 0.14) / 0.86;
        const r2 = 6 + rp.maxR * 0.72 * (1 - Math.pow(1 - age2, 3));
        const a2 = (1 - age2) * (isDaylight ? 0.20 : 0.18);
        ctx.beginPath();
        ctx.arc(rp.x, rp.y, r2, 0, Math.PI * 2);
        ctx.lineWidth = 0.9;
        ctx.strokeStyle = isDaylight
          ? `rgba(14, 140, 170, ${a2.toFixed(3)})`
          : `rgba(130, 226, 255, ${a2.toFixed(3)})`;
        ctx.stroke();
      }
    }

    // 3. 60fps Delta-Time Marine Creatures (Zero-allocation steering + 3D-like turn + staggered schooling)
    parallaxX = lerp(parallaxX, (cursor.sx / Math.max(width, 1) - 0.5) * 14, 0.06 * dt);
    parallaxY = lerp(parallaxY, (cursor.sy / Math.max(height, 1) - 0.5) * 8, 0.06 * dt);

    layers[0].length = 0;
    layers[1].length = 0;
    layers[2].length = 0;

    const attractR = 440;
    const attractR2 = attractR * attractR;

    for (let i = 0; i < creatures.length; i++) {
      let c = creatures[i];
      const margin = c.size * 4.5 + 80;
      const outOfBounds = c.px < -margin || c.px > width + margin || c.py < -margin || c.py > height + margin;
      if (outOfBounds && (now - c.startTime) > 1200) {
        c = spawnCreature();
        creatures[i] = c;
      }

      const cruiseVx = (c.facingLeft ? -1 : 1) * (c.baseSpeed / 44);
      const waveVy = Math.cos(now * c.waveFreq + i) * c.waveAmp * c.waveFreq * 18;
      const isScared = (c.scaredUntil || 0) > now;

      if (isScared) {
        c.fleePhase = Math.max(0.35, Math.min(1, (c.scaredUntil - now) / 1400));
        c.targetVx *= Math.pow(0.986, dt);
        c.targetVy *= Math.pow(0.976, dt);
      } else if (cursor.active) {
        const dx = cursor.sx - c.px;
        const dy = cursor.sy - c.py;
        const distSq = dx * dx + dy * dy;

        if (distSq < attractR2) {
          const dist = Math.sqrt(distSq) || 1;
          const inv = 1 / dist;
          const nx = dx * inv;
          const ny = dy * inv;
          const comfortR = c.orbitR || (c.size * 1.5 + 42);
          if (dist > comfortR) {
            const pull = (0.48 + 0.56 * (1 - dist / attractR)) * (c.baseSpeed / 21);
            c.targetVx = lerp(c.targetVx, nx * pull, 0.08 * dt);
            c.targetVy = lerp(c.targetVy, ny * pull * 0.85, 0.08 * dt);
          } else {
            // Staggered organic orbital schooling around the cursor
            const orbitSpeed = c.baseSpeed / 36;
            const dir = c.orbitDir || 1;
            const push = dist < comfortR * 0.72 ? -0.35 : 0.12;
            c.targetVx = lerp(c.targetVx, (-ny * dir + nx * push) * orbitSpeed, 0.065 * dt);
            c.targetVy = lerp(c.targetVy, (nx * dir + ny * push) * orbitSpeed, 0.065 * dt);
          }
          c.fleePhase = Math.max(0, c.fleePhase - 0.03 * dt);
        } else {
          c.targetVx = lerp(c.targetVx, cruiseVx, 0.03 * dt);
          c.targetVy = lerp(c.targetVy, waveVy, 0.03 * dt);
          c.fleePhase = Math.max(0, c.fleePhase - 0.025 * dt);
        }
      } else {
        c.targetVx = lerp(c.targetVx, cruiseVx, 0.03 * dt);
        c.targetVy = lerp(c.targetVy, waveVy, 0.03 * dt);
        c.fleePhase = Math.max(0, c.fleePhase - 0.025 * dt);
      }

      const blend = isScared ? 0.18 : 0.09;
      c.vx = lerp(c.vx, c.targetVx, blend * dt);
      c.vy = lerp(c.vy, c.targetVy, blend * dt);

      c.px += c.vx * dt;
      c.py = Math.max(height * 0.04, Math.min(height * 0.96, c.py + c.vy * dt));

      // Smooth 3D foreshortened turn-around (no harsh instant mirror pop!)
      if (Math.abs(c.vx) > 0.16) {
        c.facingLeft = c.vx < 0;
      }
      const targetFace = c.facingLeft ? -1 : 1;
      c.faceScale = lerp(c.faceScale ?? targetFace, targetFace, (isScared ? 0.28 : 0.16) * dt);

      const speedMag = Math.sqrt(c.vx * c.vx + c.vy * c.vy);
      const desiredTilt = Math.max(-0.42, Math.min(0.42, Math.atan2(c.vy, Math.max(0.6, Math.abs(c.vx))) * 0.55));
      c.tilt = lerp(c.tilt, desiredTilt, 0.12 * dt);
      // Velocity-coupled tail-beat frequency
      c.phase += c.phaseSpeed * (0.75 + Math.min(2.8, speedMag * 0.55) + c.fleePhase * 1.4) * dt;

      if (c.type === 'fish' || c.type === 'school') {
        c.bubbleTimer += dt;
        const rate = isScared ? 6 : 28;
        if (c.bubbleTimer >= rate) {
          c.bubbleTimer = 0;
          if (Math.random() < (isScared ? 0.72 : 0.42)) {
            spawnFishBubble(c.px + (c.facingLeft ? c.size * 0.55 : -c.size * 0.55), c.py, c.size);
          }
        }
      }
      layers[c.layer].push(c);
    }

    for (let l = 0; l < 3; l++) {
      const bucket = layers[l];
      const pScale = [0.75, 0.38, 0.14][l];
      for (let i = 0; i < bucket.length; i++) {
        const c = bucket[i];
        const ageFade = Math.min(1, (now - c.startTime) / 700);

        const rx = c.px + parallaxX * pScale;
        const ry = c.py + parallaxY * pScale;
        const a = isDaylight ? Math.min(0.95, c.alpha * ageFade * 1.2) : (c.alpha * ageFade);
        const pal = resolvePalette(c, isDaylight);
        const facingLeft = Boolean(c.facingLeft);
        const faceScale = c.faceScale ?? (facingLeft ? -1 : 1);

        switch (c.type) {
          case 'fish':      drawFish(rx, ry, c.size, pal, faceScale, a, c.phase, c.tilt); break;
          case 'jellyfish': drawJellyfish(rx, ry, c.size, pal, a, c.phase); break;
          case 'turtle':    drawSeaTurtle(rx, ry, c.size, pal, facingLeft, a, c.phase); break;
          case 'manta':     drawManta(rx, ry, c.size, pal, facingLeft, a, c.phase); break;
          case 'shark':     drawShark(rx, ry, c.size, pal, faceScale, a, c.phase); break;
          case 'school':    drawSchool(rx, ry, pal, faceScale, a, c.phase, c.tilt); break;
          case 'octopus':   drawOctopus(rx, ry, c.size, pal, a, c.phase); break;
        }
      }
    }
  }

  drawFrame(performance.now());
  if (prefersReduced) return;

  function tick(now) {
    if (!document.hidden) {
      drawFrame(now);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
