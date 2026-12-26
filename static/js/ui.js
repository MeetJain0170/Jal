/**
 * ui.js | JalDrishti Oceanographic Vision Console UI Layer
 */

import {
  analyzeAll,
  enhance,
  fetchStatus,
  fetchSamples,
  fetchVideoSamples,
  fetchGallery,
  saveToGalleryAPI,
  clearGalleryAPI,
  generateAgentBrief,
  dispatchN8nWebhook,
  submitFeedback,
  askRagSurvey,
} from './api.js?v=20261226a';

const $ = id => document.getElementById(id);
const setText = (id, val) => { const el = $(id); if (el) el.textContent = val ?? '--'; };
const show = (id, display = 'block') => { const el = $(id); if (el) el.style.display = display; };
const hide = id => { const el = $(id); if (el) el.style.display = 'none'; };

/* ═══════════════════════════════════════════════════════════
   TOAST NOTIFICATIONS
   ═══════════════════════════════════════════════════════════ */
function toast(message, kind = 'info') {
  const region = $('toastRegion');
  if (!region) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  region.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    el.style.transition = 'opacity 180ms, transform 180ms';
    setTimeout(() => el.remove(), 200);
  }, 3000);
}

/* ═══════════════════════════════════════════════════════════
   TABS
   ═══════════════════════════════════════════════════════════ */
function switchTab(tabName) {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-content').forEach(panel => {
    panel.classList.toggle('active', panel.id === `${tabName}-tab`);
  });
  requestAnimationFrame(() => window._syncSegThumbs?.());
}

function initTabs() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });
}

/* ═══════════════════════════════════════════════════════════
   PIPELINE STATUS STRIP & SESSION STATS
   ═══════════════════════════════════════════════════════════ */
const setPipe = (id, state) => {
  const el = $(`pipe-${id}`);
  if (el) el.className = 'pipeline-step' + (state ? ` ${state}` : '');
};

const session = { count: 0, psnr: 0, ssim: 0, uiqm: 0, time: 0 };

function updateSessionStats(data) {
  session.count++;
  if (Number.isFinite(data.psnr)) session.psnr += data.psnr;
  if (Number.isFinite(data.ssim)) session.ssim += data.ssim;
  if (Number.isFinite(data.uiqm)) session.uiqm += data.uiqm;
  if (Number.isFinite(data.processing_time)) session.time += data.processing_time;

  const n = session.count;
  setText('totalProcessed', String(n));
  setText('avgPSNR', session.psnr > 0 ? `${(session.psnr / n).toFixed(2)} dB` : '--');
  setText('statsProcessed', String(n));
  setText('statsAvgPSNR', session.psnr > 0 ? `${(session.psnr / n).toFixed(2)} dB` : '--');
  setText('statsAvgSSIM', session.ssim > 0 ? (session.ssim / n).toFixed(4) : '--');
  setText('statsAvgUIQM', session.uiqm !== 0 ? (session.uiqm / n).toFixed(3) : '--');
  setText('statsTotalTime', `${session.time.toFixed(1)}s`);
}

/* ═══════════════════════════════════════════════════════════
   INTERACTIVE BEFORE / AFTER COMPARISON STAGE
   ═══════════════════════════════════════════════════════════ */
const compareState = {
  splitPct: 50,
  layout: 'split', // 'split' | 'side'
  originalUrl: '',
  bestUrl: '',
  winnerLabel: 'JalDrishti Restored',
};

function updateCompareVisuals() {
  const afterSrc = compareState.bestUrl || compareState.originalUrl;
  const labelText = compareState.winnerLabel || 'JalDrishti Restored';

  const imgBefore = $('imgOriginal');
  const imgAfter = $('imgEnhancedActive');
  const imgSbsOrig = $('sbsOriginal');
  const imgSbsEnh = $('sbsEnhanced');

  if (imgBefore && compareState.originalUrl) imgBefore.src = compareState.originalUrl;
  if (imgAfter && afterSrc) imgAfter.src = afterSrc;
  if (imgSbsOrig && compareState.originalUrl) imgSbsOrig.src = compareState.originalUrl;
  if (imgSbsEnh && afterSrc) imgSbsEnh.src = afterSrc;

  setText('compareAfterLabel', labelText);
  setText('sbsAfterLabel', labelText);

  const splitView = $('compareSplitView');
  const sideView = $('compareSideView');
  if (splitView && sideView) {
    const isSide = compareState.layout === 'side';
    splitView.style.display = isSide ? 'none' : 'flex';
    sideView.classList.toggle('active', isSide);
  }
}

function setSplitPosition(pct) {
  const clamped = Math.max(2, Math.min(98, pct));
  compareState.splitPct = clamped;
  const afterLayer = $('compareAfterLayer');
  const divider = $('compareDivider');
  const knob = $('compareKnob');
  if (afterLayer) afterLayer.style.clipPath = `inset(0 0 0 ${clamped}%)`;
  if (divider) divider.style.left = `${clamped}%`;
  if (knob) {
    knob.style.left = `${clamped}%`;
    knob.setAttribute('aria-valuenow', String(Math.round(clamped)));
  }
}

function initComparisonStage() {
  const viewport = $('compareSplitView');
  const knob = $('compareKnob');
  if (!viewport) return;

  let dragging = false;

  const updateFromClientX = clientX => {
    const rect = viewport.getBoundingClientRect();
    if (!rect.width) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPosition(pct);
  };

  viewport.addEventListener('pointerdown', e => {
    dragging = true;
    viewport.setPointerCapture?.(e.pointerId);
    updateFromClientX(e.clientX);
  });

  viewport.addEventListener('pointermove', e => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  });

  const endDrag = () => { dragging = false; };
  viewport.addEventListener('pointerup', endDrag);
  viewport.addEventListener('pointercancel', endDrag);

  if (knob) {
    knob.addEventListener('keydown', e => {
      if (e.key === 'ArrowLeft') { e.preventDefault(); setSplitPosition(compareState.splitPct - 4); }
      if (e.key === 'ArrowRight') { e.preventDefault(); setSplitPosition(compareState.splitPct + 4); }
      if (e.key === 'Home') { e.preventDefault(); setSplitPosition(5); }
      if (e.key === 'End') { e.preventDefault(); setSplitPosition(95); }
    });
  }

  // Engine switcher (Hybrid AI vs OpenCV)
  document.querySelectorAll('[data-engine]').forEach(btn => {
    btn.addEventListener('click', () => {
      compareState.engine = btn.dataset.engine;
      document.querySelectorAll('[data-engine]').forEach(b => b.classList.toggle('active', b === btn));
      updateCompareVisuals();
    });
  });

  // Layout switcher (Split Scrubber vs Side-by-Side)
  document.querySelectorAll('[data-layout]').forEach(btn => {
    btn.addEventListener('click', () => {
      compareState.layout = btn.dataset.layout;
      document.querySelectorAll('[data-layout]').forEach(b => b.classList.toggle('active', b === btn));
      updateCompareVisuals();
    });
  });
}

/* ═══════════════════════════════════════════════════════════
   PANEL RENDERERS
   ═══════════════════════════════════════════════════════════ */
const THREAT_COLORS = {
  'Security Threat': '#f87171',
  'Diver':           '#fbbf24',
  'Surface Vessel':  '#60a5fa',
  'Equipment':       '#38bdf8',
  'Marine Life':     '#34d399',
  'Marine Debris':   '#c084fc',
  'Object':          '#94a3b8',
};

const detectState = {
  detections: [],
  hoveredIndex: -1,
};

function hexToRgba(hex, alpha) {
  const clean = (hex || '#94a3b8').replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) || 148;
  const g = parseInt(clean.slice(2, 4), 16) || 163;
  const b = parseInt(clean.slice(4, 6), 16) || 184;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function pointInPolygon(x, y, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i][0], yi = pts[i][1];
    const xj = pts[j][0], yj = pts[j][1];
    const intersect = ((yi > y) !== (yj > y)) && (x < ((xj - xi) * (y - yi)) / ((yj - yi) || 1e-6) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function renderDetectionOverlay() {
  const canvas = $('detectOverlayCanvas');
  const img = $('annotatedImg');
  if (!canvas || !img || !img.clientWidth || !img.clientHeight) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = img.clientWidth;
  const h = img.clientHeight;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);

  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const dets = detectState.detections;
  const hov = detectState.hoveredIndex;
  const placedLabels = [];

  dets.forEach((d, idx) => {
    const isHovered = idx === hov;
    const dimOthers = hov !== -1 && !isHovered;
    const color = THREAT_COLORS[d.category] || '#94a3b8';

    let pts = Array.isArray(d.polygon) && d.polygon.length >= 3
      ? d.polygon.map(([nx, ny]) => [nx * w, ny * h])
      : null;

    if (!pts && Array.isArray(d.bbox) && d.bbox.length === 4 && img.naturalWidth && img.naturalHeight) {
      const [x1, y1, x2, y2] = d.bbox;
      const sx = w / img.naturalWidth;
      const sy = h / img.naturalHeight;
      pts = [
        [x1 * sx, y1 * sy],
        [x2 * sx, y1 * sy],
        [x2 * sx, y2 * sy],
        [x1 * sx, y2 * sy],
      ];
    }
    if (!pts || pts.length < 3) return;

    ctx.save();
    ctx.globalAlpha = dimOthers ? 0.25 : 1.0;

    // Smooth closed quadratic curve through polygon midpoints (zero jagged corners)
    const n = pts.length;
    const mid0x = (pts[n - 1][0] + pts[0][0]) * 0.5;
    const mid0y = (pts[n - 1][1] + pts[0][1]) * 0.5;
    ctx.beginPath();
    ctx.moveTo(mid0x, mid0y);
    for (let i = 0; i < n; i++) {
      const curr = pts[i];
      const next = pts[(i + 1) % n];
      const mx = (curr[0] + next[0]) * 0.5;
      const my = (curr[1] + next[1]) * 0.5;
      ctx.quadraticCurveTo(curr[0], curr[1], mx, my);
    }
    ctx.closePath();

    ctx.fillStyle = hexToRgba(color, isHovered ? 0.34 : 0.14);
    ctx.fill();

    if (isHovered) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 16;
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = isHovered ? 2.8 : 1.65;
    ctx.lineJoin = 'round';
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Smart non-overlapping floating pill label
    let minX = pts[0][0], minY = pts[0][1];
    pts.forEach(([px, py]) => {
      if (py < minY) { minY = py; minX = px; }
    });
    const pct = Math.round(Number(d.confidence || 0) * 100);
    const label = `${d.display_class || d.class} ${pct}%`;
    ctx.font = '600 11px "JetBrains Mono", monospace';
    const textW = ctx.measureText(label).width;
    const pillW = textW + 14;
    const pillH = 20;
    const lx = Math.max(4, Math.min(w - pillW - 4, minX - pillW * 0.35));
    let ly = Math.max(4, minY - pillH - 6);

    // Greedy collision shift downward; in crowded schools (>10 targets) suppress
    // still-colliding redundant non-hovered pills so crisp mask contours stay readable.
    let overlaps = false;
    for (let tries = 0; tries < 5; tries++) {
      overlaps = placedLabels.some(
        b => !(lx + pillW < b.x || lx > b.x + b.w || ly + pillH < b.y || ly > b.y + b.h)
      );
      if (!overlaps) break;
      ly = Math.min(h - pillH - 4, ly + pillH + 4);
    }
    if (overlaps && !isHovered && detections.length > 10) {
      ctx.restore();
      return;
    }
    placedLabels.push({ x: lx, y: ly, w: pillW, h: pillH });

    ctx.fillStyle = 'rgba(6, 13, 20, 0.90)';
    ctx.beginPath();
    ctx.roundRect(lx, ly, pillW, pillH, 5);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#edf5f9';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, lx + 7, ly + pillH * 0.5 + 0.5);
    ctx.restore();
  });
}

function setHoveredDetection(idx) {
  if (detectState.hoveredIndex === idx) return;
  detectState.hoveredIndex = idx;
  renderDetectionOverlay();
  document.querySelectorAll('#detectList .detect-row').forEach((row) => {
    const rIdx = Number(row.dataset.index);
    row.classList.toggle('is-hovered', rIdx === idx);
  });
}

function initDetectionCanvasInteraction() {
  const canvas = $('detectOverlayCanvas');
  if (!canvas) return;

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;

    let hit = -1;
    for (let i = detectState.detections.length - 1; i >= 0; i--) {
      const poly = detectState.detections[i].polygon;
      if (Array.isArray(poly) && poly.length >= 3 && pointInPolygon(nx, ny, poly)) {
        hit = i;
        break;
      }
    }
    setHoveredDetection(hit);
  });

  canvas.addEventListener('mouseleave', () => setHoveredDetection(-1));
  window.addEventListener('resize', () => renderDetectionOverlay(), { passive: true });
}

function applyEnhance(file, data) {
  setPipe('enhance', data?.success ? 'done' : 'error');
  hide('comparePending');
  show('compareContent', 'block');

  if (compareState.originalUrl) {
    try { URL.revokeObjectURL(compareState.originalUrl); } catch (_) {}
  }
  const origUrl = URL.createObjectURL(file);
  compareState.originalUrl = origUrl;

  if (!data?.success) {
    compareState.bestUrl = origUrl;
    compareState.winnerLabel = 'Restored';
    updateCompareVisuals();
    toast(data?.error || 'Enhancement failed', 'error');
    return;
  }

  compareState.bestUrl = data.enhanced_image || data.enhanced_image_opencv || data.enhanced_image_hybrid || origUrl;
  compareState.winnerLabel = data.winner_label || 'JalDrishti Restored';
  setSplitPosition(50);
  updateCompareVisuals();

  const ev = data.evaluation || {};
  const dUiqm = ev.delta_uiqm != null ? `${ev.delta_uiqm >= 0 ? '+' : ''}${Number(ev.delta_uiqm).toFixed(2)} UIQM` : '';
  const winnerTag = [compareState.winnerLabel, dUiqm].filter(Boolean).join(' · ');
  setText('evalWinnerBadge', winnerTag || 'Auto-Evaluated');

  const fmt = (v, d) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : '--');
  setText('imgSize', data.size || '--');
  setText('psnrScore', data.psnr != null ? `${fmt(data.psnr, 2)} dB` : '--');
  setText('ssimScore', fmt(data.ssim, 4));
  setText('uiqmScore', fmt(data.uiqm, 3));
  setText('uciqeScore', fmt(data.uciqe, 3));
  setText('epsScore', fmt(data.eps, 3));
  setText('procTime', data.processing_time != null ? `${fmt(data.processing_time, 2)}s` : '--');
  setText('activeFileLabel', file.name || 'uploaded_image');

  const evalLbl = ev.delta_uiqm != null ? `+${Number(ev.delta_uiqm).toFixed(1)} Clarity Lift` : 'Color & Haze Cleared';
  setText('conClarityVal', data.winner_engine === 'unet_guided' ? 'Neural Restored' : 'Color & Haze Cleared');
  if (ev.delta_uiqm != null && Number(ev.delta_uiqm) > 0) {
    setText('conClarityVal', `${evalLbl}`);
  }

  window._lastEnhanced = { ...data, _originalFile: file };
  updateSessionStats(data);
}

function applyDetect(data) {
  setPipe('detect', data?.success ? 'done' : 'error');
  hide('detectPending');
  hide('threatPending');
  show('threatPanel', 'block');

  const rawDetections = data?.detections || [];
  const priority = { 'Security Threat': 0, 'Diver': 1, 'Surface Vessel': 2, 'Marine Debris': 3, 'Marine Life': 4, 'Object': 5 };
  const detections = [...rawDetections].sort((a, b) => {
    const pa = priority[a.category] ?? 6;
    const pb = priority[b.category] ?? 6;
    return pa !== pb ? pa - pb : b.confidence - a.confidence;
  });
  detectState.detections = detections;
  detectState.hoveredIndex = -1;

  // Use the single auto-evaluated best restored image for pixel-exact YOLOE segmentation overlay
  const stage = $('detectStage');
  const img = $('annotatedImg');
  const cleanSrc = compareState.bestUrl || compareState.originalUrl || data?.annotated_image;
  if (stage && img && cleanSrc) {
    stage.style.display = 'inline-flex';
    img.onload = () => renderDetectionOverlay();
    img.src = cleanSrc;
    if (img.complete) renderDetectionOverlay();
  }

  const isDev = document.body.classList.contains('mode-developer');
  const engineShort = (isDev && data?.detector_engine) ? ` · ${data.detector_engine}` : '';
  setText('detectCountTag', `${detections.length} ${detections.length === 1 ? 'target' : 'targets'}${engineShort}`);

  if (detections.length) {
    const names = [...new Set(detections.map(d => d.display_class || d.class))];
    const preview = names.slice(0, 2).join(', ') + (names.length > 2 ? ` +${names.length - 2}` : '');
    setText('conTargetsVal', `${detections.length} (${preview})`);
  } else {
    setText('conTargetsVal', 'Open Water / Clear Frame');
  }

  const score = Math.round(data?.threat_score || 0);
  setText('threatScoreVal', String(score));

  const box = $('threatRing');
  const badge = $('alertBadge');
  if (box && badge) {
    box.className = 'threat-box';
    badge.className = 'alert-badge';
    if (data?.alert_level === 'Red') {
      box.classList.add('red');
      badge.classList.add('red');
      badge.textContent = 'RED ALERT';
    } else if (data?.alert_level === 'Yellow') {
      box.classList.add('yellow');
      badge.classList.add('yellow');
      badge.textContent = 'YELLOW CAUTION';
    } else {
      badge.textContent = 'GREEN NOMINAL';
    }
  }

  const rl = $('recommendList');
  if (rl) {
    rl.innerHTML = '';
    (data?.recommendations || ['Continue routine monitoring.']).forEach(text => {
      const div = document.createElement('div');
      div.className = 'recommend-item';
      div.textContent = text;
      rl.appendChild(div);
    });
  }

  const dl = $('detectList');
  if (dl) {
    dl.innerHTML = '';
    if (!detections.length) {
      dl.innerHTML = '<div style="color:var(--ink-3);font-size:0.84rem;padding:12px 0;">No marine or security targets above threshold.</div>';
    } else {
      detections.forEach((d, idx) => {
        const pct = (Number(d.confidence || 0) * 100).toFixed(1);
        const color = THREAT_COLORS[d.category] || '#94a3b8';
        const row = document.createElement('div');
        row.className = 'detect-row';
        row.dataset.index = String(idx);
        const sciHtml = d.scientific_name
          ? ` <span style="opacity:0.7;font-style:italic;">· ${String(d.scientific_name).replace(/</g, '&lt;')}</span>`
          : '';
        row.innerHTML = `
          <div class="detect-row-top">
            <div>
              <span class="detect-name">${String(d.display_class || d.class).replace(/</g, '&lt;')}</span>
              <span class="detect-cat">${String(d.category || 'Object').replace(/</g, '&lt;')}${sciHtml}</span>
            </div>
            <div style="display:flex;align-items:center;gap:8px;">
              <button type="button" class="btn btn-ghost btn-sm detect-flag-btn" title="Report wrong species label for retraining" style="padding:2px 6px;font-size:0.65rem;">Flag</button>
              <span class="detect-conf" style="color:${color};">${pct}%</span>
            </div>
          </div>
          <div class="conf-track">
            <div class="conf-fill" style="width:${pct}%;background:${color};"></div>
          </div>`;
        row.querySelector('.detect-flag-btn')?.addEventListener('click', e => {
          e.stopPropagation();
          const existing = row.querySelector('.feedback-popover');
          if (existing) { existing.remove(); return; }
          const predicted = String(d.display_class || d.class || 'unknown');
          const pop = document.createElement('form');
          pop.className = 'feedback-popover';
          pop.innerHTML = `
            <input type="text" class="feedback-input" placeholder="Correct species for ${predicted.replace(/"/g, '&quot;')}…" aria-label="Corrected species label" required>
            <button type="submit" class="btn btn-primary btn-sm">Save</button>
            <button type="button" class="btn btn-ghost btn-sm feedback-cancel">Cancel</button>`;
          const input = pop.querySelector('.feedback-input');
          pop.querySelector('.feedback-cancel')?.addEventListener('click', ev => {
            ev.stopPropagation();
            pop.remove();
          });
          pop.addEventListener('submit', async ev => {
            ev.preventDefault();
            ev.stopPropagation();
            const corrected = (input?.value || '').trim();
            if (!corrected) return;
            const res = await submitFeedback({
              filename: window._lastEnhanced?._originalFile?.name || 'frame.png',
              predicted_label: predicted,
              corrected_label: corrected,
              confidence: d.confidence,
              bbox: d.bbox || [],
            });
            pop.remove();
            toast(res?.success ? `Saved correction: ${predicted} -> ${corrected}` : 'Could not save feedback', res?.success ? 'ok' : 'error');
          });
          row.appendChild(pop);
          input?.focus();
        });
        row.addEventListener('mouseenter', () => setHoveredDetection(idx));
        row.addEventListener('mouseleave', () => setHoveredDetection(-1));
        dl.appendChild(row);
      });
    }
  }

  window._lastDetect = data;
  maybeAutoBrief();
}

function applyDepth(data) {
  setPipe('depth', data?.success ? 'done' : 'error');
  hide('depthPending');

  if (data?.depth_map) {
    const img = $('depthMapImg');
    if (img) {
      img.src = data.depth_map;
      img.style.display = 'block';
    }
  }

  setText('avgDepth', data?.average_depth != null ? `${(data.average_depth * 100).toFixed(1)}%` : '--');
  setText('depthSourceTag', data?.depth_source === 'fallback' ? 'Heuristic Depth' : 'MiDaS Neural');

  const zones = data?.object_distances || [];
  const total = zones.reduce((sum, z) => sum + (z.pixels || 0), 0) || 1;
  const depthSummary = [];
  zones.forEach(z => {
    const pct = Math.max(4, Math.round(((z.pixels || 0) / total) * 100));
    depthSummary.push({ zone: z.zone, pct });
    const barId = z.zone === 'Near' ? 'dzNear' : z.zone === 'Mid' ? 'dzMid' : 'dzFar';
    const lblId = z.zone === 'Near' ? 'dzNearPct' : z.zone === 'Mid' ? 'dzMidPct' : 'dzFarPct';
    const bar = $(barId);
    if (bar) bar.style.flex = String(pct);
    setText(lblId, `${z.zone} ${pct}%`);
  });
  window._lastDepthZones = depthSummary;
}

function applyWater(data) {
  setPipe('water', data?.success ? 'done' : 'error');
  hide('waterPending');
  show('waterPanel', 'block');

  const visEl = $('visibilityVal');
  if (visEl) {
    visEl.innerHTML = `${data?.visibility_range_meters ?? '--'}<small>m</small>`;
  }
  setText('turbidityLevel', data?.turbidity_level || '--');
  setText('environmentType', data?.environment_type || '--');
  setText('turbidityIdxTag', data?.turbidity_index != null ? `DCP ${Number(data.turbidity_index).toFixed(3)}` : '--');
  const visTxt = data?.visibility_range_meters != null ? `~${data.visibility_range_meters}m` : '--';
  setText('conWaterVal', `${visTxt} · ${data?.turbidity_level || 'Assessed'}`);

  const gauge = $('turbidityGauge');
  if (gauge && data?.turbidity_index != null) {
    const pos = Math.max(2, Math.min(98, Math.round(data.turbidity_index * 100)));
    gauge.style.setProperty('--gauge-pos', `${pos}%`);
  }

  const att = data?.attenuation || {};
  ['Red', 'Green', 'Blue'].forEach(channel => {
    const v = Number(att[channel.toLowerCase()] || 0);
    const pct = `${Math.round(v * 100)}%`;
    const fill = $(`att${channel}`);
    if (fill) fill.style.width = pct;
    setText(`att${channel}Val`, pct);
  });

  window._lastWater = data;
  maybeAutoBrief();
}

async function runAgentBrief(silent = false) {
  const det = window._lastDetect || {};
  const water = window._lastWater || {};
  if (!det.success && !water.success) {
    if (!silent) toast('Analyse an image first to generate an AI Mission Brief', 'info');
    return;
  }
  setText('agentModeTag', 'Synthesizing…');
  try {
    const brief = await generateAgentBrief({
      detections: det.detections || [],
      threat_score: det.threat_score || 0,
      alert_level: det.alert_level || 'Green',
      water,
      depth_zones: window._lastDepthZones || [],
    });
    if (!brief?.success) throw new Error(brief?.error || 'Brief failed');
    window._lastBrief = brief;
    hide('agentBriefEmpty');
    show('agentBriefContent', 'block');
    const briefPanel = $('agentBriefPanel');
    if (briefPanel) {
      briefPanel.classList.remove('is-collapsed');
      const cb = briefPanel.querySelector('.panel-collapse-btn');
      if (cb) {
        cb.textContent = 'Hide';
        cb.setAttribute('aria-expanded', 'true');
      }
    }
    setText('agentModeTag', brief.mode === 'gemini_rag_agent' ? 'Gemini + RAG Agent' : 'Local RAG Agent');
    setText('agentSummaryText', brief.summary || '');

    const hlWrap = $('agentHighlights');
    if (hlWrap) {
      hlWrap.innerHTML = '';
      (brief.highlights || []).forEach(h => {
        const pill = document.createElement('div');
        pill.className = 'brief-pill';
        const k = document.createElement('span');
        k.className = 'brief-pill-k';
        k.textContent = h.label || '';
        const v = document.createElement('span');
        v.className = 'brief-pill-v';
        v.textContent = h.value || '--';
        pill.append(k, v);
        hlWrap.appendChild(pill);
      });
    }

    const eco = $('agentEcoList');
    if (eco) {
      eco.innerHTML = '';
      (brief.ecological_notes || []).forEach(n => {
        const div = document.createElement('div');
        div.className = 'recommend-item';
        div.textContent = n;
        eco.appendChild(div);
      });
    }
    const ops = $('agentOpsList');
    if (ops) {
      ops.innerHTML = '';
      (brief.operational_actions || []).forEach(n => {
        const div = document.createElement('div');
        div.className = 'recommend-item';
        div.textContent = n;
        ops.appendChild(div);
      });
    }
    const refs = $('agentRagRefs');
    if (refs) {
      refs.innerHTML = '';
      (brief.rag_references || []).forEach(r => {
        const pill = document.createElement('span');
        pill.className = 'module-pill ok';
        pill.textContent = `${r.category}: ${r.title}`;
        refs.appendChild(pill);
      });
    }
    if (!silent) toast('AI Mission Brief generated', 'ok');
  } catch (err) {
    setText('agentModeTag', 'Error');
    if (!silent) toast('Could not generate AI Mission Brief', 'error');
  }
}

function maybeAutoBrief() {
  if (window._lastDetect && window._lastWater && !window._lastBrief) {
    runAgentBrief(true);
  }
}

/* ═══════════════════════════════════════════════════════════
   MAIN INTAKE / UNIVERSAL MEDIA ROUTER & ACTIVE RUN CANCEL
   ═══════════════════════════════════════════════════════════ */
const runMgr = {
  imageRunToken: 0,
  imageAbortCtrl: null,
  imageBusy: false,
  mode: 'none', // 'none' | 'image' | 'video' | 'live'
};

function updateMobileDock(mode) {
  runMgr.mode = mode;
  const dock = $('mobileActionDock');
  const primaryBtn = $('btnMobilePrimaryAction');
  if (!dock || !primaryBtn) return;
  if (mode === 'none') {
    dock.classList.remove('visible');
    return;
  }
  dock.classList.add('visible');
  if (mode === 'image') {
    primaryBtn.textContent = 'Download PNG';
    primaryBtn.onclick = () => $('btnDownload')?.click();
  } else if (mode === 'video') {
    primaryBtn.textContent = 'Play / Pause';
    primaryBtn.onclick = () => $('btnVidPlayPause')?.click();
  } else if (mode === 'live') {
    primaryBtn.textContent = 'Stop Feed';
    primaryBtn.onclick = () => $('btnStopLiveCam')?.click();
  }
}

function cancelActiveImageRun() {
  runMgr.imageRunToken++;
  runMgr.imageBusy = false;
  if (runMgr.imageAbortCtrl) {
    try { runMgr.imageAbortCtrl.abort(); } catch (_) {}
    runMgr.imageAbortCtrl = null;
  }
}

function isVideoFile(file) {
  if (!file) return false;
  if (file.type && file.type.startsWith('video/')) return true;
  const name = (file.name || '').toLowerCase();
  return /\.(mp4|mov|webm|avi|mkv|m4v)$/.test(name);
}

function handleFile(file) {
  if (!file) return;
  switchTab('single');

  const hadActive = runMgr.imageBusy || runMgr.mode === 'video' || runMgr.mode === 'live';
  if (hadActive) {
    toast(`Switched to ${file.name || 'new media'}`, 'info');
  }

  if (isVideoFile(file)) {
    cancelActiveImageRun();
    hide('resultsSection');
    window.launchVideoJob?.({ file });
    return;
  }

  // Cancel any in-flight image fetches OR active video job immediately
  cancelActiveImageRun();
  window.cancelActiveVideoRun?.();
  window.hideVideoViews?.();

  const myToken = runMgr.imageRunToken;
  runMgr.imageAbortCtrl = new AbortController();
  runMgr.imageBusy = true;
  const { signal } = runMgr.imageAbortCtrl;

  hide('intakeWorkspace');
  show('resultsSection', 'flex');
  updateMobileDock('image');

  ['enhance', 'detect', 'depth', 'water'].forEach(p => setPipe(p, 'active'));
  show('comparePending', 'flex');
  hide('compareContent');
  ['detectPending', 'depthPending', 'waterPending', 'threatPending'].forEach(id => show(id, 'flex'));
  ['detectStage', 'depthMapImg', 'agentBriefContent'].forEach(id => hide(id));
  show('agentBriefEmpty', 'block');
  setText('agentModeTag', 'Ready');
  setText('activeFileLabel', file.name || 'uploaded_image');
  detectState.detections = [];
  detectState.hoveredIndex = -1;
  window._lastDetect = null;
  window._lastWater = null;
  window._lastBrief = null;
  ['waterPanel', 'threatPanel'].forEach(id => hide(id));

  let remainingStages = 3;
  const markStageDone = () => {
    remainingStages--;
    if (remainingStages <= 0 && myToken === runMgr.imageRunToken) {
      runMgr.imageBusy = false;
    }
  };

  analyzeAll(file, {
    signal,
    onEnhance: data => {
      if (myToken !== runMgr.imageRunToken || signal.aborted) return;
      applyEnhance(file, data);
    },
    onDetect: data => {
      if (myToken !== runMgr.imageRunToken || signal.aborted) return;
      applyDetect(data);
      markStageDone();
    },
    onDepth: data => {
      if (myToken !== runMgr.imageRunToken || signal.aborted) return;
      applyDepth(data);
      markStageDone();
    },
    onWater: data => {
      if (myToken !== runMgr.imageRunToken || signal.aborted) return;
      applyWater(data);
      markStageDone();
    },
    onError: (err, stage) => {
      if (myToken !== runMgr.imageRunToken || signal.aborted || err?.name === 'AbortError') return;
      if (stage) setPipe(stage, 'error');
      if (stage === 'enhance') runMgr.imageBusy = false;
      else markStageDone();
      console.warn(`[pipeline:${stage}]`, err);
      toast(`Stage ${stage || 'analysis'} encountered an error`, 'error');
    },
  });
}

function initDropZone() {
  const dropZone = $('dropZone');
  const fileInput = $('fileInput');
  const globalOverlay = $('globalDropOverlay');
  if (!dropZone || !fileInput) return;

  dropZone.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.classList.add('dragging');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragging'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('dragging');
    if (e.dataTransfer?.files?.[0]) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files?.[0]) handleFile(fileInput.files[0]);
    fileInput.value = '';
  });

  // Global full-window drag & drop so dropping anywhere mid-run switches instantly
  if (globalOverlay) {
    let dragDepth = 0;
    const hasFiles = e => Array.from(e.dataTransfer?.types || []).includes('Files');

    window.addEventListener('dragenter', e => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth++;
      globalOverlay.classList.add('active');
    });
    window.addEventListener('dragover', e => {
      if (!hasFiles(e)) return;
      e.preventDefault();
    });
    window.addEventListener('dragleave', e => {
      if (!hasFiles(e)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) globalOverlay.classList.remove('active');
    });
    window.addEventListener('drop', e => {
      dragDepth = 0;
      globalOverlay.classList.remove('active');
      // If dropped inside Batch dropzone, let Batch handle multiple images
      if (e.target?.closest?.('#batchDropZone')) return;
      const f = e.dataTransfer?.files?.[0];
      if (f) {
        e.preventDefault();
        handleFile(f);
      }
    });
  }

  // Clipboard paste (Ctrl+V / context menu Paste) on the Home Console
  document.addEventListener('paste', e => {
    const singleTab = $('single-tab');
    if (singleTab && !singleTab.classList.contains('active')) return;
    const active = document.activeElement;
    if (active && (
      active.tagName === 'TEXTAREA' ||
      active.isContentEditable ||
      (active.tagName === 'INPUT' && /^(text|search|url|email|password|number)$/i.test(active.type || 'text'))
    )) {
      return;
    }

    const cb = e.clipboardData;
    if (!cb) return;

    const isSupportedMedia = f => Boolean(
      f && ((f.type && f.type.startsWith('image/') && !f.type.includes('svg')) || isVideoFile(f))
    );

    let mediaFile = Array.from(cb.files || []).find(isSupportedMedia) || null;
    if (!mediaFile && cb.items) {
      for (const item of Array.from(cb.items)) {
        if (item.kind === 'file') {
          const candidate = item.getAsFile();
          if (isSupportedMedia(candidate)) {
            mediaFile = candidate;
            break;
          }
        }
      }
    }
    if (!mediaFile) return;

    e.preventDefault();
    let uploadFile = mediaFile;
    if (!uploadFile.name || uploadFile.name === 'image.png') {
      const ext = (uploadFile.type?.split('/')?.[1] || 'png').replace(/[^a-z0-9]/gi, '').toLowerCase() || 'png';
      const prefix = isVideoFile(uploadFile) ? 'pasted_video' : 'pasted_image';
      try {
        uploadFile = new File([uploadFile], `${prefix}_${Date.now()}.${ext}`, {
          type: uploadFile.type || 'image/png',
        });
      } catch (_) {}
    }
    toast(`Pasted ${uploadFile.name || 'media'} from clipboard`, 'info');
    handleFile(uploadFile);
  });
}

/* ═══════════════════════════════════════════════════════════
   1-CLICK UNIFIED SAMPLE SHELF (IMAGE SCENES + ROV VIDEO)
   ═══════════════════════════════════════════════════════════ */
async function initSamples() {
  const grid = $('samplesGrid');
  if (!grid) return;

  try {
    const [imgRes, vidRes] = await Promise.all([
      fetchSamples(),
      fetchVideoSamples().catch(() => ({ samples: [] })),
    ]);
    const imgSamples = imgRes?.samples || [];
    const vidSamples = vidRes?.samples || [];
    if (!imgSamples.length && !vidSamples.length) {
      hide('samplesSection');
      return;
    }

    grid.innerHTML = '';
    imgSamples.forEach(sample => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-card';
      btn.innerHTML = `
        <div class="sample-thumb-wrap">
          <img class="sample-thumb" src="${sample.url}" alt="${sample.title}" loading="lazy">
          <span class="media-type-badge">IMAGE</span>
        </div>
        <div class="sample-meta">
          <div class="sample-name">${sample.title}</div>
          <div class="sample-tag">${sample.tag}</div>
        </div>`;
      btn.addEventListener('click', () => launchSample(sample));
      grid.appendChild(btn);
    });

    vidSamples.forEach(vSample => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-card is-video';
      const posterAttr = vSample.poster ? ` poster="${vSample.poster}"` : '';
      const durBadge = vSample.duration_label || 'VIDEO · 9S';
      btn.innerHTML = `
        <div class="sample-thumb-wrap">
          <video class="sample-thumb" src="${vSample.url}"${posterAttr} autoplay loop muted playsinline preload="metadata" aria-label="${vSample.title}"></video>
          <span class="media-type-badge">${durBadge}</span>
        </div>
        <div class="sample-meta">
          <div class="sample-name">${vSample.title}</div>
          <div class="sample-tag">${vSample.tag}</div>
        </div>`;
      btn.addEventListener('click', () => {
        switchTab('single');
        window.launchVideoJob?.({ sampleId: vSample.id });
      });
      grid.appendChild(btn);
    });

    // Support ?sample=<id> deep links for LinkedIn / portfolio embeds
    const requestedSample = new URLSearchParams(window.location.search).get('sample');
    if (requestedSample) {
      const match = imgSamples.find(s => s.id === requestedSample);
      if (match) await launchSample(match);
    }
  } catch (_) {
    hide('samplesSection');
  }
}

async function launchSample(sample) {
  try {
    toast(`Loading sample: ${sample.title}`, 'info');
    const r = await fetch(sample.url);
    const blob = await r.blob();
    const file = new File([blob], sample.filename, { type: blob.type || 'image/jpeg' });
    handleFile(file);
  } catch (_) {
    toast('Could not load sample image', 'error');
  }
}

/* ═══════════════════════════════════════════════════════════
   ACTIONS, GALLERY & BATCH
   ═══════════════════════════════════════════════════════════ */
function baseName(name = 'image') {
  const idx = name.lastIndexOf('.');
  return idx > 0 ? name.slice(0, idx) : name;
}

function downloadDataUrl(href, filename) {
  const a = document.createElement('a');
  a.href = href;
  a.download = filename;
  a.click();
}

function loadImg(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}

function drawContained(ctx, img, x, y, w, h) {
  const scale = Math.min(w / img.naturalWidth, h / img.naturalHeight);
  const dw = img.naturalWidth * scale;
  const dh = img.naturalHeight * scale;
  const dx = x + (w - dw) * 0.5;
  const dy = y + (h - dh) * 0.5;
  ctx.drawImage(img, dx, dy, dw, dh);
}

async function downloadComparisonCard() {
  const d = window._lastEnhanced;
  const bestSrc = d?.enhanced_image || d?.enhanced_image_hybrid;
  if (!d || !compareState.originalUrl || !bestSrc) {
    toast('Run an enhancement first to export a comparison card', 'error');
    return;
  }
  try {
    const [origImg, enhImg] = await Promise.all([
      loadImg(compareState.originalUrl),
      loadImg(bestSrc),
    ]);

    const W = 1600, H = 900;
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d');

    // Background substrate
    ctx.fillStyle = '#060d14';
    ctx.fillRect(0, 0, W, H);

    // Header
    ctx.fillStyle = '#0b1621';
    ctx.fillRect(0, 0, W, 76);
    ctx.strokeStyle = 'rgba(168, 206, 228, 0.14)';
    ctx.beginPath();
    ctx.moveTo(0, 76);
    ctx.lineTo(W, 76);
    ctx.stroke();

    ctx.font = '700 28px "Space Grotesk", sans-serif';
    ctx.fillStyle = '#edf5f9';
    ctx.fillText('Jal', 40, 48);
    const jalW = ctx.measureText('Jal').width;
    ctx.fillStyle = '#2dd4bf';
    ctx.fillText('Drishti', 40 + jalW, 48);

    ctx.font = '500 16px "JetBrains Mono", monospace';
    ctx.fillStyle = '#a3bccd';
    ctx.fillText('UNDERWATER OPTICAL RESTORATION · RESNET34 U-NET + ANCUTI FUSION', 220, 47);

    // Side-by-side image panes
    const pad = 36;
    const paneY = 104;
    const paneH = 664;
    const paneW = (W - pad * 3) / 2;

    [
      { img: origImg, x: pad, label: 'ORIGINAL RAW', border: 'rgba(168, 206, 228, 0.18)', accent: '#edf5f9' },
      { img: enhImg, x: pad * 2 + paneW, label: (compareState.winnerLabel || 'RESTORED').toUpperCase().slice(0, 22), border: 'rgba(45, 212, 191, 0.45)', accent: '#2dd4bf' },
    ].forEach((p) => {
      ctx.fillStyle = '#03070b';
      ctx.fillRect(p.x, paneY, paneW, paneH);
      drawContained(ctx, p.img, p.x, paneY, paneW, paneH);
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 2;
      ctx.strokeRect(p.x, paneY, paneW, paneH);

      ctx.fillStyle = 'rgba(6, 13, 20, 0.85)';
      ctx.fillRect(p.x + 16, paneY + 16, 180, 32);
      ctx.font = '600 13px "JetBrains Mono", monospace';
      ctx.fillStyle = p.accent;
      ctx.fillText(p.label, p.x + 28, paneY + 37);
    });

    // Bottom metrics bar
    ctx.fillStyle = '#0b1621';
    ctx.fillRect(0, 796, W, 104);
    ctx.strokeStyle = 'rgba(168, 206, 228, 0.14)';
    ctx.beginPath();
    ctx.moveTo(0, 796);
    ctx.lineTo(W, 796);
    ctx.stroke();

    const metrics = [
      ['RESOLUTION', d.size || '--'],
      ['PSNR', d.psnr != null ? `${Number(d.psnr).toFixed(2)} dB` : '--'],
      ['SSIM', d.ssim != null ? Number(d.ssim).toFixed(4) : '--'],
      ['UIQM', d.uiqm != null ? Number(d.uiqm).toFixed(3) : '--'],
      ['UCIQE', d.uciqe != null ? Number(d.uciqe).toFixed(3) : '--'],
      ['EPS', d.eps != null ? Number(d.eps).toFixed(3) : '--'],
      ['LATENCY', d.processing_time != null ? `${Number(d.processing_time).toFixed(2)}s` : '--'],
    ];

    const colW = (W - 80) / metrics.length;
    metrics.forEach(([k, v], i) => {
      const mx = 40 + i * colW;
      ctx.font = '500 12px "JetBrains Mono", monospace';
      ctx.fillStyle = '#7c9cb2';
      ctx.fillText(k, mx, 834);
      ctx.font = '700 22px "JetBrains Mono", monospace';
      ctx.fillStyle = '#edf5f9';
      ctx.fillText(String(v), mx, 866);
    });

    const stem = baseName(d._originalFile?.name || 'jaldrishti');
    downloadDataUrl(canvas.toDataURL('image/png'), `${stem}_jaldrishti_card.png`);
    toast('Exported LinkedIn Split Comparison PNG', 'ok');
  } catch (err) {
    console.warn('[exportCard]', err);
    toast('Could not generate comparison card', 'error');
  }
}

function initActions() {
  $('btnToggleCreatures')?.addEventListener('click', () => {
    const next = !(window.isMarineBgEnabled ? window.isMarineBgEnabled() : true);
    window.setMarineBgEnabled?.(next);
    const btn = $('btnToggleCreatures');
    if (btn) {
      btn.textContent = next ? 'Marine BG: ON' : 'Marine BG: OFF';
      btn.setAttribute('aria-pressed', String(next));
    }
  });

  $('btnGenerateBrief')?.addEventListener('click', () => runAgentBrief(false));

  $('btnDispatchN8n')?.addEventListener('click', async () => {
    const det = window._lastDetect || {};
    const water = window._lastWater || {};
    try {
      const res = await dispatchN8nWebhook({
        filename: window._lastEnhanced?._originalFile?.name || 'frame.png',
        alert_level: det.alert_level || 'Green',
        threat_score: det.threat_score || 0,
        detections: det.detections || [],
        water,
        mission_brief: window._lastBrief || {},
      });
      if (res?.dispatched) {
        toast('Dispatched alert payload to n8n webhook', 'ok');
      } else if (res?.success) {
        toast('n8n preview payload ready (set N8N_WEBHOOK_URL in .env to send live)', 'info');
      } else {
        toast(res?.error || 'n8n dispatch failed', 'error');
      }
    } catch (_) {
      toast('n8n dispatch failed', 'error');
    }
  });

  $('btnExportCard')?.addEventListener('click', downloadComparisonCard);

  $('btnDownload')?.addEventListener('click', () => {
    const d = window._lastEnhanced;
    if (!d) return;
    const stem = baseName(d._originalFile?.name || 'enhanced');
    const src = d.enhanced_image || d.enhanced_image_opencv || d.enhanced_image_hybrid;
    if (src) {
      downloadDataUrl(src, `${stem}_restored.png`);
      toast('Downloaded Restored PNG', 'ok');
    }
  });

  $('btnSaveGallery')?.addEventListener('click', async () => {
    const d = window._lastEnhanced;
    if (!d) return;
    const stem = baseName(d._originalFile?.name || 'image');
    try {
      await saveToGalleryAPI(d.enhanced_image_hybrid, `${stem}_hybrid`, {
        psnr: d.psnr,
        ssim: d.ssim,
        uiqm: d.uiqm,
        uciqe: d.uciqe,
        processing_time: d.processing_time,
      });
      addGalleryItem({
        enhanced_b64: d.enhanced_image_hybrid,
        filename: `${stem}_hybrid`,
        saved_at: new Date().toLocaleTimeString(),
        psnr: d.psnr,
        ssim: d.ssim,
      });
      toast('Saved enhanced frame to Gallery', 'ok');
    } catch (e) {
      toast('Could not save to Gallery', 'error');
    }
  });

  $('btnAnalyzeAnother')?.addEventListener('click', () => {
    cancelActiveImageRun();
    window.cancelActiveVideoRun?.();
    window.hideVideoViews?.();
    hide('resultsSection');
    show('intakeWorkspace', 'grid');
    updateMobileDock('none');
    const input = $('fileInput');
    if (input) input.value = '';
    window._lastEnhanced = null;
  });

  $('btnMobileNewMedia')?.addEventListener('click', () => {
    cancelActiveImageRun();
    window.cancelActiveVideoRun?.();
    window.hideVideoViews?.();
    hide('resultsSection');
    show('intakeWorkspace', 'grid');
    updateMobileDock('none');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  $('btnClearGallery')?.addEventListener('click', async () => {
    try {
      await clearGalleryAPI();
      renderEmptyGallery();
      toast('Gallery cleared', 'info');
    } catch (_) {
      toast('Failed to clear Gallery', 'error');
    }
  });
}

function renderEmptyGallery() {
  const grid = $('galleryGrid');
  if (!grid) return;
  grid.innerHTML = `
    <div class="empty-state">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" width="40" height="40">
        <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>
        <polyline points="21 15 16 10 5 21"/>
      </svg>
      <p>No saved frames yet. Analyse an image and click <strong>Save to Gallery</strong>.</p>
    </div>`;
}

function addGalleryItem(entry) {
  const grid = $('galleryGrid');
  if (!grid) return;
  const empty = grid.querySelector('.empty-state');
  if (empty) empty.remove();

  const card = document.createElement('div');
  card.className = 'media-card';
  card.innerHTML = `
    <img src="${entry.enhanced_b64}" alt="${entry.filename || 'Enhanced'}">
    <div class="media-card-meta">
      <div class="media-card-title">${entry.filename || 'Enhanced Frame'}</div>
      <div class="media-card-scores">
        <span>${entry.saved_at || '--'}</span>
        <span>PSNR ${entry.psnr ? Number(entry.psnr).toFixed(2) : '--'}</span>
        <span>SSIM ${entry.ssim ? Number(entry.ssim).toFixed(3) : '--'}</span>
      </div>
    </div>`;
  card.addEventListener('click', async () => {
    switchTab('single');
    try {
      const res = await fetch(entry.enhanced_b64);
      const blob = await res.blob();
      const file = new File([blob], `${entry.filename || 'gallery'}.png`, { type: blob.type || 'image/png' });
      handleFile(file);
    } catch (_) {
      toast('Failed to reopen gallery frame', 'error');
    }
  });
  grid.prepend(card);
}

async function initGallery() {
  try {
    const res = await fetchGallery();
    if (res?.success && res.entries?.length) {
      res.entries.slice().reverse().forEach(entry => addGalleryItem(entry));
    }
  } catch (_) {}
}

function initBatch() {
  const batchInput = $('batchFileInput');
  const batchZone = $('batchDropZone');
  if (!batchInput) return;

  const runBatch = async files => {
    if (!files.length) return;
    const fill = $('progressFill');
    const progressText = $('progressText');
    const results = $('batchResults');
    results.innerHTML = '';
    show('batchProgress', 'block');
    hide('batchActions');
    window._batchResults = [];

    let done = 0;
    for (const file of files) {
      try {
        const data = await enhance(file);
        done++;
        fill.style.width = `${Math.round((done / files.length) * 100)}%`;
        progressText.textContent = `${done} / ${files.length}`;
        if (data?.success) {
          window._batchResults.push({ data, file });
          const card = document.createElement('div');
          card.className = 'media-card';
          card.innerHTML = `
            <img src="${data.enhanced_image_hybrid}" alt="${file.name}">
            <div class="media-card-meta">
              <div class="media-card-title">${file.name}</div>
              <div class="media-card-scores">
                <span>PSNR ${data.psnr ? Number(data.psnr).toFixed(2) : '--'}</span>
                <span>SSIM ${data.ssim ? Number(data.ssim).toFixed(3) : '--'}</span>
              </div>
            </div>`;
          card.addEventListener('click', () => {
            switchTab('single');
            handleFile(file);
          });
          results.appendChild(card);
        }
      } catch (_) {
        done++;
        fill.style.width = `${Math.round((done / files.length) * 100)}%`;
        progressText.textContent = `${done} / ${files.length}`;
      }
    }
    show('batchActions', 'flex');
    toast(`Batch finished (${window._batchResults.length}/${files.length} enhanced)`, 'ok');
  };

  batchInput.addEventListener('change', () => runBatch(Array.from(batchInput.files || [])));

  if (batchZone) {
    batchZone.addEventListener('dragover', e => { e.preventDefault(); batchZone.classList.add('dragging'); });
    batchZone.addEventListener('dragleave', () => batchZone.classList.remove('dragging'));
    batchZone.addEventListener('drop', e => {
      e.preventDefault();
      batchZone.classList.remove('dragging');
      if (e.dataTransfer?.files?.length) runBatch(Array.from(e.dataTransfer.files));
    });
  }

  $('btnDownloadAllBatch')?.addEventListener('click', () => {
    (window._batchResults || []).forEach(({ data, file }, i) => {
      setTimeout(() => downloadDataUrl(data.enhanced_image_hybrid, `enhanced_${file.name}`), i * 250);
    });
  });

  $('btnClearBatch')?.addEventListener('click', () => {
    $('batchResults').innerHTML = '';
    hide('batchProgress');
    hide('batchActions');
    window._batchResults = [];
    batchInput.value = '';
  });
}

/* ═══════════════════════════════════════════════════════════
   SYSTEM STATUS
   ═══════════════════════════════════════════════════════════ */
async function initStatus() {
  const pill = $('status');
  try {
    const d = await fetchStatus(false);
    window._lastStatusData = d;
    if (pill) {
      pill.classList.remove('ready', 'error');
      pill.classList.add('ready');
      const isDev = document.body.classList.contains('mode-developer');
      if (d.model_loaded) {
        pill.querySelector('.status-text').textContent = isDev
          ? `U-Net Ready · ${(d.device || 'cpu').toUpperCase()}`
          : 'Studio Ready';
      } else {
        pill.querySelector('.status-text').textContent = isDev ? 'OpenCV Mode' : 'Studio Ready';
      }
    }
    setText('deviceInfo', (d.device || 'cpu').toUpperCase());
    setText('profileInfo', (d.runtime_profile || 'balanced').toUpperCase());
    if (d.parameters) setText('paramCount', Number(d.parameters).toLocaleString());

    const mp = $('modulePills');
    if (mp && d.modules) {
      mp.innerHTML = '';
      [
        { key: 'unet', ok: d.model_loaded, label: 'ResNet34 U-Net' },
        { key: 'yolo', ok: d.modules.yolo, label: 'YOLOE-11 + FathomNet + BioCLIP' },
        { key: 'midas', ok: d.modules.midas, label: 'MiDaS Depth' },
        { key: 'video', ok: d.modules.video !== false, label: 'Video BoT-SORT + BiRNN' },
        { key: 'opencv', ok: d.modules.opencv, label: 'OpenCV Optics' },
      ].forEach(mod => {
        const el = document.createElement('div');
        el.className = `module-pill ${mod.ok ? 'ok' : 'warn'}`;
        el.innerHTML = `<span class="module-pill-dot"></span>${mod.label}`;
        mp.appendChild(el);
      });
    }
  } catch (_) {
    if (pill) {
      pill.classList.add('error');
      pill.querySelector('.status-text').textContent = 'API Offline';
    }
  }
}

function initMobileCollapsibles() {
  document.querySelectorAll('.panel[data-mobile-collapsible]').forEach(panel => {
    const btn = panel.querySelector('.panel-collapse-btn');
    if (!btn) return;
    btn.addEventListener('click', () => {
      const collapsed = panel.classList.toggle('is-collapsed');
      btn.textContent = collapsed ? 'Expand' : 'Hide';
      btn.setAttribute('aria-expanded', String(!collapsed));
    });
  });
}

function applyViewMode(mode) {
  const m = mode === 'developer' ? 'developer' : 'consumer';
  document.body.classList.toggle('mode-consumer', m === 'consumer');
  document.body.classList.toggle('mode-developer', m === 'developer');
  try { localStorage.setItem('jal_view_mode', m); } catch (_) {}
  document.querySelectorAll('#viewModeSwitch .seg-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.mode === m);
  });
  // If user switches to Consumer while viewing Developer-only System tab, jump cleanly to Console
  if (m === 'consumer' && document.getElementById('stats-tab')?.classList.contains('active')) {
    switchTab('single');
  }
  // Refresh detection header & status chip text immediately on mode switch
  if (window._lastStatusData) {
    const stText = $('status')?.querySelector('.status-text');
    if (stText) {
      const d = window._lastStatusData;
      stText.textContent = m === 'developer'
        ? (d.model_loaded ? `U-Net Ready · ${(d.device || 'cpu').toUpperCase()}` : 'OpenCV Mode')
        : 'Studio Ready';
    }
  }
  if (window._lastDetect) {
    const cnt = (window._lastDetect.detections || []).length;
    const eng = (m === 'developer' && window._lastDetect.detector_engine) ? ` · ${window._lastDetect.detector_engine}` : '';
    setText('detectCountTag', `${cnt} ${cnt === 1 ? 'target' : 'targets'}${eng}`);
  }
  requestAnimationFrame(() => window._syncSegThumbs?.());
}

function initViewMode(params) {
  const urlMode = (params.get('mode') || '').toLowerCase();
  let initial = 'consumer';
  try {
    const stored = localStorage.getItem('jal_view_mode');
    if (stored === 'developer' || stored === 'consumer') initial = stored;
  } catch (_) {}
  if (urlMode === 'dev' || urlMode === 'developer') initial = 'developer';
  else if (urlMode === 'consumer') initial = 'consumer';
  applyViewMode(initial);

  document.querySelectorAll('#viewModeSwitch .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => applyViewMode(btn.dataset.mode));
  });
}

function initSpotlightTracking() {
  document.addEventListener('pointermove', (e) => {
    const card = e.target?.closest?.('.sample-card');
    if (!card) return;
    const rect = card.getBoundingClientRect();
    card.style.setProperty('--mx', `${e.clientX - rect.left}px`);
    card.style.setProperty('--my', `${e.clientY - rect.top}px`);
  }, { passive: true });
}

function initThemeToggle() {
  const btn = $('btnToggleTheme');
  const sunSvg = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
  const moonSvg = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
  const apply = theme => {
    const t = theme === 'daylight' ? 'daylight' : 'abyss';
    document.documentElement.setAttribute('data-theme', t);
    try { localStorage.setItem('jal_theme', t); } catch (_) {}
    if (btn) {
      btn.innerHTML = t === 'daylight' ? moonSvg : sunSvg;
      btn.title = t === 'daylight' ? 'Switch to Abyss Dark' : 'Switch to Daylight Shallows';
      btn.setAttribute('aria-pressed', String(t === 'daylight'));
    }
  };
  let saved = 'abyss';
  try { saved = localStorage.getItem('jal_theme') || 'abyss'; } catch (_) {}
  apply(saved);
  btn?.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    apply(cur === 'daylight' ? 'abyss' : 'daylight');
  });
}

function positionSegThumb(container) {
  if (!container) return;
  const active = container.querySelector('.tab-btn.active, .seg-btn.active');
  let thumb = container.querySelector(':scope > .seg-thumb');
  if (!active || active.offsetParent === null) {
    if (thumb) thumb.style.opacity = '0';
    return;
  }
  if (!thumb) {
    thumb = document.createElement('span');
    thumb.className = 'seg-thumb';
    thumb.setAttribute('aria-hidden', 'true');
    container.prepend(thumb);
    container.classList.add('has-thumb');
  }
  const cRect = container.getBoundingClientRect();
  const aRect = active.getBoundingClientRect();
  if (aRect.width <= 0) return;
  thumb.style.opacity = '1';
  thumb.style.width = `${aRect.width}px`;
  thumb.style.transform = `translate3d(${aRect.left - cRect.left}px, 0, 0)`;
}

function initSlidingThumbs() {
  const groups = () => Array.from(document.querySelectorAll('.nav-tabs, .seg-group'));
  const syncAll = () => groups().forEach(positionSegThumb);
  groups().forEach(g => {
    g.style.position = 'relative';
    g.addEventListener('click', () => requestAnimationFrame(() => positionSegThumb(g)));
  });
  window.addEventListener('resize', () => requestAnimationFrame(syncAll), { passive: true });
  requestAnimationFrame(syncAll);
  window._syncSegThumbs = syncAll;
}

function initRagSurveyQA() {
  const form = $('ragAskForm');
  const input = $('ragAskInput');
  const out = $('ragAskAnswer');
  if (!form || !input || !out) return;
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    out.style.display = 'block';
    out.textContent = 'Querying Maritime SOPs & survey history…';
    try {
      const res = await askRagSurvey(q);
      if (!res?.success) throw new Error(res?.error || 'Query failed');
      const srcHtml = (res.sources || [])
        .map(s => `<span class="module-pill ok">${String(s.title || s.id).replace(/</g, '&lt;')}</span>`)
        .join('');
      out.innerHTML = `<div>${String(res.answer || '').replace(/</g, '&lt;')}</div>${srcHtml ? `<div class="rag-ask-sources">${srcHtml}</div>` : ''}`;
    } catch (_) {
      out.textContent = 'Could not reach /api/rag/ask.';
    }
  });
}

export function initUI() {
  window.cancelActiveImageRun = cancelActiveImageRun;
  window.updateMobileDock = updateMobileDock;
  initThemeToggle();
  initTabs();
  initRagSurveyQA();
  const params = new URLSearchParams(window.location.search);
  initViewMode(params);
  const tabParam = params.get('tab');
  if (tabParam && tabParam !== 'video' && document.querySelector(`.tab-btn[data-tab="${tabParam}"]`)) {
    if (tabParam !== 'stats' || document.body.classList.contains('mode-developer')) {
      switchTab(tabParam);
    }
  }
  initComparisonStage();
  initSlidingThumbs();
  initDetectionCanvasInteraction();
  initMobileCollapsibles();
  initSpotlightTracking();
  initDropZone();
  initSamples();
  initActions();
  initBatch();
  initStatus();
  initGallery();
}
