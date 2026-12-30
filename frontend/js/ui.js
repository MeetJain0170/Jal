/**
 * ui.js | JalDrishti Oceanographic Vision Console UI Layer
 */

import {
  analyzeAll,
  analyzeScene,
  dataUrlToFile,
  detect,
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
  saveEvaluationReportAPI,
  fetchEvaluationReports,
  fetchV8Capabilities,
  runVisualSearch,
  runAgentZoomRecheck,
  addClassToTaxonomyAPI,
  probeROIAPI,
  exportCoTAPI,
  exportDarwinCoreBlob,
} from './api.js?v=20261227i';

const $ = id => document.getElementById(id);
const setText = (id, val) => { const el = $(id); if (el) el.textContent = val ?? '--'; };
const show = (id, display = 'block') => { const el = $(id); if (el) el.style.display = display; };
const hide = id => { const el = $(id); if (el) el.style.display = 'none'; };
const escHtml = s => String(s ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
const safeImgSrc = src => (typeof src === 'string' && (src.startsWith('data:image/') || src.startsWith('/static/') || src.startsWith('blob:'))) ? src : '';

let _lenis = null;

function initLenisSmoothScroll() {
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
  if (typeof window.Lenis !== 'function') return;
  try {
    _lenis = new window.Lenis({
      duration: 1.05,
      easing: t => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
      touchMultiplier: 1.5,
    });
    const raf = time => {
      if (_lenis) _lenis.raf(time);
      requestAnimationFrame(raf);
    };
    requestAnimationFrame(raf);
  } catch (_) {
    _lenis = null;
  }
}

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
   TABS (Barba-Style View Transitions + Lenis Scroll Reset)
   ═══════════════════════════════════════════════════════════ */
function switchTab(tabName) {
  const apply = () => {
    document.querySelectorAll('.tab-btn').forEach(btn => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-content').forEach(panel => {
      panel.classList.toggle('active', panel.id === `${tabName}-tab`);
    });
    if (_lenis) {
      _lenis.scrollTo(0, { immediate: true });
    } else {
      window.scrollTo({ top: 0, behavior: 'auto' });
    }
    requestAnimationFrame(() => window._syncSegThumbs?.());
  };

  if (typeof document.startViewTransition === 'function' && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    document.startViewTransition(apply);
  } else {
    apply();
  }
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

  // Draw active ROI Probe targeting reticle if user clicked/dragged a region
  if (detectState.probeBoxNorm && Array.isArray(detectState.probeBoxNorm)) {
    const [px1, py1, px2, py2] = detectState.probeBoxNorm;
    ctx.save();
    ctx.strokeStyle = '#38d9d9';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(px1 * w, py1 * h, (px2 - px1) * w, (py2 - py1) * h);
    ctx.fillStyle = 'rgba(56, 217, 217, 0.12)';
    ctx.fillRect(px1 * w, py1 * h, (px2 - px1) * w, (py2 - py1) * h);
    ctx.restore();
  }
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

  async function executeROIProbe(bbox, natW, natH, isPointClick = false) {
    const b64 = window._lastEnhanced?.enhanced_image;
    if (!b64) return;
    detectState.probeBoxNorm = [bbox[0] / natW, bbox[1] / natH, bbox[2] / natW, bbox[3] / natH];
    renderDetectionOverlay();
    const card = $('roiProbeCard');
    if (card) {
      card.style.display = 'block';
      card.innerHTML = '<div style="color:var(--accent);font-family:var(--font-mono);font-size:0.75rem;">Probing selected underwater region via DFN-CLIP + 122-Species BioCLIP + Ocean Atlas RAG…</div>';
    }
    try {
      const visM = Number(window._lastWater?.visibility_range_meters || 12.0);
      const res = await probeROIAPI(b64, bbox, visM, isPointClick);
      const p = res?.probe;
      if (!res?.success || !p) throw new Error(res?.error || 'Probe failed');
      if (Array.isArray(p.bbox) && p.bbox.length >= 4 && natW > 0 && natH > 0) {
        detectState.probeBoxNorm = [p.bbox[0] / natW, p.bbox[1] / natH, p.bbox[2] / natW, p.bbox[3] / natH];
        renderDetectionOverlay();
      }
      const traitsHtml = (p.matched_traits || [])
        .map(t => `<span class="graph-triple-pill">${escHtml(String(t).replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase()))}</span>`)
        .join(' ');
      const geomTxt = [
        p.distance_m != null ? `~${Number(p.distance_m).toFixed(1)}m away` : '',
        p.estimated_size_m != null ? `~${Number(p.estimated_size_m).toFixed(2)}m size` : '',
        p.bearing_deg != null ? `${Number(p.bearing_deg) >= 0 ? '+' : ''}${Number(p.bearing_deg).toFixed(0)}°` : '',
      ].filter(Boolean).join(' · ');
      const aphiaHtml = p.aphia_id ? ` <span class="iucn-chip">WoRMS #${escHtml(p.aphia_id)}</span>` : '';
      const promoteBtn = p.is_background
        ? ''
        : '<button type="button" class="btn btn-primary btn-sm" id="btnPromoteProbe">Add to Taxonomy</button>';
      const staleNotice = p.probe_engine_version !== 'v9.2'
        ? '<div style="margin-bottom:8px;padding:7px 10px;border-radius:7px;background:rgba(245,158,11,0.14);border:1px solid rgba(245,158,11,0.45);color:#fbbf24;font-size:0.74rem;"><strong>Backend restart required:</strong> Your Flask server is still running an older Python process in RAM. Press <code>Ctrl+C</code> and re-run <code>python api.py</code> in your terminal to load the v9.2 Probe ROI engine.</div>'
        : '';
      if (card) {
        card.innerHTML = `
          ${staleNotice}
          <div class="roi-probe-head">
            <div>
              <strong style="color:var(--ink-1);font-size:0.9rem;">${escHtml(p.display_class)}</strong>
              <span class="rag-disc-chip">${escHtml(p.discovery_mode || 'VERIFIED')}</span>${aphiaHtml}
              <div style="font-size:0.73rem;color:var(--ink-2);margin-top:2px;">
                <em>${escHtml(p.scientific_name || '')}</em> · ${escHtml(p.lineage || p.category)} · ${Math.round(Number(p.confidence || 0) * 100)}% · ${escHtml(geomTxt)} (${Number(p.processing_time_ms || 0).toFixed(0)} ms)
              </div>
            </div>
            ${promoteBtn}
          </div>
          ${p.atlas_guidance ? `<div style="color:var(--ink-2);font-size:0.76rem;line-height:1.45;">${escHtml(p.atlas_guidance)}</div>` : ''}
          ${traitsHtml ? `<div class="roi-probe-traits">${traitsHtml}</div>` : ''}`;
        card.querySelector('#btnPromoteProbe')?.addEventListener('click', async () => {
          const rAdd = await addClassToTaxonomyAPI({
            display_class: p.display_class,
            scientific_name: p.scientific_name || '',
            category: p.category || 'Marine Life',
          });
          if (rAdd?.success) {
            toast(`Promoted '${p.display_class}' into live taxonomy (${rAdd.total_taxonomy_classes} classes)!`, 'ok');
            loadV8Capabilities();
          }
        });
      }
    } catch (_) {
      if (card) card.innerHTML = '<div style="color:var(--danger);font-size:0.76rem;">Could not probe selected ROI.</div>';
    }
  }

  let dragStart = null;
  canvas.addEventListener('mousedown', (e) => {
    if (!detectState.probeMode) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    dragStart = { nx: (e.clientX - rect.left) / rect.width, ny: (e.clientY - rect.top) / rect.height };
  });

  canvas.addEventListener('mousemove', (e) => {
    if (detectState.probeMode && dragStart) {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      detectState.probeBoxNorm = [
        Math.min(dragStart.nx, nx), Math.min(dragStart.ny, ny),
        Math.max(dragStart.nx, nx), Math.max(dragStart.ny, ny),
      ];
      renderDetectionOverlay();
    }
  });

  canvas.addEventListener('mouseup', async (e) => {
    if (!detectState.probeMode || !dragStart) return;
    const img = $('annotatedImg');
    const rect = canvas.getBoundingClientRect();
    const start = dragStart;
    dragStart = null;
    if (!img || !rect.width || !rect.height) return;
    const natW = img.naturalWidth || rect.width;
    const natH = img.naturalHeight || rect.height;
    const endNx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const endNy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const dragW = Math.abs(endNx - start.nx);
    const dragH = Math.abs(endNy - start.ny);

    let bbox;
    let isPointClick = false;
    if (dragW >= 0.03 && dragH >= 0.03) {
      // User dragged an explicit precision box around the target!
      bbox = [
        Math.min(start.nx, endNx) * natW,
        Math.min(start.ny, endNy) * natH,
        Math.max(start.nx, endNx) * natW,
        Math.max(start.ny, endNy) * natH,
      ];
    } else {
      // Single click: snap to clicked existing detection bbox if inside one, else tight 14% box + smart auto-frame
      let snapped = null;
      for (let i = detectState.detections.length - 1; i >= 0; i--) {
        const poly = detectState.detections[i].polygon;
        if (Array.isArray(poly) && poly.length >= 3 && pointInPolygon(endNx, endNy, poly)) {
          snapped = detectState.detections[i].bbox;
          break;
        }
      }
      if (Array.isArray(snapped) && snapped.length >= 4) {
        bbox = [Number(snapped[0]), Number(snapped[1]), Number(snapped[2]), Number(snapped[3])];
      } else {
        isPointClick = true;
        const cx = endNx * natW;
        const cy = endNy * natH;
        const bw = Math.max(56, natW * 0.14);
        const bh = Math.max(56, natH * 0.14);
        bbox = [
          Math.max(0, cx - bw * 0.5),
          Math.max(0, cy - bh * 0.5),
          Math.min(natW, cx + bw * 0.5),
          Math.min(natH, cy + bh * 0.5),
        ];
      }
    }
    await executeROIProbe(bbox, natW, natH, isPointClick);
  });

  canvas.addEventListener('mouseleave', () => setHoveredDetection(-1));
  window.addEventListener('resize', () => renderDetectionOverlay(), { passive: true });
}

function renderSonarRadar(detections) {
  const cvs = $('sonarRangeCanvas');
  if (!cvs) return;
  const ctx = cvs.getContext('2d');
  if (!ctx) return;
  const w = cvs.width;
  const h = cvs.height;
  ctx.clearRect(0, 0, w, h);

  const ox = w * 0.5;
  const oy = h - 8;
  const maxR = h - 14;
  // Concentric range arcs (5m, 10m, 15m) + FOV cone (-36°..+36°)
  ctx.strokeStyle = 'rgba(56, 217, 217, 0.22)';
  ctx.lineWidth = 1;
  [0.35, 0.68, 1.0].forEach(frac => {
    ctx.beginPath();
    ctx.arc(ox, oy, maxR * frac, -Math.PI * 0.80, -Math.PI * 0.20);
    ctx.stroke();
  });
  [-36, 0, 36].forEach(deg => {
    const rad = (-90 + deg) * (Math.PI / 180);
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(ox + Math.cos(rad) * maxR, oy + Math.sin(rad) * maxR);
    ctx.stroke();
  });
  // Plot each detected target by metric range & bearing
  const maxRangeM = 18.0;
  (detections || []).forEach(d => {
    const dist = d.distance_m != null ? Math.min(maxRangeM, Math.max(1.0, Number(d.distance_m))) : 8.0;
    const bearing = d.bearing_deg != null ? Math.max(-36, Math.min(36, Number(d.bearing_deg))) : 0;
    const r = (dist / maxRangeM) * maxR;
    const rad = (-90 + bearing) * (Math.PI / 180);
    const px = ox + Math.cos(rad) * r;
    const py = oy + Math.sin(rad) * r;
    const col = THREAT_COLORS[d.category] || '#38d9d9';
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(px, py, d.category === 'Security Threat' ? 4.2 : 3.0, 0, Math.PI * 2);
    ctx.fill();
  });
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
  if (runMgr.enhanceTimer) { clearInterval(runMgr.enhanceTimer); runMgr.enhanceTimer = null; }
  const enhElapsed = data.processing_time != null
    ? Number(data.processing_time)
    : (runMgr.enhanceT0 ? (performance.now() - runMgr.enhanceT0) / 1000 : null);
  const enhSec = enhElapsed != null ? `${fmt(enhElapsed, 2)}s` : '--';
  setText('procTime', enhSec);
  setText('enhanceTimeTag', enhElapsed != null ? `Enhanced in ${enhSec}` : '--');
  // Start live detection timer as soon as enhancement hands off to detection
  runMgr.detectT0 = performance.now();
  if (runMgr.detectTimer) clearInterval(runMgr.detectTimer);
  runMgr.detectTimer = setInterval(() => {
    const s = ((performance.now() - runMgr.detectT0) / 1000).toFixed(1);
    setText('detectTimeTag', `Detecting ${s}s…`);
  }, 100);
  setText('activeFileLabel', file.name || 'uploaded_image');

  const evalLbl = ev.delta_uiqm != null ? `+${Number(ev.delta_uiqm).toFixed(1)} Clarity Lift` : 'Color & Haze Cleared';
  setText('conClarityVal', data.winner_engine === 'unet_guided' ? 'Neural Restored' : 'Color & Haze Cleared');
  if (ev.delta_uiqm != null && Number(ev.delta_uiqm) > 0) {
    setText('conClarityVal', `${evalLbl}`);
  }

  // Developer Mode: render all auto-evaluated enhancement candidates (Ancuti vs UIFM Physics vs U-Net)
  const candBar = $('enhanceCandidatesBar');
  if (candBar) {
    const cands = ev.candidates || [];
    if (cands.length) {
      candBar.style.display = 'grid';
      candBar.innerHTML = cands.map(c => {
        const isWin = c.engine === ev.winner;
        const lbl = escHtml(c.label || c.engine);
        return `
          <div class="cand-pill ${isWin ? 'winner' : ''}">
            <div class="cand-pill-head">
              <span>${lbl}</span>
              <span style="color:${isWin ? 'var(--accent)' : 'var(--ink-3)'};">${isWin ? 'WINNER ' : ''}${Number(c.composite_score || 0).toFixed(3)}</span>
            </div>
            <div class="cand-pill-meta">UIQM ${Number(c.uiqm || 0).toFixed(2)} · UCIQE ${Number(c.uciqe || 0).toFixed(3)} · SSIM ${Number(c.ssim || 0).toFixed(3)}</div>
          </div>`;
      }).join('');
    } else {
      candBar.style.display = 'none';
    }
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

  if (runMgr.detectTimer) { clearInterval(runMgr.detectTimer); runMgr.detectTimer = null; }
  const isDev = document.body.classList.contains('mode-developer');
  const engineShort = (isDev && data?.detector_engine) ? ` · ${data.detector_engine}` : '';
  setText('detectCountTag', `${detections.length} ${detections.length === 1 ? 'target' : 'targets'}${engineShort}`);
  const detElapsed = data?.processing_time != null
    ? Number(data.processing_time)
    : (runMgr.detectT0 ? (performance.now() - runMgr.detectT0) / 1000 : null);
  const detSec = detElapsed != null ? `${detElapsed.toFixed(2)}s` : '--';
  setText('detectTime', detSec);
  setText('detectTimeTag', detElapsed != null ? `Detected in ${detSec}` : '--');

  if (detections.length) {
    const names = [...new Set(detections.map(d => d.display_class || d.class))];
    const preview = names.slice(0, 2).join(', ') + (names.length > 2 ? ` +${names.length - 2}` : '');
    setText('conTargetsVal', `${detections.length} (${preview})`);
  } else {
    setText('conTargetsVal', 'Open Water / Clear Frame');
  }

  const score = Math.round(data?.threat_score || 0);
  setText('threatScoreVal', String(score));

  // v9 3-Axis Risk Breakdown & Top-Down Polar Sonar Radar
  const axes = data?.axes || { security: 0, safety: 0, ecological: 0 };
  setText('axisSecVal', String(Math.round(axes.security || 0)));
  setText('axisSafVal', String(Math.round(axes.safety || 0)));
  setText('axisEcoVal', String(Math.round(axes.ecological || 0)));
  const fSec = $('axisSecFill'); if (fSec) fSec.style.width = `${Math.min(100, axes.security || 0)}%`;
  const fSaf = $('axisSafFill'); if (fSaf) fSaf.style.width = `${Math.min(100, axes.safety || 0)}%`;
  const fEco = $('axisEcoFill'); if (fEco) fEco.style.width = `${Math.min(100, axes.ecological || 0)}%`;
  renderSonarRadar(detections);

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
          ? ` <span style="opacity:0.7;font-style:italic;">· ${escHtml(d.scientific_name)}</span>`
          : '';
        const iucn = String(d.iucn_status || '').trim();
        const iucnHtml = (iucn && iucn !== 'N/A')
          ? `<span class="iucn-chip ${iucn === 'CR' || iucn === 'EN' ? 'crit' : ''}" title="IUCN Red List Conservation Status">IUCN ${escHtml(iucn)}</span>`
          : '';
        const distHtml = d.distance_m != null
          ? `<span class="iucn-chip" title="Estimated Beer-Lambert range &amp; physical length">~${Number(d.distance_m).toFixed(1)}m${d.estimated_size_m != null ? ` · ${Number(d.estimated_size_m).toFixed(2)}m` : ''}</span>`
          : '';
        const ragBadge = d.rag_discovery
          ? `<span class="rag-disc-chip" title="Resolved via Zero-Shot Cross-Modal Ocean Atlas RAG">RAG-DISCOVERED</span>`
          : '';
        row.innerHTML = `
          <div class="detect-row-top">
            <div>
              <span class="detect-name">${escHtml(d.display_class || d.class)}</span>${ragBadge}${iucnHtml}${distHtml}
              <span class="detect-cat">${escHtml(d.category || 'Object')}${sciHtml}</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <button type="button" class="btn btn-ghost btn-sm dev-only detect-zoom-btn" title="Agentic Vision Tool: 2x padded crop re-verification via BioCLIP" style="padding:2px 6px;font-size:0.65rem;">Zoom Check</button>
              <button type="button" class="btn btn-ghost btn-sm detect-flag-btn" title="Report wrong species label for retraining &amp; Reflexion memory" style="padding:2px 6px;font-size:0.65rem;">Flag</button>
              <span class="detect-conf" style="color:${color};">${pct}%</span>
            </div>
          </div>
          <div class="conf-track">
            <div class="conf-fill" style="width:${pct}%;background:${color};"></div>
          </div>`;
        row.querySelector('.detect-zoom-btn')?.addEventListener('click', async e => {
          e.stopPropagation();
          const btn = e.currentTarget;
          const imgB64 = window._lastEnhanced?.enhanced_image;
          if (!imgB64 || !Array.isArray(d.bbox)) {
            toast('Zoom Recheck requires restored frame & bounding box', 'error');
            return;
          }
          btn.disabled = true;
          btn.textContent = 'Checking…';
          try {
            const res = await runAgentZoomRecheck(imgB64, d.bbox);
            const rc = res?.recheck;
            if (!res?.success || !rc) throw new Error(res?.error || 'Recheck unavailable');
            if (rc.rejected_as_distractor) {
              toast('Zoom Recheck: likely background distractor (recommend flagging)', 'info');
            } else {
              toast(`Zoom Recheck: ${rc.display_class} (${Math.round((rc.confidence || 0) * 100)}%)`, 'ok');
            }
          } catch (_) {
            toast('Zoom Recheck failed', 'error');
          } finally {
            btn.disabled = false;
            btn.textContent = 'Zoom Check';
          }
        });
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
  const ds = $('detectStage');
  const tp = $('threatPanel');
  [ds, tp].forEach(el => {
    if (!el) return;
    el.classList.remove('panel-reveal');
    void el.offsetWidth;
    el.classList.add('panel-reveal');
    el.closest('.panel')?.setAttribute('aria-busy', 'false');
  });
  requestAnimationFrame(() => _lenis?.resize?.());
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
      img.classList.remove('panel-reveal');
      void img.offsetWidth;
      img.classList.add('panel-reveal');
      img.closest('.panel')?.setAttribute('aria-busy', 'false');
    }
  }
  requestAnimationFrame(() => _lenis?.resize?.());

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
  window._lastDepth = data;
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
  const wp = $('waterPanel');
  if (wp) {
    wp.classList.remove('panel-reveal');
    void wp.offsetWidth;
    wp.classList.add('panel-reveal');
    wp.closest('.panel')?.setAttribute('aria-busy', 'false');
  }
  requestAnimationFrame(() => _lenis?.resize?.());
  maybeAutoBrief();
}

async function runAgentBrief(silent = false) {
  const det = window._lastDetect || {};
  const water = window._lastWater || {};
  if (!det.success && !water.success) {
    if (!silent) toast('Analyse an image first to generate an AI Mission Brief', 'info');
    return;
  }
  const btn = $('btnGenerateBrief');
  if (btn && !silent) {
    btn.disabled = true;
    btn.textContent = 'Refreshing…';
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
        pill.className = `module-pill ${r.crag_grade === 'correct' ? 'ok' : 'warn'}`;
        const gradeTxt = r.crag_grade ? ` [${String(r.crag_grade).toUpperCase()}]` : '';
        pill.textContent = `${r.category}: ${r.title}${gradeTxt}`;
        refs.appendChild(pill);
      });
    }

    // Developer Mode: populate v8 ReAct Agent Trace, LightRAG Entity Triples & n8n HITL tier
    const wb = $('devAgentWorkbench');
    if (wb) {
      const trace = brief.agent_trace || [];
      const ragMeta = brief.rag_meta || {};
      const hitl = brief.hitl_routing || {};
      if (trace.length || (ragMeta.graph_triples || []).length) {
        wb.style.display = 'block';
        const hitlBadge = $('devHitlBadge');
        if (hitlBadge && hitl.tier) {
          hitlBadge.textContent = `${hitl.tier}${hitl.requires_human_approval ? ' · APPROVAL REQUIRED' : ''}`;
          hitlBadge.className = 'hitl-tier-badge' + (hitl.tier.includes('RED') ? ' red' : hitl.tier.includes('YELLOW') ? ' yellow' : '');
        }
        const traceList = $('devAgentTraceList');
        if (traceList) {
          traceList.innerHTML = trace.map(t => `
            <div class="agent-trace-row">
              <span class="agent-trace-step">#${Number(t.step || 0)}</span>
              <div>
                <div class="agent-trace-tool">${escHtml(t.tool)} <span style="opacity:0.65;">(${escHtml(t.status)})</span></div>
                <div class="agent-trace-desc">${escHtml(t.summary)}</div>
              </div>
              <span class="agent-trace-ms">${Number(t.latency_ms || 0).toFixed(1)} ms</span>
            </div>`).join('');
        }
        setText(
          'devCragMeta',
          `CRAG: ${String(ragMeta.crag_grade || 'ok').toUpperCase()} · ${ragMeta.graph_entities_matched || 0} entities · ${ragMeta.graph_hops || 0} hops`
        );
        const triplesEl = $('devGraphTriples');
        if (triplesEl) {
          const triples = ragMeta.graph_triples || [];
          triplesEl.innerHTML = triples.length
            ? triples.map(tr => `
                <span class="graph-triple-pill">
                  <strong>${escHtml(tr.subject)}</strong>
                  <em>${escHtml(tr.relation)}</em>
                  ${escHtml(tr.object)}
                </span>`).join('')
            : '<span style="color:var(--ink-3);font-size:0.74rem;">No entity triples matched for this frame.</span>';
        }
      } else {
        wb.style.display = 'none';
      }
    }
    if (!silent) toast('AI Mission Brief refreshed', 'ok');
    autoSaveEvaluationReport();
  } catch (err) {
    console.warn('[runAgentBrief]', err);
    setText('agentModeTag', 'Error');
    if (!silent) toast(`Could not generate AI Mission Brief: ${err?.message || 'error'}`, 'error');
  } finally {
    const btn = $('btnGenerateBrief');
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Refresh Insights';
    }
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
  if (runMgr.enhanceTimer) { clearInterval(runMgr.enhanceTimer); runMgr.enhanceTimer = null; }
  if (runMgr.detectTimer) { clearInterval(runMgr.detectTimer); runMgr.detectTimer = null; }
  runMgr.enhanceT0 = performance.now();
  runMgr.detectT0 = 0;
  runMgr.enhanceTimer = setInterval(() => {
    const s = ((performance.now() - runMgr.enhanceT0) / 1000).toFixed(1);
    setText('enhanceTimeTag', `Enhancing ${s}s…`);
  }, 100);
  setText('agentModeTag', 'Ready');
  setText('enhanceTimeTag', 'Enhancing 0.0s…');
  setText('detectTimeTag', 'Waiting…');
  setText('procTime', '--');
  setText('detectTime', '--');
  setText('detectCountTag', 'Scanning…');
  setText('turbidityIdxTag', 'Analyzing…');
  setText('avgDepth', '--');
  setText('dzNearPct', 'Near');
  setText('dzMidPct', 'Mid');
  setText('dzFarPct', 'Far');
  ['dzNear', 'dzMid', 'dzFar'].forEach((id, idx) => {
    const b = $(id);
    if (b) b.style.flex = idx === 1 ? '34' : '33';
  });
  setText('activeFileLabel', file.name || 'uploaded_image');
  detectState.detections = [];
  detectState.hoveredIndex = -1;
  detectState.probeBoxNorm = null;
  hide('roiProbeCard');
  window._lastDetect = null;
  window._lastDepth = null;
  window._lastDepthZones = [];
  window._lastWater = null;
  window._lastBrief = null;
  ['waterPanel', 'threatPanel'].forEach(id => hide(id));
  $('resultsSection')?.querySelectorAll('.panel').forEach(p => p.setAttribute('aria-busy', 'true'));
  requestAnimationFrame(() => _lenis?.resize?.());

  let remainingStages = 3;
  const markStageDone = () => {
    remainingStages--;
    if (remainingStages <= 0 && myToken === runMgr.imageRunToken) {
      runMgr.imageBusy = false;
    }
  };

  analyzeAll(file, {
    signal,
    promptPreset: $('promptPresetSelect')?.value || 'all',
    customPrompts: $('customPromptInput')?.value?.trim() || '',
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

function buildEvaluationReport() {
  const enh = window._lastEnhanced || {};
  const det = window._lastDetect || {};
  const dep = window._lastDepth || {};
  const zones = window._lastDepthZones || [];
  const water = window._lastWater || {};
  const brief = window._lastBrief || {};

  const filename = enh._originalFile?.name || $('activeFileLabel')?.textContent || 'frame';
  const ts = new Date().toISOString();
  const dets = det.detections || [];
  const att = water.attenuation || {};
  const zoneStr = zones.length
    ? zones.map(z => `${z.zone} ${z.pct}%`).join(' | ')
    : '--';

  const lines = [
    `# JalDrishti Evaluation Report — ${filename}`,
    `- **Timestamp:** ${ts}`,
    `- **Resolution:** ${enh.size || '--'} | **Enhancement Engine:** ${enh.winner_label || enh.winner_engine || '--'} (${enh.processing_time ?? '--'}s)`,
    `- **Restoration Metrics:** PSNR ${enh.psnr != null ? Number(enh.psnr).toFixed(2) + ' dB' : '--'} | SSIM ${enh.ssim != null ? Number(enh.ssim).toFixed(4) : '--'} | UIQM ${enh.uiqm != null ? Number(enh.uiqm).toFixed(3) : '--'} | UCIQE ${enh.uciqe != null ? Number(enh.uciqe).toFixed(3) : '--'} | EPS ${enh.eps != null ? Number(enh.eps).toFixed(3) : '--'}`,
    '',
    `## Threat Analysis`,
    `- **Threat Score:** ${det.threat_score != null ? Number(det.threat_score).toFixed(1) : '--'}/100`,
    `- **Operational Alert:** ${det.alert_level || '--'}`,
    `- **Detector Engine:** ${det.detector_engine || det.detector_revision || '--'} (${det.processing_time != null ? Number(det.processing_time).toFixed(2) + 's' : '--'})`,
    `- **Recommendations:** ${(det.recommendations || []).join(' ; ') || 'Continue routine monitoring.'}`,
    '',
    `## Detected Objects (${dets.length})`,
  ];

  if (!dets.length) {
    lines.push('- None above confidence threshold.');
  } else {
    lines.push('| # | Class | Scientific Name | Category | Confidence | Source | BBox |');
    lines.push('|---|---|---|---|---|---|---|');
    dets.forEach((d, i) => {
      const cls = d.display_class || d.class || 'Unknown';
      const sci = d.scientific_name || '--';
      const cat = d.category || '--';
      const conf = `${(Number(d.confidence || 0) * 100).toFixed(1)}%`;
      const src = d.source || '--';
      const box = Array.isArray(d.bbox) ? `[${d.bbox.map(v => Math.round(v)).join(', ')}]` : '--';
      lines.push(`| ${i + 1} | ${cls} | ${sci} | ${cat} | ${conf} | ${src} | ${box} |`);
    });
  }

  lines.push(
    '',
    `## Monocular Depth Topography`,
    `- **Engine:** ${dep.depth_source === 'fallback' ? 'Heuristic Fallback' : 'MiDaS Neural'}`,
    `- **Mean Relative Depth:** ${dep.average_depth != null ? (Number(dep.average_depth) * 100).toFixed(1) + '%' : '--'}`,
    `- **Zones:** ${zoneStr}`,
    '',
    `## Environmental Water Optics`,
    `- **Visibility:** ${water.visibility_range_meters != null ? water.visibility_range_meters + 'm' : '--'}`,
    `- **Turbidity:** ${water.turbidity_level || '--'} (DCP ${water.turbidity_index != null ? Number(water.turbidity_index).toFixed(3) : '--'})`,
    `- **Optical Regime:** ${water.environment_type || '--'}`,
    `- **Spectral Attenuation (R / G / B):** ${Math.round(Number(att.red || 0) * 100)}% / ${Math.round(Number(att.green || 0) * 100)}% / ${Math.round(Number(att.blue || 0) * 100)}%`,
    '',
    `## AI Mission Brief (${brief.mode || 'pending'})`,
    brief.summary ? brief.summary : '_Not generated yet._',
  );

  if (brief.ecological_notes?.length) {
    lines.push('', '### Marine Ecology & Clarity');
    brief.ecological_notes.forEach(n => lines.push(`- ${n}`));
  }
  if (brief.operational_actions?.length) {
    lines.push('', '### Practical Guidance & Safety');
    brief.operational_actions.forEach(a => lines.push(`- ${a}`));
  }
  if (brief.rag_references?.length) {
    lines.push('', `- **RAG Citations:** ${brief.rag_references.map(r => `${r.category}: ${r.title}`).join(' | ')}`);
  }

  return lines.join('\n');
}

async function copyEvaluationReport() {
  if (!window._lastEnhanced && !window._lastDetect) {
    toast('Analyze an image first to copy its report', 'info');
    return;
  }
  const report = buildEvaluationReport();
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(report);
    } else {
      throw new Error('fallback');
    }
    toast('Copied full evaluation report to clipboard', 'ok');
  } catch (_) {
    try {
      const ta = document.createElement('textarea');
      ta.value = report;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      toast('Copied full evaluation report to clipboard', 'ok');
    } catch (__) {
      toast('Clipboard permission denied', 'error');
    }
  }
}

let _lastSavedEvalToken = -1;

async function autoSaveEvaluationReport() {
  if (_lastSavedEvalToken === runMgr.imageRunToken) return;
  const enh = window._lastEnhanced;
  const det = window._lastDetect;
  if (!enh || !det) return;
  _lastSavedEvalToken = runMgr.imageRunToken;

  const water = window._lastWater || {};
  const dep = window._lastDepth || {};
  const brief = window._lastBrief || {};
  const markdown_report = buildEvaluationReport();

  try {
    await saveEvaluationReportAPI({
      filename: enh._originalFile?.name || $('activeFileLabel')?.textContent || 'frame.jpg',
      image_b64: enh.enhanced_image || enh.enhanced_image_opencv || enh.enhanced_image_hybrid || '',
      detector_engine: det.detector_engine || det.detector_revision || '',
      alert_level: det.alert_level || 'Green',
      threat_score: det.threat_score || 0,
      detection_count: (det.detections || []).length,
      psnr: enh.psnr,
      ssim: enh.ssim,
      uiqm: enh.uiqm,
      visibility_m: water.visibility_range_meters,
      markdown_report,
      payload: {
        detections: det.detections || [],
        recommendations: det.recommendations || [],
        depth_zones: window._lastDepthZones || [],
        average_depth: dep.average_depth,
        water,
        brief,
      },
    });
    loadEvaluationLog();
  } catch (_) {}
}

async function loadEvaluationLog() {
  const grid = $('evalReportsGrid');
  if (!grid) return;
  try {
    const res = await fetchEvaluationReports(40);
    const reports = res?.reports || [];
    setText('evalReportCount', `${reports.length} saved ${reports.length === 1 ? 'run' : 'runs'}`);
    if (!reports.length) return;
    grid.innerHTML = '';
    reports.forEach(r => {
      const card = document.createElement('div');
      card.className = 'media-card';
      const imgHtml = r.image_url
        ? `<img src="${escHtml(r.image_url)}" alt="${escHtml(r.filename)}" loading="lazy" decoding="async">`
        : '';
      const alertCls = (r.alert_level || 'Green').toLowerCase();
      card.innerHTML = `
        ${imgHtml}
        <div class="media-card-meta">
          <div class="media-card-title">#${r.id} · ${escHtml(r.filename)}</div>
          <div class="media-card-scores">
            <span class="alert-badge ${escHtml(alertCls)}" style="padding:2px 6px;font-size:0.65rem;">${escHtml(r.alert_level || 'Green')} ${Math.round(Number(r.threat_score || 0))}</span>
            <span>${r.detection_count || 0} dets</span>
            <span>UIQM ${r.uiqm != null ? Number(r.uiqm).toFixed(2) : '--'}</span>
          </div>
          <div style="margin-top:8px;display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span style="font-size:0.68rem;color:var(--ink-3);font-family:var(--font-mono);">${escHtml((r.created_at || '').replace('T', ' ').slice(0, 16))}</span>
            <button type="button" class="btn btn-ghost btn-sm eval-copy-btn">Copy MD</button>
          </div>
        </div>`;
      card.querySelector('.eval-copy-btn')?.addEventListener('click', async e => {
        e.stopPropagation();
        try {
          await navigator.clipboard.writeText(r.markdown_report || '');
          toast(`Copied Report #${r.id}`, 'ok');
        } catch (_) {
          toast('Clipboard permission denied', 'error');
        }
      });
      grid.appendChild(card);
    });
  } catch (_) {}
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

  $('btnRefreshEvalLog')?.addEventListener('click', loadEvaluationLog);

  $('btnCopyReport')?.addEventListener('click', copyEvaluationReport);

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
  const safeSrc = safeImgSrc(entry.enhanced_b64);
  const safeName = escHtml(entry.filename || 'Enhanced Frame');
  card.innerHTML = `
    <img src="${safeSrc}" alt="${safeName}" decoding="async">
    <div class="media-card-meta">
      <div class="media-card-title">${safeName}</div>
      <div class="media-card-scores">
        <span>${escHtml(entry.saved_at || '--')}</span>
        <span>PSNR ${entry.psnr ? Number(entry.psnr).toFixed(2) : '--'}</span>
        <span>SSIM ${entry.ssim ? Number(entry.ssim).toFixed(3) : '--'}</span>
      </div>
    </div>`;
  card.addEventListener('click', async () => {
    switchTab('single');
    try {
      const file = await dataUrlToFile(entry.enhanced_b64, `${entry.filename || 'gallery'}.png`);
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
          const safeSrc = safeImgSrc(data.enhanced_image_hybrid || data.enhanced_image);
          const safeName = escHtml(file.name);
          card.innerHTML = `
            <img src="${safeSrc}" alt="${safeName}" decoding="async">
            <div class="media-card-meta">
              <div class="media-card-title">${safeName}</div>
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
  // Clean native CSS active pills (zero JS bounding-box drift across flex/grid resizes)
  window._syncSegThumbs = () => {};
}

function initRagSurveyQA() {
  const form = $('ragAskForm');
  const input = $('ragAskInput');
  const out = $('ragAskAnswer');
  const btn = $('btnRagAsk');
  if (!form || !input || !out) return;
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    if (btn) { btn.disabled = true; btn.textContent = 'Asking…'; }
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
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = 'Ask RAG'; }
    }
  });
}

function initVisualSearch() {
  const btn = $('btnVisualSearch');
  const box = $('visualSearchBox');
  const grid = $('visualMatchGrid');
  if (!btn || !box || !grid) return;
  btn.addEventListener('click', async () => {
    const b64 = window._lastEnhanced?.enhanced_image;
    if (!b64) {
      toast('Analyze an image first to search similar sightings', 'info');
      return;
    }
    btn.disabled = true;
    btn.textContent = 'Searching…';
    try {
      const res = await runVisualSearch(b64);
      const matches = res?.matches || [];
      box.style.display = 'block';
      if (!matches.length) {
        grid.innerHTML = '<div style="color:var(--ink-3);font-size:0.8rem;">No historical sightings indexed yet. Analyze a few images to build the visual index!</div>';
      } else {
        grid.innerHTML = matches.map(m => {
          const simPct = Math.round(Number(m.similarity || 0) * 100);
          const lbls = (m.labels || []).slice(0, 2).join(', ') || 'Open Water';
          const imgUrl = (typeof m.image_url === 'string' && m.image_url.startsWith('/api/reports/')) ? m.image_url : '';
          return `
            <div class="visual-match-card">
              ${imgUrl ? `<img src="${escHtml(imgUrl)}" alt="Historical sighting" loading="lazy">` : ''}
              <div class="visual-match-meta">
                <div><strong>${simPct}% match</strong> · ${escHtml(m.alert_level || 'Green')}</div>
                <div style="opacity:0.8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${escHtml(lbls)}</div>
              </div>
            </div>`;
        }).join('');
      }
    } catch (_) {
      toast('Visual similarity search failed', 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Similar Sightings';
    }
  });
}

async function loadV8Capabilities() {
  try {
    const c = await fetchV8Capabilities();
    if (!c?.success) return;
    setText('v8TaxonomyCount', `${c.taxonomy_classes || 0} taxonomy + ${c.ocean_atlas_concepts || 0} Atlas`);
    setText('v8GraphNodes', `${c.graph_nodes || 0} nodes`);
    setText('v8ReflexionCount', `${c.reflexion_lessons || 0} learned rules`);
    setText('v8VisualFrames', `${c.visual_index_frames || 0} indexed frames`);
    if (c.sla_targets) {
      setText('v9SlaTargets', `Enhance <${c.sla_targets.enhance_sec}s · Scene <${c.sla_targets.detect_budget_sec}s`);
    }
    if (c.tracker_engine) setText('v8TrackerEngine', c.tracker_engine);
    if (c.rag_engine) setText('v8RagEngine', c.rag_engine);
    if (c.mcp_server) setText('v8McpServer', c.mcp_server);
  } catch (_) {}
}

function initOpenVocabAndTaxonomyControls() {
  const probeBtn = $('btnProbeMode');
  if (probeBtn) {
    probeBtn.addEventListener('click', () => {
      detectState.probeMode = !detectState.probeMode;
      probeBtn.setAttribute('aria-pressed', String(detectState.probeMode));
      probeBtn.textContent = detectState.probeMode ? 'Probe Anywhere: ON' : 'Probe Anywhere: OFF';
      probeBtn.classList.toggle('btn-warm', detectState.probeMode);
      $('detectOverlayCanvas')?.classList.toggle('is-probing', detectState.probeMode);
      if (detectState.probeMode) {
        toast('Click anywhere on the underwater image to identify & measure via Ocean Atlas RAG!', 'info');
      }
    });
  }

  $('btnExportDwC')?.addEventListener('click', async () => {
    const dets = detectState.detections || [];
    if (!dets.length) { toast('Run an analysis first to export Darwin Core CSV', 'info'); return; }
    try {
      const blob = await exportDarwinCoreBlob({
        filename: window._lastEnhanced?._originalFile?.name || 'frame.jpg',
        detections: dets,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'jaldrishti_darwin_core.csv';
      a.click();
      URL.revokeObjectURL(url);
      toast('Exported OBIS Darwin Core CSV', 'ok');
    } catch (_) { toast('Darwin Core export failed', 'error'); }
  });

  $('btnExportCoT')?.addEventListener('click', async () => {
    const dets = detectState.detections || [];
    if (!dets.length) { toast('Run an analysis first to export Cursor-on-Target JSON', 'info'); return; }
    try {
      const cot = await exportCoTAPI({
        filename: window._lastEnhanced?._originalFile?.name || 'frame.jpg',
        detections: dets,
        alert_level: window._lastDetect?.alert_level || 'Green',
        threat_score: window._lastDetect?.threat_score || 0,
        axes: window._lastDetect?.axes || {},
      });
      const blob = new Blob([JSON.stringify(cot, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'jaldrishti_cot_tactical.json';
      a.click();
      URL.revokeObjectURL(url);
      toast('Exported MITRE Cursor-on-Target (CoT) JSON', 'ok');
    } catch (_) { toast('CoT tactical export failed', 'error'); }
  });

  const ovForm = $('openVocabForm');
  if (ovForm) {
    ovForm.addEventListener('submit', async e => {
      e.preventDefault();
      const origFile = window._lastEnhanced?._originalFile;
      const bestUrl = window._lastEnhanced?.enhanced_image || compareState.bestUrl;
      if (!origFile && !bestUrl) {
        toast('Upload or select an image first to re-scan with custom targets', 'info');
        return;
      }
      const btn = $('btnRescanPrompts');
      const preset = $('promptPresetSelect')?.value || 'all';
      const customPrompts = $('customPromptInput')?.value?.trim() || '';
      if (btn) { btn.disabled = true; btn.textContent = 'Scanning…'; }
      setPipe('detect', 'active');
      show('detectPending', 'flex');
      hide('detectStage');
      runMgr.detectT0 = performance.now();
      try {
        let inferFile = origFile;
        if (bestUrl) {
          inferFile = await dataUrlToFile(bestUrl, 'restored_rescan.png');
        }
        if (!inferFile) throw new Error('No active image to scan');
        const scene = await analyzeScene(inferFile, origFile, undefined, { promptPreset: preset, customPrompts });
        if (scene?.success && scene.detect) {
          if (scene.water) applyWater(scene.water);
          if (scene.depth) applyDepth(scene.depth);
          applyDetect(scene.detect);
        } else {
          const data = await detect(inferFile, origFile, undefined, { promptPreset: preset, customPrompts });
          if (!data?.success) throw new Error(data?.error || 'Detection failed');
          applyDetect(data);
        }
        toast(`Re-scanned with ${preset}${customPrompts ? ` + [${customPrompts}]` : ''}`, 'ok');
      } catch (err) {
        setPipe('detect', 'error');
        hide('detectPending');
        show('detectStage', 'inline-flex');
        toast(`Re-scan failed: ${err?.message || 'server error'}`, 'error');
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = 'Re-Scan'; }
      }
    });
  }

  const taxForm = $('addTaxForm');
  if (taxForm) {
    taxForm.addEventListener('submit', async e => {
      e.preventDefault();
      const name = $('addTaxName')?.value?.trim();
      const sci = $('addTaxSci')?.value?.trim() || '';
      if (!name) return;
      const btn = $('btnAddTax');
      if (btn) { btn.disabled = true; btn.textContent = 'Adding…'; }
      try {
        const res = await addClassToTaxonomyAPI({ display_class: name, scientific_name: sci });
        if (!res?.success) throw new Error(res?.error || 'Failed');
        toast(`Added '${name}' (${res.total_taxonomy_classes} total classes live!)`, 'ok');
        if ($('addTaxName')) $('addTaxName').value = '';
        if ($('addTaxSci')) $('addTaxSci').value = '';
        loadV8Capabilities();
      } catch (err) {
        toast(err?.message || 'Could not add taxonomy class', 'error');
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = 'Add to Taxonomy'; }
      }
    });
  }
}

export function initUI() {
  window.cancelActiveImageRun = cancelActiveImageRun;
  window.updateMobileDock = updateMobileDock;
  initLenisSmoothScroll();
  initThemeToggle();
  initTabs();
  initRagSurveyQA();
  initVisualSearch();
  initOpenVocabAndTaxonomyControls();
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
  loadEvaluationLog();
  loadV8Capabilities();
}
