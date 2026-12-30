/**
 * video.js | JalDrishti v7 Synchronized Underwater Video Console
 *
 * Features:
 *  - Async MP4/MOV/WEBM upload & 1-click built-in ROV demo clip
 *  - Server-Sent Events (SSE) live processing telemetry strip
 *  - Synchronized Before/After dual-<video> split scrubber (drag live during playback!)
 *  - requestVideoFrameCallback 60-FPS <canvas> Catmull-Rom pixel-mask HUD & trails
 *  - Clickable Track Swimlanes & Ecological MaxN peak abundance table
 *  - Stateful Live Webcam / ROV Feed mode (/api/video/live-frame)
 *  - Video AI Mission Brief (RAG) & n8n Webhook Dispatch
 */

import {
  fetchVideoSamples,
  startVideoUpload,
  startVideoSample,
  cancelVideoJob,
  fetchVideoResult,
  sendLiveVideoFrame,
  generateAgentBrief,
  dispatchN8nWebhook,
} from './api.js?v=20261227i';

const $ = id => document.getElementById(id);
const setText = (id, val) => { const el = $(id); if (el) el.textContent = val ?? '--'; };
const show = (id, disp = 'block') => { const el = $(id); if (el) el.style.display = disp; };
const hide = id => { const el = $(id); if (el) el.style.display = 'none'; };

const VIDEO_COLORS = {
  'Security Threat': '#f87171',
  'Diver': '#fbbf24',
  'Marine Life': '#34d399',
  'Surface Vessel': '#38bdf8',
  'Marine Debris': '#c084fc',
  'Equipment': '#60a5fa',
  'Object': '#94a3b8',
};

const vidState = {
  speedProfile: 'balanced',
  jobId: null,
  es: null,
  pollTimer: null,
  abortCtrl: null,
  runToken: 0,
  result: null,
  framesByIdx: new Map(),
  splitPct: 50,
  showMasks: true,
  showTrails: true,
  focusedTrackId: null,
  rafId: null,
  rvfcHandle: null,
  isSeekingSlider: false,
  // Live webcam state
  liveStream: null,
  liveRunning: false,
  liveAbortCtrl: null,
  liveSessionId: `cam_${Math.random().toString(36).slice(2, 9)}`,
  liveCanvas: null,
};

function escHtml(s) {
  return String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function fmtTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = (s % 60).toFixed(1).padStart(4, '0');
  return `${String(m).padStart(2, '0')}:${r}`;
}

function notify(msg, type = 'info') {
  const region = $('toastRegion');
  if (!region) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  region.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateY(6px)';
    el.style.transition = 'opacity 220ms ease, transform 220ms ease';
    setTimeout(() => el.remove(), 240);
  }, 3400);
}

function closeSseOnly() {
  if (vidState.es) {
    try { vidState.es.close(); } catch (_) {}
    vidState.es = null;
  }
}

function closeEventSource() {
  closeSseOnly();
  if (vidState.pollTimer) {
    clearInterval(vidState.pollTimer);
    vidState.pollTimer = null;
  }
}

export function cancelActiveVideoRun() {
  vidState.runToken++;
  if (vidState.abortCtrl) {
    try { vidState.abortCtrl.abort(); } catch (_) {}
    vidState.abortCtrl = null;
  }
  closeEventSource();
  if (vidState.jobId) {
    const oldId = vidState.jobId;
    vidState.jobId = null;
    cancelVideoJob(oldId).catch(() => {});
  }
  stopLiveWebcam();
  const rawVid = $('vidRaw');
  const enhVid = $('vidEnh');
  if (rawVid) { try { rawVid.pause(); } catch (_) {} }
  if (enhVid) { try { enhVid.pause(); } catch (_) {} }
  if (vidState.rafId) {
    cancelAnimationFrame(vidState.rafId);
    vidState.rafId = null;
  }
  if (vidState.rvfcHandle && enhVid && typeof enhVid.cancelVideoFrameCallback === 'function') {
    try { enhVid.cancelVideoFrameCallback(vidState.rvfcHandle); } catch (_) {}
    vidState.rvfcHandle = null;
  }
}

export function hideVideoViews() {
  hide('videoProcessingCard');
  hide('videoWorkspace');
  hide('vidLivePanel');
}

/* ═══════════════════════════════════════════════════════════
   LIVE SSE JOB LAUNCH & PROGRESS
   ═══════════════════════════════════════════════════════════ */
export async function launchVideoJob({ file = null, sampleId = null }) {
  cancelActiveVideoRun();
  window.cancelActiveImageRun?.();
  const myToken = vidState.runToken;
  vidState.abortCtrl = new AbortController();
  const { signal } = vidState.abortCtrl;

  // Switch Home console out of intake / old image view directly into Video Processing
  hide('intakeWorkspace');
  hide('resultsSection');
  hide('videoWorkspace');
  hide('vidLivePanel');
  show('videoProcessingCard', 'block');
  window.updateMobileDock?.('video');

  setText('vidProgStage', 'Initializing Shot-Adaptive UIFM/Ancuti + OC-SORT...');
  setText('vidProgPct', '0%');
  setText('vidProgFps', '-- FPS');
  setText('vidProgUiQM', '--');
  setText('vidProgTracks', '0 active');
  const maxnLive = $('vidLiveMaxN');
  if (maxnLive) maxnLive.innerHTML = '';
  const bar = $('vidProgFill');
  if (bar) bar.style.width = '2%';
  const prev = $('vidProgPreview');
  if (prev) prev.style.display = 'none';

  try {
    const promptOpts = {
      promptPreset: $('promptPresetSelect')?.value || 'all',
      customPrompts: $('customPromptInput')?.value?.trim() || '',
    };
    const startRes = sampleId
      ? await startVideoSample(sampleId, vidState.speedProfile, signal, promptOpts)
      : await startVideoUpload(file, vidState.speedProfile, signal, promptOpts);

    if (signal.aborted || myToken !== vidState.runToken) return;
    if (!startRes?.success || !startRes.job_id) {
      throw new Error(startRes?.error || 'Could not start video job.');
    }

    vidState.jobId = startRes.job_id;
    setText('vidActiveFilename', startRes.filename || 'video.mp4');

    const es = new EventSource(`/api/video/events/${encodeURIComponent(startRes.job_id)}`);
    vidState.es = es;

    es.addEventListener('started', ev => {
      if (myToken !== vidState.runToken) return;
      const d = JSON.parse(ev.data || '{}');
      setText('vidProgStage', `Processing ${d.width}x${d.height} @ ${d.fps} FPS (stride ${d.stride})...`);
    });

    es.addEventListener('progress', ev => {
      if (myToken !== vidState.runToken) return;
      const d = JSON.parse(ev.data || '{}');
      const pct = Math.min(99, Math.max(0, Number(d.progress_pct || 0)));
      if (bar) bar.style.width = `${pct}%`;
      setText('vidProgPct', `${pct}% (${d.frame}/${d.total_frames})`);
      setText('vidProgFps', `${Number(d.processing_fps || 0).toFixed(1)} FPS`);
      const du = Number(d.mean_delta_uiqm || 0);
      setText('vidProgUiQM', `${du >= 0 ? '+' : ''}${du.toFixed(3)} UIQM`);
      setText('vidProgTracks', `${d.active_tracks || 0} active`);
      const isDev = document.body.classList.contains('mode-developer');
      setText('vidProgStage', d.stage || (isDev
        ? 'Temporal Ancuti + DISFlow + BoT-SORT GMC + Track RNN...'
        : 'Enhancing underwater clarity & tracking marine life...'));

      if (d.preview_b64 && prev) {
        prev.src = d.preview_b64;
        prev.style.display = 'block';
      }

      const maxnBox = $('vidLiveMaxN');
      if (maxnBox && Array.isArray(d.maxn)) {
        maxnBox.innerHTML = d.maxn.map(m =>
          `<span class="module-pill ok"><span class="module-pill-dot"></span>${escHtml(m.species)} (MaxN ${m.max_n})</span>`
        ).join('');
      }
    });

    let isFinalizing = false;
    const finalizeJob = async () => {
      if (isFinalizing || signal.aborted || myToken !== vidState.runToken || !vidState.jobId) return;
      isFinalizing = true;
      const doneId = vidState.jobId;
      closeEventSource();
      if (bar) bar.style.width = '100%';
      const isDev = document.body.classList.contains('mode-developer');
      setText('vidProgStage', isDev
        ? 'Running Bidirectional Forward-Backward Track RNN Smoother...'
        : 'Finalizing smooth restored playback...');
      try {
        const full = await fetchVideoResult(doneId, signal);
        if (signal.aborted || myToken !== vidState.runToken) return;
        if (!full?.success) {
          if (full?.status && full.status !== 'failed') {
            isFinalizing = false;
            return;
          }
          hide('videoProcessingCard');
          show('intakeWorkspace', 'grid');
          notify(full?.error || 'Failed to load completed video telemetry.', 'error');
          return;
        }
        vidState.jobId = null;
        hide('videoProcessingCard');
        mountVideoResult(full);
        notify(`Video ready: ${full.summary?.unique_tracks || 0} tracked targets`, 'ok');
      } catch (err) {
        if (err?.name === 'AbortError' || signal.aborted || myToken !== vidState.runToken) return;
        hide('videoProcessingCard');
        show('intakeWorkspace', 'grid');
        notify(err?.message || 'Failed to load completed video result.', 'error');
      }
    };

    es.addEventListener('complete', () => {
      if (myToken !== vidState.runToken) return;
      finalizeJob();
    });

    // Resilient poller (2.5s) guarantees completion even if SSE drops or closes early
    vidState.pollTimer = setInterval(async () => {
      if (isFinalizing || signal.aborted || myToken !== vidState.runToken || !vidState.jobId) {
        if (!vidState.jobId && vidState.pollTimer) {
          clearInterval(vidState.pollTimer);
          vidState.pollTimer = null;
        }
        return;
      }
      try {
        const res = await fetchVideoResult(vidState.jobId, signal);
        if (res?.success) {
          finalizeJob();
        } else if (res?.status === 'failed') {
          closeEventSource();
          vidState.jobId = null;
          hide('videoProcessingCard');
          show('intakeWorkspace', 'grid');
          notify(res?.error || 'Video processing failed.', 'error');
        }
      } catch (_) {}
    }, 2500);

    es.addEventListener('cancelled', () => {
      closeEventSource();
    });

    es.addEventListener('error', ev => {
      if (myToken !== vidState.runToken || isFinalizing) {
        closeSseOnly();
        return;
      }
      // Only abort on an explicit server-sent application error payload.
      // Transient browser EventSource disconnects / stream-close events have no `ev.data`;
      // keep `pollTimer` alive so the completed video still mounts cleanly!
      if (ev?.data) {
        let msg = 'Video processing failed.';
        try { msg = JSON.parse(ev.data).error || msg; } catch (_) {}
        closeEventSource();
        vidState.jobId = null;
        hide('videoProcessingCard');
        show('intakeWorkspace', 'grid');
        notify(msg, 'error');
        return;
      }
      closeSseOnly();
    });
  } catch (err) {
    if (err?.name === 'AbortError' || signal.aborted || myToken !== vidState.runToken) return;
    hide('videoProcessingCard');
    show('intakeWorkspace', 'grid');
    notify(err.message || 'Video upload failed.', 'error');
  }
}

/* ═══════════════════════════════════════════════════════════
   DUAL-VIDEO BEFORE/AFTER STAGE + 60-FPS CANVAS HUD
   ═══════════════════════════════════════════════════════════ */
function applyVideoSplit(pct) {
  vidState.splitPct = Math.max(0, Math.min(100, pct));
  const rawVid = $('vidRaw');
  const line = $('vidSplitLine');
  const knob = $('vidSplitKnob');
  const rightInset = (100 - vidState.splitPct).toFixed(2);
  if (rawVid) rawVid.style.clipPath = `inset(0 ${rightInset}% 0 0)`;
  if (line) line.style.left = `${vidState.splitPct}%`;
  if (knob) knob.style.left = `${vidState.splitPct}%`;
}

function getFrameRecordAtTime(mediaTime) {
  const res = vidState.result;
  if (!res || !res.frames?.length) return null;
  const fps = Number(res.fps || 24);
  const idx = Math.max(0, Math.min(res.frames.length - 1, Math.round(mediaTime * fps)));
  return vidState.framesByIdx.get(idx) || res.frames[idx] || null;
}

function getContainRect(cw, ch, mediaW, mediaH) {
  const mw = Math.max(1, Number(mediaW) || cw);
  const mh = Math.max(1, Number(mediaH) || ch);
  const scale = Math.min(cw / mw, ch / mh);
  const rw = mw * scale;
  const rh = mh * scale;
  return {
    ox: (cw - rw) * 0.5,
    oy: (ch - rh) * 0.5,
    rw,
    rh,
    cw,
    ch,
    vidW: mw,
    vidH: mh,
  };
}

function drawTrackDetections(ctx, box, detections, focusedTrackId = null) {
  const { ox, oy, rw, rh, cw: W, ch: H, vidW, vidH } = box;
  ctx.clearRect(0, 0, W, H);
  if (!vidState.showMasks || !detections?.length) return;

  const placedLabels = [];
  const dpr = Math.max(1, window.devicePixelRatio || 1);

  detections.forEach(d => {
    const color = VIDEO_COLORS[d.category] || '#94a3b8';
    const isFocused = focusedTrackId !== null && Number(d.track_id) === Number(focusedTrackId);
    const dimmed = focusedTrackId !== null && !isFocused;
    const poly = d.polygon;

    // 1) Optional motion trail path (mapped cleanly inside rendered video letterbox, breaking across jumps)
    if (vidState.showTrails && Array.isArray(d.trail) && d.trail.length >= 2) {
      const recent = d.trail.slice(-10);
      ctx.save();
      ctx.beginPath();
      recent.forEach((pt, i) => {
        const tx = ox + pt[0] * rw;
        const ty = oy + pt[1] * rh;
        if (i === 0) {
          ctx.moveTo(tx, ty);
        } else {
          const prevPt = recent[i - 1];
          if (Math.abs(pt[0] - prevPt[0]) + Math.abs(pt[1] - prevPt[1]) > 0.12) {
            ctx.moveTo(tx, ty);
          } else {
            ctx.lineTo(tx, ty);
          }
        }
      });
      ctx.strokeStyle = color;
      ctx.globalAlpha = dimmed ? 0.15 : 0.60;
      ctx.lineWidth = (isFocused ? 2.2 : 1.2) * dpr;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.restore();
    }

    // 2) Smooth Catmull-Rom mask contour (mapped into exact video content rect)
    let anchorX = 0;
    let anchorY = 0;
    if (Array.isArray(poly) && poly.length >= 3) {
      const pts = poly.map(p => [ox + p[0] * rw, oy + p[1] * rh]);
      ctx.save();
      ctx.beginPath();
      const firstMidX = (pts[pts.length - 1][0] + pts[0][0]) * 0.5;
      const firstMidY = (pts[pts.length - 1][1] + pts[0][1]) * 0.5;
      ctx.moveTo(firstMidX, firstMidY);
      for (let i = 0; i < pts.length; i++) {
        const curr = pts[i];
        const next = pts[(i + 1) % pts.length];
        ctx.quadraticCurveTo(curr[0], curr[1], (curr[0] + next[0]) * 0.5, (curr[1] + next[1]) * 0.5);
      }
      ctx.closePath();

      ctx.fillStyle = color;
      ctx.globalAlpha = dimmed ? 0.06 : (isFocused ? 0.28 : 0.14);
      ctx.fill();

      ctx.globalAlpha = dimmed ? 0.25 : 0.96;
      ctx.strokeStyle = color;
      ctx.lineWidth = (isFocused ? 2.8 : 1.8) * dpr;
      if (isFocused) {
        ctx.shadowColor = color;
        ctx.shadowBlur = 12 * dpr;
      }
      ctx.stroke();
      ctx.restore();

      let minY = Infinity;
      let sumX = 0;
      pts.forEach(p => {
        sumX += p[0];
        if (p[1] < minY) minY = p[1];
      });
      anchorX = sumX / pts.length;
      anchorY = minY;
    } else if (Array.isArray(d.bbox) && d.bbox.length === 4) {
      const sx = rw / Math.max(1, vidW);
      const sy = rh / Math.max(1, vidH);
      anchorX = ox + 0.5 * (d.bbox[0] + d.bbox[2]) * sx;
      anchorY = oy + d.bbox[1] * sy;
    }

    // 3) Crisp persistent ID + species + metric range pill with collision avoidance
    const confPct = Math.round(Number(d.confidence || 0) * 100);
    const idTag = d.track_id != null ? `#${d.track_id} ` : '';
    const distTag = d.distance_m != null ? ` · ${Number(d.distance_m).toFixed(1)}m` : '';
    const label = `${idTag}${d.display_class || d.class} ${confPct}%${distTag}`;
    const fontSize = Math.round(11.5 * dpr);
    ctx.save();
    ctx.font = `600 ${fontSize}px 'JetBrains Mono', monospace`;
    const padX = 7 * dpr;
    const pillH = Math.round(20 * dpr);
    const pillW = Math.ceil(ctx.measureText(label).width + padX * 2);

    let px = Math.max(6 * dpr, Math.min(W - pillW - 6 * dpr, anchorX - pillW * 0.5));
    let py = Math.max(6 * dpr, anchorY - pillH - 6 * dpr);

    for (let tries = 0; tries < 6; tries++) {
      const clash = placedLabels.some(r =>
        px < r.x + r.w + 4 * dpr && px + pillW + 4 * dpr > r.x &&
        py < r.y + r.h + 3 * dpr && py + pillH + 3 * dpr > r.y
      );
      if (!clash) break;
      py += pillH + 4 * dpr;
      if (py + pillH > H - 6 * dpr) py = 6 * dpr;
    }
    placedLabels.push({ x: px, y: py, w: pillW, h: pillH });

    ctx.globalAlpha = dimmed ? 0.35 : 0.92;
    ctx.fillStyle = '#060d14';
    ctx.beginPath();
    ctx.roundRect(px, py, pillW, pillH, 5 * dpr);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = (isFocused ? 1.8 : 1.1) * dpr;
    ctx.stroke();

    ctx.fillStyle = '#edf5f9';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, px + padX, py + pillH * 0.52);
    ctx.restore();
  });
}

function renderVideoHud(mediaTime) {
  const enhVid = $('vidEnh');
  const canvas = $('vidHudCanvas');
  if (!enhVid || !canvas || !vidState.result) return;

  const rect = enhVid.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const cw = Math.round(rect.width * dpr);
  const ch = Math.round(rect.height * dpr);
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  const ctx = canvas.getContext('2d');
  const rec = getFrameRecordAtTime(mediaTime);
  if (!rec) {
    ctx.clearRect(0, 0, cw, ch);
    return;
  }

  const box = getContainRect(
    cw,
    ch,
    enhVid.videoWidth || vidState.result.width || cw,
    enhVid.videoHeight || vidState.result.height || ch
  );
  drawTrackDetections(ctx, box, rec.detections || [], vidState.focusedTrackId);

  // Sync live playhead indicator & frame readout
  const duration = Math.max(0.01, Number(vidState.result.duration_s || enhVid.duration || 1));
  setText('vidTimeReadout', `${fmtTime(mediaTime)} / ${fmtTime(duration)}`);
  if (!vidState.isSeekingSlider) {
    const scrub = $('vidSeekRange');
    if (scrub) scrub.value = String(Math.min(1000, Math.round((mediaTime / duration) * 1000)));
  }
  const playhead = $('vidTimelinePlayhead');
  if (playhead) {
    playhead.style.left = `${Math.max(0, Math.min(100, (mediaTime / duration) * 100)).toFixed(2)}%`;
  }
  const ax = rec.axes || {};
  const topAxis = [
    ['Sec', Number(ax.security || 0)],
    ['Saf', Number(ax.safety || 0)],
    ['Eco', Number(ax.ecological || 0)],
  ].sort((a, b) => b[1] - a[1])[0];
  const axisSuffix = topAxis && topAxis[1] >= 15 ? ` · ${topAxis[0]} ${Math.round(topAxis[1])}` : '';
  setText('vidLiveThreat', `${Math.round(rec.threat_score || 0)} (${rec.alert_level || 'Green'})${axisSuffix}`);
  setText('vidLiveVis', `${rec.water?.visibility_range_meters ?? '--'}m`);
}

function startVideoFrameLoop() {
  const enhVid = $('vidEnh');
  if (!enhVid) return;

  if (vidState.rafId) {
    cancelAnimationFrame(vidState.rafId);
    vidState.rafId = null;
  }
  if (vidState.rvfcHandle && typeof enhVid.cancelVideoFrameCallback === 'function') {
    try { enhVid.cancelVideoFrameCallback(vidState.rvfcHandle); } catch (_) {}
    vidState.rvfcHandle = null;
  }

  if (typeof enhVid.requestVideoFrameCallback === 'function') {
    const onFrame = (_now, metadata) => {
      renderVideoHud(metadata.mediaTime);
      vidState.rvfcHandle = enhVid.requestVideoFrameCallback(onFrame);
    };
    vidState.rvfcHandle = enhVid.requestVideoFrameCallback(onFrame);
  } else {
    const tick = () => {
      renderVideoHud(enhVid.currentTime || 0);
      vidState.rafId = requestAnimationFrame(tick);
    };
    vidState.rafId = requestAnimationFrame(tick);
  }
}

function mountVideoResult(res) {
  vidState.result = res;
  vidState.focusedTrackId = null;
  vidState.framesByIdx.clear();
  (res.frames || []).forEach(fr => vidState.framesByIdx.set(Number(fr.frame_idx), fr));

  show('videoWorkspace', 'flex');
  hide('vidBriefBox');
  const playBtn = $('btnVidPlayPause');
  if (playBtn) playBtn.textContent = 'Play';
  window.updateMobileDock?.('video');

  const stage = $('vidCompareStage');
  if (stage && res.width && res.height) {
    stage.style.maxHeight = res.height > res.width ? '600px' : '540px';
  }
  const rawVid = $('vidRaw');
  const enhVid = $('vidEnh');
  const bust = `?t=${Date.now()}`;
  if (rawVid && enhVid) {
    rawVid.src = `${res.raw_video_url}${bust}`;
    enhVid.src = `${res.enhanced_video_url}${bust}`;
    rawVid.muted = true;
    enhVid.muted = true;
    rawVid.load();
    enhVid.load();
    applyVideoSplit(50);
    const onReady = () => {
      renderVideoHud(enhVid.currentTime || 0);
      startVideoFrameLoop();
    };
    enhVid.onloadedmetadata = onReady;
    enhVid.onloadeddata = onReady;
    if (enhVid.readyState >= 2) onReady();
  }

  // Summary metrics
  const sum = res.summary || {};
  setText('vidMetaRes', `${res.width}x${res.height} @ ${Number(res.fps).toFixed(0)}fps`);
  setText('vidMetaDur', `${res.duration_s}s (${res.total_frames}f)`);
  setText('vidMetaSpeed', `${res.processing_fps} FPS`);
  const du = Number(res.mean_delta_uiqm || 0);
  setText('vidMetaUiQM', `${du >= 0 ? '+' : ''}${du.toFixed(3)}`);
  setText('vidMetaTracks', String(sum.unique_tracks || 0));
  setText('vidMetaKeyframes', `${sum.keyframe_classifications || 0} ViT calls`);
  setText('vidMetaCuts', `${res.scene_cuts || 0} cuts`);

  const baseName = String(res.filename || 'video.mp4').replace(/\.[^.]+$/, '');
  const dlBtn = $('btnDownloadRestoredVideo');
  if (dlBtn) {
    dlBtn.href = `${res.enhanced_video_url}?download=1`;
    dlBtn.download = `jaldrishti_restored_${baseName}.mp4`;
  }
  const dlAnnBtn = $('btnDownloadAnnotatedVideo');
  if (dlAnnBtn) {
    const annUrl = res.annotated_video_url || res.enhanced_video_url;
    dlAnnBtn.href = `${annUrl}?download=1`;
    dlAnnBtn.download = `jaldrishti_tracked_restored_${baseName}.mp4`;
  }

  // Ecological MaxN Table
  const maxnList = $('vidMaxNList');
  if (maxnList) {
    const items = sum.maxn || [];
    if (!items.length) {
      maxnList.innerHTML = '<div style="color:var(--ink-3);font-size:0.84rem;padding:8px 0;">No confirmed marine or maritime tracks in this clip.</div>';
    } else {
      maxnList.innerHTML = '';
      items.forEach(m => {
        const color = VIDEO_COLORS[m.category] || '#34d399';
        const sci = m.scientific_name ? ` <span style="opacity:0.7;font-style:italic;">· ${escHtml(m.scientific_name)}</span>` : '';
        const row = document.createElement('button');
        row.type = 'button';
        row.className = 'maxn-row';
        row.innerHTML = `
          <div>
            <span class="detect-name">${escHtml(m.species)}</span>
            <span class="detect-cat">${escHtml(m.category)}${sci}</span>
          </div>
          <div class="maxn-right">
            <span class="maxn-badge" style="color:${color};border-color:${color}44;">MaxN ${m.max_n}</span>
            <span class="maxn-time">@ ${fmtTime(m.peak_time_s)}</span>
          </div>`;
        row.addEventListener('click', () => seekVideoTo(m.peak_time_s, null));
        maxnList.appendChild(row);
      });
    }
  }

  // Interactive Track Swimlanes
  const swimWrap = $('vidSwimlanes');
  if (swimWrap) {
    const lanes = sum.swimlanes || [];
    const dur = Math.max(0.1, Number(res.duration_s || 1));
    if (!lanes.length) {
      swimWrap.innerHTML = '<div style="color:var(--ink-3);font-size:0.84rem;padding:8px 0;">No persistent tracks recorded.</div>';
    } else {
      swimWrap.innerHTML = '<div class="timeline-playhead" id="vidTimelinePlayhead"></div>';
      lanes.forEach(lane => {
        const color = VIDEO_COLORS[lane.category] || '#34d399';
        const leftPct = Math.max(0, Math.min(98, (lane.start_s / dur) * 100));
        const widthPct = Math.max(3, Math.min(100 - leftPct, ((lane.end_s - lane.start_s) / dur) * 100));
        const bestPct = Math.max(leftPct, Math.min(leftPct + widthPct, (lane.best_time_s / dur) * 100));

        const el = document.createElement('div');
        el.className = 'swimlane-row';
        el.dataset.tid = String(lane.track_id);
        const geomMeta = [
          lane.distance_m != null ? `~${Number(lane.distance_m).toFixed(1)}m` : '',
          lane.estimated_size_m != null ? `${Number(lane.estimated_size_m).toFixed(2)}m` : '',
        ].filter(Boolean).join(' · ');
        const ragBadge = lane.rag_discovery ? ' <span class="rag-disc-chip">RAG</span>' : '';
        el.innerHTML = `
          <div class="swimlane-label">
            <span class="swimlane-id" style="color:${color};">#${lane.track_id}</span>
            <span class="swimlane-name">${escHtml(lane.display_class)}${ragBadge}</span>
            <span class="swimlane-conf">${Math.round((lane.confidence || 0) * 100)}%${geomMeta ? ` · ${escHtml(geomMeta)}` : ''}</span>
          </div>
          <div class="swimlane-bar-track">
            <div class="swimlane-bar" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%;background:${color}33;border-color:${color};"></div>
            <div class="swimlane-peak" style="left:${bestPct.toFixed(2)}%;background:${color};" title="Sharpest keyframe (${fmtTime(lane.best_time_s)})"></div>
          </div>`;
        el.addEventListener('click', () => {
          const same = vidState.focusedTrackId === lane.track_id;
          vidState.focusedTrackId = same ? null : lane.track_id;
          swimWrap.querySelectorAll('.swimlane-row').forEach(r =>
            r.classList.toggle('active', Number(r.dataset.tid) === vidState.focusedTrackId)
          );
          seekVideoTo(lane.best_time_s, vidState.focusedTrackId);
        });
        swimWrap.appendChild(el);
      });
    }
  }
}

function seekVideoTo(seconds, focusTrackId) {
  const rawVid = $('vidRaw');
  const enhVid = $('vidEnh');
  if (!enhVid) return;
  const t = Math.max(0, Math.min(enhVid.duration || 999, Number(seconds) || 0));
  enhVid.currentTime = t;
  if (rawVid) rawVid.currentTime = t;
  if (focusTrackId !== undefined) vidState.focusedTrackId = focusTrackId;
  renderVideoHud(t);
}

/* ═══════════════════════════════════════════════════════════
   LIVE WEBCAM / VIRTUAL ROV MODE
   ═══════════════════════════════════════════════════════════ */
async function startLiveWebcam() {
  if (vidState.liveRunning) return;
  cancelActiveVideoRun();
  window.cancelActiveImageRun?.();
  const camVid = $('vidLiveCam');
  const outImg = $('vidLiveOutput');
  const hud = $('vidLiveHudCanvas');
  if (!navigator.mediaDevices?.getUserMedia) {
    notify('Browser camera API unavailable on this origin.', 'error');
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 }, audio: false });
    vidState.liveStream = stream;
    vidState.liveRunning = true;
    vidState.liveAbortCtrl = new AbortController();
    vidState.liveSessionId = `cam_${Math.random().toString(36).slice(2, 9)}`;
    if (camVid) {
      camVid.srcObject = stream;
      await camVid.play();
    }
    hide('intakeWorkspace');
    hide('resultsSection');
    hide('videoWorkspace');
    hide('videoProcessingCard');
    show('vidLivePanel', 'block');
    window.updateMobileDock?.('live');
    const btn = $('btnToggleLiveCam');
    if (btn) btn.textContent = 'Stop Live Feed';
    notify('Live Underwater ROV/Webcam stream active', 'ok');

    if (!vidState.liveCanvas) vidState.liveCanvas = document.createElement('canvas');
    const capCanvas = vidState.liveCanvas;
    const capCtx = capCanvas.getContext('2d');

    const pump = async () => {
      if (!vidState.liveRunning || !camVid) return;
      if (camVid.readyState >= 2 && camVid.videoWidth > 0) {
        capCanvas.width = Math.min(512, camVid.videoWidth);
        capCanvas.height = Math.round((capCanvas.width / camVid.videoWidth) * camVid.videoHeight);
        capCtx.drawImage(camVid, 0, 0, capCanvas.width, capCanvas.height);
        const blob = await new Promise(r => capCanvas.toBlob(r, 'image/jpeg', 0.8));
        if (blob && vidState.liveRunning) {
          try {
            const data = await sendLiveVideoFrame(blob, vidState.liveSessionId, vidState.liveAbortCtrl?.signal);
            if (data?.success && outImg && vidState.liveRunning) {
              outImg.src = data.enhanced_frame;
              setText('vidLiveLatency', `${data.latency_ms} ms`);
              setText('vidLiveCount', `${(data.detections || []).length} tracks`);
              if (hud && outImg.clientWidth > 10) {
                const dpr = Math.max(1, window.devicePixelRatio || 1);
                hud.width = Math.round(outImg.clientWidth * dpr);
                hud.height = Math.round(outImg.clientHeight * dpr);
                const liveBox = getContainRect(
                  hud.width,
                  hud.height,
                  outImg.naturalWidth || hud.width,
                  outImg.naturalHeight || hud.height
                );
                drawTrackDetections(hud.getContext('2d'), liveBox, data.detections || []);
              }
            }
          } catch (e) {
            if (e?.name !== 'AbortError') console.warn('[live]', e);
          }
        }
      }
      if (vidState.liveRunning) setTimeout(pump, 120);
    };
    pump();
  } catch (err) {
    notify(err.message || 'Camera permission denied.', 'error');
  }
}

export function stopLiveWebcam() {
  vidState.liveRunning = false;
  if (vidState.liveAbortCtrl) {
    try { vidState.liveAbortCtrl.abort(); } catch (_) {}
    vidState.liveAbortCtrl = null;
  }
  if (vidState.liveStream) {
    vidState.liveStream.getTracks().forEach(t => t.stop());
    vidState.liveStream = null;
  }
  hide('vidLivePanel');
  const btn = $('btnToggleLiveCam');
  if (btn) btn.textContent = 'Live Webcam Feed';
}

/* ═══════════════════════════════════════════════════════════
   INIT VIDEO CONSOLE
   ═══════════════════════════════════════════════════════════ */
export function initVideoConsole() {
  window.cancelActiveVideoRun = cancelActiveVideoRun;
  window.launchVideoJob = launchVideoJob;
  window.hideVideoViews = hideVideoViews;
  window.fetchVideoSamples = fetchVideoSamples;

  // Speed preset toggle (synced across Intake & Video Workspace)
  document.querySelectorAll('.vid-profile-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      vidState.speedProfile = btn.dataset.profile || 'balanced';
      document.querySelectorAll('.vid-profile-btn').forEach(b =>
        b.classList.toggle('active', (b.dataset.profile || '') === vidState.speedProfile)
      );
      if (vidState.result) {
        notify(`Video preset set to ${vidState.speedProfile} (applies to next video)`, 'info');
      }
    });
  });

  // Live Webcam Toggle & Stop/Home buttons
  $('btnToggleLiveCam')?.addEventListener('click', () => {
    if (vidState.liveRunning) {
      stopLiveWebcam();
      show('intakeWorkspace', 'grid');
      window.updateMobileDock?.('none');
    } else {
      startLiveWebcam();
    }
  });
  $('btnStopLiveCam')?.addEventListener('click', () => {
    stopLiveWebcam();
    show('intakeWorkspace', 'grid');
    window.updateMobileDock?.('none');
  });
  $('btnLiveNewMedia')?.addEventListener('click', () => {
    cancelActiveVideoRun();
    hideVideoViews();
    show('intakeWorkspace', 'grid');
    window.updateMobileDock?.('none');
  });
  $('btnCancelVideoJob')?.addEventListener('click', () => {
    cancelActiveVideoRun();
    hideVideoViews();
    show('intakeWorkspace', 'grid');
    window.updateMobileDock?.('none');
    notify('Video processing cancelled', 'info');
  });
  $('btnVideoAnalyzeAnother')?.addEventListener('click', () => {
    cancelActiveVideoRun();
    hideVideoViews();
    show('intakeWorkspace', 'grid');
    window.updateMobileDock?.('none');
  });

  // Synchronized Dual-Video Playback Controls
  const rawVid = $('vidRaw');
  const enhVid = $('vidEnh');
  const playBtn = $('btnVidPlayPause');
  const seekRange = $('vidSeekRange');

  const togglePlay = () => {
    if (!enhVid) return;
    if (enhVid.paused) {
      if (rawVid) rawVid.currentTime = enhVid.currentTime;
      enhVid.play().catch(() => {});
      rawVid?.play().catch(() => {});
      if (playBtn) playBtn.textContent = 'Pause';
    } else {
      enhVid.pause();
      rawVid?.pause();
      if (playBtn) playBtn.textContent = 'Play';
    }
  };
  playBtn?.addEventListener('click', togglePlay);
  enhVid?.addEventListener('ended', () => {
    if (playBtn) playBtn.textContent = 'Play';
    rawVid?.pause();
  });

  if (seekRange && enhVid) {
    seekRange.addEventListener('input', () => {
      vidState.isSeekingSlider = true;
      const dur = Number(vidState.result?.duration_s || enhVid.duration || 1);
      const t = (Number(seekRange.value) / 1000) * dur;
      enhVid.currentTime = t;
      if (rawVid) rawVid.currentTime = t;
      renderVideoHud(t);
    });
    seekRange.addEventListener('change', () => {
      vidState.isSeekingSlider = false;
    });
  }

  document.querySelectorAll('.vid-rate-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const rate = Number(btn.dataset.rate || 1);
      if (enhVid) enhVid.playbackRate = rate;
      if (rawVid) rawVid.playbackRate = rate;
      document.querySelectorAll('.vid-rate-btn').forEach(b => b.classList.toggle('active', b === btn));
    });
  });

  $('btnVidToggleMasks')?.addEventListener('click', e => {
    vidState.showMasks = !vidState.showMasks;
    e.currentTarget.textContent = `Masks: ${vidState.showMasks ? 'ON' : 'OFF'}`;
    renderVideoHud(enhVid?.currentTime || 0);
  });

  $('btnVidToggleTrails')?.addEventListener('click', e => {
    vidState.showTrails = !vidState.showTrails;
    e.currentTarget.textContent = `Trails: ${vidState.showTrails ? 'ON' : 'OFF'}`;
    renderVideoHud(enhVid?.currentTime || 0);
  });

  // Draggable Before/After Split Scrubber on the Video Stage
  const stage = $('vidCompareStage');
  if (stage) {
    let dragging = false;
    const setFromPointer = clientX => {
      const r = stage.getBoundingClientRect();
      applyVideoSplit(((clientX - r.left) / Math.max(1, r.width)) * 100);
    };
    stage.addEventListener('pointerdown', e => {
      dragging = true;
      stage.setPointerCapture?.(e.pointerId);
      setFromPointer(e.clientX);
    });
    stage.addEventListener('pointermove', e => { if (dragging) setFromPointer(e.clientX); });
    stage.addEventListener('pointerup', () => { dragging = false; });
    stage.addEventListener('pointercancel', () => { dragging = false; });
  }

  // Keep video HUD aligned cleanly on viewport resize
  window.addEventListener('resize', () => {
    if (vidState.result && enhVid) renderVideoHud(enhVid.currentTime || 0);
  }, { passive: true });

  // Video AI Mission Brief (RAG) & n8n Dispatch
  $('btnVidAgentBrief')?.addEventListener('click', async e => {
    const res = vidState.result;
    if (!res) {
      notify('Process a video first to generate an AI summary', 'info');
      return;
    }
    const btn = e.currentTarget;
    if (btn) { btn.disabled = true; btn.textContent = 'Analyzing…'; }
    try {
      const lanes = res.summary?.swimlanes || [];
      const peak = res.summary?.peak_threat || { score: 0, alert_level: 'Green' };
      const water = res.frames?.[0]?.water || {};
      const brief = await generateAgentBrief({
        detections: lanes,
        threat_score: peak.score || 0,
        alert_level: peak.alert_level || 'Green',
        water,
      });
      if (!brief?.success) throw new Error(brief?.error || 'Summary generation failed');
      show('vidBriefBox', 'block');
      const extras = [
        ...(brief.ecological_notes || []).slice(0, 2),
        ...(brief.operational_actions || []).slice(0, 2),
      ].filter(Boolean);
      const fullTxt = extras.length ? `${brief.summary || ''}\n• ${extras.join('\n• ')}` : (brief.summary || '');
      const sumEl = $('vidBriefSummary');
      if (sumEl) {
        sumEl.style.whiteSpace = 'pre-line';
        sumEl.textContent = fullTxt;
      }
      notify('Video AI Mission Brief synthesized via Maritime RAG', 'ok');
    } catch (err) {
      notify(err?.message || 'Could not generate video AI summary', 'error');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = 'AI Summary'; }
    }
  });

  $('btnVidDispatchN8n')?.addEventListener('click', async e => {
    const res = vidState.result;
    if (!res) {
      notify('Process a video first to dispatch telemetry', 'info');
      return;
    }
    const btn = e.currentTarget;
    if (btn) { btn.disabled = true; btn.textContent = 'Sending…'; }
    try {
      const peak = res.summary?.peak_threat || { score: 0, alert_level: 'Green' };
      const out = await dispatchN8nWebhook({
        filename: res.filename,
        alert_level: peak.alert_level || 'Green',
        threat_score: peak.score || 0,
        detections: res.summary?.swimlanes || [],
        water: res.frames?.[0]?.water || {},
        mission_brief: {
          maxn: res.summary?.maxn || [],
          peak_axes: res.summary?.peak_axes || {},
          duration_s: res.duration_s,
          enhancement_engine: res.enhancement_engine,
        },
      });
      if (!out?.success && !out?.dispatched) throw new Error(out?.error || 'Dispatch failed');
      notify(
        out?.dispatched ? 'Video telemetry dispatched to n8n workflow' : (out?.message || 'n8n payload prepared'),
        out?.dispatched ? 'ok' : 'info'
      );
    } catch (err) {
      notify(err?.message || 'Video n8n dispatch failed', 'error');
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = 'Dispatch n8n'; }
    }
  });

  // Deep-link support (?video_sample=subsea_rov_demo)
  const params = new URLSearchParams(window.location.search);
  const vs = params.get('video_sample');
  if (vs) {
    launchVideoJob({ sampleId: vs });
  }
}
