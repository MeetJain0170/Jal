/**
 * api.js | Clean client wrappers for JalDrishti Flask API endpoints.
 */

const BASE = '';

function makeFormData(file) {
  const f = new FormData();
  f.append('image', file);
  return f;
}

async function parseJSON(res) {
  const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
  if (!res.ok && !data.error) {
    data.error = `Request failed (${res.status})`;
  }
  if (res.status === 404 && String(data.error || '').startsWith('HTTP 404')) {
    data.error = 'HTTP 404 - Video route not loaded by running server. Restart python api.py (or rebuild Docker) and refresh.';
  }
  return data;
}

export async function dataUrlToFile(dataUrl, filename = 'enhanced.png') {
  if (typeof dataUrl === 'string' && dataUrl.startsWith('data:')) {
    const [header, b64] = dataUrl.split(',', 2);
    const mimeMatch = header.match(/data:([^;]+)/);
    const mime = mimeMatch ? mimeMatch[1] : 'image/png';
    const binStr = atob(b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    return new File([bytes], filename, { type: mime });
  }
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type || 'image/png' });
}

export async function fetchStatus(probe = false) {
  const r = await fetch(`${BASE}/api/status${probe ? '?probe=1' : ''}`);
  return parseJSON(r);
}

export async function fetchSamples() {
  const r = await fetch(`${BASE}/api/samples`);
  return parseJSON(r);
}

export async function enhance(file, signal = undefined) {
  const r = await fetch(`${BASE}/api/enhance`, { method: 'POST', body: makeFormData(file), signal });
  return parseJSON(r);
}

export async function detect(inferenceFile, originalFile = null, signal = undefined, opts = {}) {
  const f = makeFormData(inferenceFile);
  if (originalFile) f.append('original', originalFile);
  if (opts?.promptPreset) f.append('prompt_preset', opts.promptPreset);
  if (opts?.customPrompts) f.append('custom_prompts', opts.customPrompts);
  const r = await fetch(`${BASE}/api/detect`, { method: 'POST', body: f, signal });
  return parseJSON(r);
}

export async function depth(file, signal = undefined) {
  const r = await fetch(`${BASE}/api/depth`, { method: 'POST', body: makeFormData(file), signal });
  return parseJSON(r);
}

export async function analyzeWater(file, signal = undefined) {
  const r = await fetch(`${BASE}/api/analyze-water`, { method: 'POST', body: makeFormData(file), signal });
  return parseJSON(r);
}

export async function fetchGallery() {
  const r = await fetch(`${BASE}/api/gallery`);
  return parseJSON(r);
}

export async function saveToGalleryAPI(enhanced_b64, originalName, metrics = {}) {
  const r = await fetch(`${BASE}/api/gallery/save`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enhanced_b64, filename: originalName, ...metrics }),
  });
  return parseJSON(r);
}

export async function clearGalleryAPI() {
  const r = await fetch(`${BASE}/api/gallery/clear`, { method: 'DELETE' });
  return parseJSON(r);
}

export async function generateAgentBrief(telemetry) {
  const r = await fetch(`${BASE}/api/agent/brief`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(telemetry),
  });
  return parseJSON(r);
}

export async function dispatchN8nWebhook(payload) {
  const r = await fetch(`${BASE}/api/webhooks/n8n`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJSON(r);
}

export async function submitFeedback(payload) {
  const r = await fetch(`${BASE}/api/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJSON(r);
}

export async function askRagSurvey(question) {
  const r = await fetch(`${BASE}/api/rag/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  return parseJSON(r);
}

export async function saveEvaluationReportAPI(payload) {
  const r = await fetch(`${BASE}/api/reports/save`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJSON(r);
}

export async function fetchEvaluationReports(limit = 50) {
  const r = await fetch(`${BASE}/api/reports?limit=${encodeURIComponent(limit)}`);
  return parseJSON(r);
}

export async function fetchV8Capabilities() {
  const r = await fetch(`${BASE}/api/v8/capabilities`);
  return parseJSON(r);
}

export async function runVisualSearch(image_b64, exclude_report_id = null) {
  const r = await fetch(`${BASE}/api/visual-search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_b64, exclude_report_id }),
  });
  return parseJSON(r);
}

export async function runAgentZoomRecheck(image_b64, bbox) {
  const r = await fetch(`${BASE}/api/agent/zoom-recheck`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_b64, bbox }),
  });
  return parseJSON(r);
}

export async function addClassToTaxonomyAPI(payload) {
  const r = await fetch(`${BASE}/api/taxonomy/add`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJSON(r);
}

export async function runOpenWorldCropID(image_b64, bbox) {
  const r = await fetch(`${BASE}/api/agent/open-world-id`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_b64, bbox }),
  });
  return parseJSON(r);
}

export async function fetchVideoSamples() {
  const r = await fetch(`${BASE}/api/video/samples`);
  return parseJSON(r);
}

export async function startVideoUpload(file, speedProfile = 'balanced', signal = undefined, opts = {}) {
  const f = new FormData();
  f.append('video', file);
  f.append('speed_profile', speedProfile);
  if (opts?.promptPreset) f.append('prompt_preset', opts.promptPreset);
  if (opts?.customPrompts) f.append('custom_prompts', opts.customPrompts);
  const r = await fetch(`${BASE}/api/video/upload`, { method: 'POST', body: f, signal });
  return parseJSON(r);
}

export async function startVideoSample(sampleId = 'subsea_rov_demo', speedProfile = 'balanced', signal = undefined, opts = {}) {
  const f = new FormData();
  f.append('sample_id', sampleId);
  f.append('speed_profile', speedProfile);
  if (opts?.promptPreset) f.append('prompt_preset', opts.promptPreset);
  if (opts?.customPrompts) f.append('custom_prompts', opts.customPrompts);
  const r = await fetch(`${BASE}/api/video/upload`, { method: 'POST', body: f, signal });
  return parseJSON(r);
}

export async function cancelVideoJob(jobId) {
  if (!jobId) return { success: false };
  const r = await fetch(`${BASE}/api/video/cancel/${encodeURIComponent(jobId)}`, { method: 'POST' });
  return parseJSON(r);
}

export async function fetchVideoResult(jobId, signal = undefined) {
  const r = await fetch(`${BASE}/api/video/result/${encodeURIComponent(jobId)}`, { signal });
  return parseJSON(r);
}

export async function sendLiveVideoFrame(blob, sessionId, signal = undefined) {
  const f = new FormData();
  f.append('image', blob, 'live.jpg');
  f.append('session_id', sessionId);
  const r = await fetch(`${BASE}/api/video/live-frame`, { method: 'POST', body: f, signal });
  return parseJSON(r);
}

export async function analyzeScene(inferenceFile, originalFile = null, signal = undefined, opts = {}) {
  const f = makeFormData(inferenceFile);
  if (originalFile) f.append('original', originalFile);
  if (opts?.promptPreset) f.append('prompt_preset', opts.promptPreset);
  if (opts?.customPrompts) f.append('custom_prompts', opts.customPrompts);
  const r = await fetch(`${BASE}/api/analyze-scene`, { method: 'POST', body: f, signal });
  return parseJSON(r);
}

export async function probeROIAPI(image_b64, bbox, visibility_m = 12.0, is_point_click = false) {
  const r = await fetch(`${BASE}/api/probe-roi`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_b64, bbox, visibility_m, is_point_click }),
  });
  return parseJSON(r);
}

export async function exportCoTAPI(payload) {
  const r = await fetch(`${BASE}/api/export/cot`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJSON(r);
}

export async function exportDarwinCoreBlob(payload) {
  const r = await fetch(`${BASE}/api/export/darwin-core`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.blob();
}

/**
 * Full v9 SLA-optimized pipeline:
 * 1. Sub-second Enhancement runs first so Before/After stage appears immediately (<1s).
 * 2. Unified `/api/analyze-scene` runs Water Optics + Shared 1-Pass Guided Depth +
 *    Boundless Open-World Detection (with 3D metric distance & sizing) + 3-Axis Threat
 *    with ZERO CPU thread thrashing!
 */
export async function analyzeAll(file, { signal, promptPreset, customPrompts, onEnhance, onDetect, onDepth, onWater, onError } = {}) {
  try {
    const enhanceData = await enhance(file, signal);
    if (signal?.aborted) return;
    try {
      if (onEnhance) onEnhance(enhanceData);
    } catch (e) {
      console.warn('[ui] onEnhance render error', e);
    }

    let inferenceFile = file;
    const detectSourceUrl = enhanceData?.enhanced_image || enhanceData?.enhanced_image_opencv || enhanceData?.enhanced_image_hybrid;
    if (detectSourceUrl) {
      try {
        inferenceFile = await dataUrlToFile(
          detectSourceUrl,
          `restored_${file.name || 'input'}.png`
        );
      } catch (e) {
        console.warn('[api] enhanced image conversion failed, falling back to original', e);
      }
    }
    if (signal?.aborted) return;

    const scene = await analyzeScene(inferenceFile, file, signal, { promptPreset, customPrompts });
    if (signal?.aborted) return;
    if (scene?.success && scene.detect && scene.depth && scene.water) {
      if (onWater) onWater(scene.water);
      if (onDepth) onDepth(scene.depth);
      if (onDetect) onDetect(scene.detect);
      return;
    }

    // Graceful fallback if an older backend doesn't have /api/analyze-scene
    const wrap = (promise, cb, stage) =>
      promise
        .then(data => { if (!signal?.aborted && cb) cb(data); })
        .catch(err => {
          if (err?.name === 'AbortError' || signal?.aborted) return;
          if (onError) onError(err, stage);
        });
    await Promise.all([
      wrap(detect(inferenceFile, file, signal, { promptPreset, customPrompts }), onDetect, 'detect'),
      wrap(depth(inferenceFile, signal), onDepth, 'depth'),
      wrap(analyzeWater(file, signal), onWater, 'water'),
    ]);
  } catch (err) {
    if (err?.name === 'AbortError' || signal?.aborted) return;
    if (onError) onError(err, 'enhance');
  }
}
