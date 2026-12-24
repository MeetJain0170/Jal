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
  return data;
}

async function dataUrlToFile(dataUrl, filename = 'enhanced.png') {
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

export async function enhance(file) {
  const r = await fetch(`${BASE}/api/enhance`, { method: 'POST', body: makeFormData(file) });
  return parseJSON(r);
}

export async function detect(inferenceFile, originalFile = null) {
  const f = makeFormData(inferenceFile);
  if (originalFile) f.append('original', originalFile);
  const r = await fetch(`${BASE}/api/detect`, { method: 'POST', body: f });
  return parseJSON(r);
}

export async function depth(file) {
  const r = await fetch(`${BASE}/api/depth`, { method: 'POST', body: makeFormData(file) });
  return parseJSON(r);
}

export async function analyzeWater(file) {
  const r = await fetch(`${BASE}/api/analyze-water`, { method: 'POST', body: makeFormData(file) });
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

/**
 * Full 4-stage pipeline:
 * 1. Enhancement runs first so the interactive Before/After stage appears immediately.
 * 2. Detection (on enhanced output), Depth, and Water Optics run in parallel.
 */
export async function analyzeAll(file, { onEnhance, onDetect, onDepth, onWater, onError } = {}) {
  try {
    const wrap = (promise, cb, stage) =>
      promise
        .then(data => cb && cb(data))
        .catch(err => onError && onError(err, stage));

    const enhanceData = await enhance(file);
    try {
      if (onEnhance) onEnhance(enhanceData);
    } catch (e) {
      console.warn('[ui] onEnhance render error', e);
    }

    // 2. Run YOLOE-11-Seg / Detection on the single auto-evaluated best restored image.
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

    await Promise.all([
      wrap(detect(inferenceFile, file), onDetect, 'detect'),
      wrap(depth(file), onDepth, 'depth'),
      wrap(analyzeWater(file), onWater, 'water'),
    ]);
  } catch (err) {
    if (onError) onError(err, 'enhance');
  }
}
