/* ═══════════════════════════════════════════════════════════════════════
   BridgeAI — app.js   (Main application logic)
   ═══════════════════════════════════════════════════════════════════════ */

'use strict';

// ─── Session State ────────────────────────────────────────────────────────────
const APP = {
  currentTab: 'dashboard',
  sessionStart: new Date(),
  sessionStats: { analyses: 0, defects: 0, critical: 0, latencies: [] },
  recentInspections: [],
  currentResult: null,
  currentFile: null,
  currentFileURL: null,
};

// ─── Tab Navigation ───────────────────────────────────────────────────────────
function switchTab(tabName) {
  // Deactivate all
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

  // Activate target
  const panel = document.getElementById(`tab-${tabName}`);
  const navItem = document.querySelector(`.nav-item[data-tab="${tabName}"]`);
  if (panel) panel.classList.add('active');
  if (navItem) navItem.classList.add('active');

  APP.currentTab = tabName;

  // Update topbar
  const titles = {
    dashboard: ['Dashboard', 'BridgeAI / Overview'],
    inspect:   ['Bridge Inspection', 'BridgeAI / Inspect'],
    metrics:   ['Model Metrics', 'BridgeAI / Metrics'],
    dataset:   ['Dataset Explorer', 'BridgeAI / Dataset'],
  };
  const [title, breadcrumb] = titles[tabName] || ['BridgeAI', 'BridgeAI'];
  document.getElementById('topbar-title').textContent = title;
  document.getElementById('topbar-breadcrumb').textContent = breadcrumb;

  // Tab-specific init
  if (tabName === 'metrics')  initMetricsTab();
  if (tabName === 'dataset')  initDatasetTab();
  if (tabName === 'dashboard') refreshDashboardStats();
}

// Nav items click
document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => switchTab(item.dataset.tab));
});

// ─── Live Clock ───────────────────────────────────────────────────────────────
function updateClock() {
  document.getElementById('live-clock').textContent = new Date().toLocaleTimeString('en-US', { hour12: false });
}
updateClock();
setInterval(updateClock, 1000);

// ─── Health Check ─────────────────────────────────────────────────────────────
async function checkHealth() {
  const dot   = document.getElementById('api-status-dot');
  const label = document.getElementById('api-status-label');
  const sub   = document.getElementById('api-status-sub');
  const backendStatus = document.getElementById('api-backend-status');

  dot.className = 'status-dot checking';
  label.textContent = 'Checking...';

  try {
    const res = await fetch('/api/health');
    const data = await res.json();

    if (data.python && data.python !== 'unavailable') {
      dot.className = 'status-dot';
      label.textContent = 'Connected';
      sub.textContent = 'Python API ✓';
      if (backendStatus) backendStatus.textContent = 'FastAPI running on :8000';
      return true;
    } else {
      dot.className = 'status-dot offline';
      label.textContent = 'API Offline';
      sub.textContent = 'Python API ✗';
      if (backendStatus) backendStatus.textContent = 'FastAPI not running on :8000';
      return false;
    }
  } catch (e) {
    dot.className = 'status-dot offline';
    label.textContent = 'API Offline';
    if (backendStatus) backendStatus.textContent = 'Connection failed';
    return false;
  }
}

// ─── Dashboard Stats ──────────────────────────────────────────────────────────
function refreshDashboardStats() {
  const s = APP.sessionStats;

  // Set values (use live session data)
  setStatValue('stat-analyses', s.analyses, '—');
  setStatValue('stat-defects',  s.defects,  '—');
  setStatValue('stat-critical', s.critical, '—');

  document.getElementById('stat-analyses-delta').textContent =
    s.analyses > 0 ? `${s.analyses} this session` : 'No analyses yet';
  document.getElementById('stat-defects-delta').textContent =
    s.defects > 0 ? `${s.defects} defects logged` : 'Awaiting analysis';
  document.getElementById('stat-critical-delta').textContent =
    s.critical > 0 ? `${s.critical} need attention` : 'No critical alerts';

  // Session start time
  const sessionEl = document.getElementById('session-start-time');
  if (sessionEl) {
    sessionEl.textContent = APP.sessionStart.toLocaleTimeString('en-US', { hour12: true });
  }

  // Try fetch accuracy from metrics endpoint (best-effort)
  fetch('/api/metrics')
    .then(r => r.json())
    .then(data => {
      if (data && data.map50 !== undefined) {
        const pct = (data.map50 * 100).toFixed(1) + '%';
        setStatValue('stat-accuracy', pct, '—');
        document.getElementById('stat-accuracy-delta').textContent = `mAP@50 score`;
      }
    })
    .catch(() => {
      document.getElementById('stat-accuracy').textContent = 'N/A';
      document.getElementById('stat-accuracy-delta').textContent = 'API unavailable';
    });
}

function setStatValue(id, val, fallback = '—') {
  const el = document.getElementById(id);
  if (el) el.textContent = (val === null || val === undefined) ? fallback : val;
}

// ─── Recent Inspections Table ─────────────────────────────────────────────────
function updateRecentTable() {
  const tbody = document.getElementById('recent-table-body');
  if (!tbody) return;

  if (APP.recentInspections.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;padding:24px;color:var(--text-muted);">No inspections yet this session</td></tr>`;
    return;
  }

  tbody.innerHTML = APP.recentInspections.slice().reverse().slice(0, 8).map(insp => `
    <tr>
      <td title="${insp.filename}">${truncate(insp.filename, 22)}</td>
      <td>${insp.defect_count}</td>
      <td>
        <span class="severity-badge ${insp.max_severity.toLowerCase()}">${insp.max_severity}</span>
      </td>
      <td>${insp.time}</td>
      <td><span class="results-badge success" style="font-size:10px;">✓ Done</span></td>
    </tr>
  `).join('');
}

function truncate(str, max) {
  return str.length > max ? str.substring(0, max) + '…' : str;
}

// ─── File Upload Handling ─────────────────────────────────────────────────────
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('upload-zone').classList.add('drag-over');
}

function handleDragLeave(e) {
  document.getElementById('upload-zone').classList.remove('drag-over');
}

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('upload-zone').classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) loadFile(file);
}

function handleFileSelect(e) {
  const file = e.target.files[0];
  if (file) loadFile(file);
}

function loadFile(file) {
  // Validate
  const allowed = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp'];
  if (!allowed.includes(file.type)) {
    showToast('error', 'Invalid File Type', 'Please upload a JPEG, PNG, WEBP, or BMP image.');
    return;
  }
  if (file.size > 50 * 1024 * 1024) {
    showToast('error', 'File Too Large', 'Maximum file size is 50 MB.');
    return;
  }

  APP.currentFile = file;
  if (APP.currentFileURL) URL.revokeObjectURL(APP.currentFileURL);
  APP.currentFileURL = URL.createObjectURL(file);

  // Show preview
  const previewImg = document.getElementById('preview-img');
  previewImg.src = APP.currentFileURL;
  document.getElementById('file-name-label').textContent = `${file.name} (${formatBytes(file.size)})`;
  document.getElementById('preview-container').classList.add('show');
  document.getElementById('upload-zone').classList.add('has-file');

  // Hide old results
  document.getElementById('results-section').classList.remove('show');
  document.getElementById('reset-btn').style.display = 'inline-flex';
}

function clearFile() {
  APP.currentFile = null;
  if (APP.currentFileURL) URL.revokeObjectURL(APP.currentFileURL);
  APP.currentFileURL = null;

  document.getElementById('preview-container').classList.remove('show');
  document.getElementById('upload-zone').classList.remove('has-file');
  document.getElementById('file-input').value = '';
  document.getElementById('results-section').classList.remove('show');
  document.getElementById('reset-btn').style.display = 'none';
}

function resetInspect() {
  clearFile();
  document.getElementById('voice-panel').style.display = 'none';
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ─── Run Analysis ─────────────────────────────────────────────────────────────
async function runAnalysis() {
  if (!APP.currentFile) {
    showToast('warning', 'No Image', 'Please select an image to analyze.');
    return;
  }

  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.innerHTML = '<span class="inline-spinner"></span> Analyzing...';
  showSpinner('Running AI defect detection...');

  const confidence = (parseInt(document.getElementById('conf-slider').value) / 100).toFixed(2);
  const formData = new FormData();
  formData.append('file', APP.currentFile);
  formData.append('confidence', confidence);

  const t0 = performance.now();

  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: formData });
    const data = await res.json();

    const elapsed = performance.now() - t0;

    if (!res.ok) {
      throw new Error(data.error || data.detail || `HTTP ${res.status}`);
    }

    APP.currentResult = data;
    renderResults(data, elapsed);

    // Update session stats
    const rawList = data.defects || data.detections || [];
    const defCount = rawList.length;
    const critCount = rawList.filter(d => {
      const s = (d.severity_estimate || d.severity || '').toLowerCase();
      return s === 'critical';
    }).length;

    APP.sessionStats.analyses++;
    APP.sessionStats.defects += defCount;
    APP.sessionStats.critical += critCount;
    APP.sessionStats.latencies.push(Math.round(elapsed));
    if (APP.sessionStats.latencies.length > 10) APP.sessionStats.latencies.shift();

    // Add to recent
    const maxSev = getMaxSeverity(rawList);
    APP.recentInspections.push({
      filename: APP.currentFile.name,
      defect_count: defCount,
      max_severity: maxSev,
      time: new Date().toLocaleTimeString('en-US', { hour12: true }),
    });
    if (APP.recentInspections.length > 20) APP.recentInspections.shift();

    // Alert badge
    if (critCount > 0) {
      const badge = document.getElementById('alert-badge');
      if (badge) badge.style.display = 'inline';
    }

    updateRecentTable();
    showToast('success', 'Analysis Complete',
      defCount > 0 ? `Found ${defCount} defect(s). Highest severity: ${maxSev}.` : 'No defects detected at current threshold.');

  } catch (err) {
    console.error('Analysis error:', err);
    showToast('error', 'Analysis Failed', err.message || 'An unexpected error occurred.');
  } finally {
    hideSpinner();
    btn.disabled = false;
    btn.innerHTML = '🔬 Run Analysis';
  }
}

// ─── Render Results ───────────────────────────────────────────────────────────
function renderResults(data, elapsedMs) {
  const section = document.getElementById('results-section');
  section.classList.add('show');

  const detections = data.defects || data.detections || [];
  const noDef = document.getElementById('no-defects-banner');
  const defsGrid = document.getElementById('defects-grid');

  // Images
  const origImg = document.getElementById('result-original');
  const annImg  = document.getElementById('result-annotated');
  origImg.src   = data.original_image ? `data:image/png;base64,${data.original_image}` : APP.currentFileURL;
  annImg.src    = data.annotated_image
    ? `data:image/png;base64,${data.annotated_image}`
    : APP.currentFileURL;

  // Summary bar
  const avgConf = detections.length
    ? (detections.reduce((s, d) => s + (d.confidence || 0), 0) / detections.length * 100).toFixed(1)
    : 0;
  const maxSev  = data.summary?.highest_severity || getMaxSeverity(detections);
  const inferMs = data.inference_time_ms
    ? `${data.inference_time_ms}ms`
    : Math.round(elapsedMs) + 'ms';

  document.getElementById('sum-total').textContent      = detections.length;
  document.getElementById('sum-severity').textContent   = detections.length ? maxSev : 'None';
  document.getElementById('sum-confidence').textContent = detections.length ? avgConf + '%' : '—';
  document.getElementById('sum-time').textContent       = inferMs;

  // Severity color on sum-severity
  const sevEl = document.getElementById('sum-severity');
  const sevColors = { critical: 'var(--critical)', high: 'var(--warning)', moderate: 'var(--accent-cyan)', low: 'var(--success)' };
  sevEl.style.color = sevColors[maxSev.toLowerCase()] || 'var(--text-primary)';

  // Status badge
  const badge = document.getElementById('results-status-badge');
  if (detections.length === 0) {
    badge.className = 'results-badge success';
    badge.textContent = '✓ No Defects Detected';
    noDef.style.display = 'block';
    defsGrid.innerHTML = '';
  } else {
    badge.className = `results-badge ${maxSev.toLowerCase() === 'critical' ? 'danger' : maxSev.toLowerCase() === 'high' ? 'warning' : 'success'}`;
    badge.textContent = `⚠ ${detections.length} Defect${detections.length > 1 ? 's' : ''} Detected`;
    noDef.style.display = 'none';
    defsGrid.innerHTML = detections.map((d, i) => buildDefectCard(d, i)).join('');
  }

  // Reset voice panel
  document.getElementById('voice-panel').style.display = 'none';
}

// ─── Build Defect Card HTML ───────────────────────────────────────────────────
function buildDefectCard(det, idx) {
  const sev    = (det.severity_estimate || det.severity || 'moderate').toLowerCase();
  const conf   = det.confidence_percent || `${((det.confidence || 0) * 100).toFixed(1)}%`;
  const bbox   = det.box || det.bbox || [];
  const bboxStr = bbox.length ? `[${bbox.map(v => Math.round(v)).join(', ')}]` : 'N/A';
  const urgency = getUrgency(sev);
  const typeName = det.defect_type || det.class_name || det.label || 'Structural Defect';
  const cm     = det.countermeasure || det.recommendation || getDefaultCountermeasure(typeName);

  return `
    <div class="defect-card severity-${sev}">
      <div class="defect-card-header">
        <div>
          <div class="defect-type">${typeName}</div>
          <div style="font-size:11px;color:var(--text-muted);margin-top:2px;">ID #${String(det.defect_id || idx + 1).padStart(3, '0')}</div>
        </div>
        <span class="severity-badge ${sev}">${sev.toUpperCase()}</span>
      </div>

      <div class="confidence-wrap">
        <div class="confidence-row">
          <span class="confidence-label">Confidence</span>
          <span class="confidence-val">${conf}</span>
        </div>
        <div class="conf-bar-track">
          <div class="conf-bar-fill ${sev}" style="width:${det.confidence ? (det.confidence * 100) : 50}%"></div>
        </div>
      </div>

      <div class="defect-meta">
        <span class="meta-tag">📍 ${bboxStr}</span>
        ${det.area_percentage ? `<span class="meta-tag">📐 ${det.area_percentage}% of surface</span>` : ''}
        ${det.standards ? `<span class="meta-tag">📜 ${det.standards.split(',')[0]}</span>` : ''}
      </div>

      <div class="urgency-badge ${urgency.cls}">
        ${urgency.icon} ${det.action_urgency || urgency.label}
      </div>

      <div class="countermeasure-toggle" onclick="toggleCM(this)">
        <span>🔧 Engineering Countermeasure</span>
        <span>▾</span>
      </div>
      <div class="countermeasure-body">
        <p style="white-space:pre-line;margin:0 0 8px 0;line-height:1.5;">${cm}</p>
        ${det.materials ? `<div style="font-size:11px;color:var(--accent-cyan);margin-top:6px;"><strong>Materials:</strong> ${det.materials}</div>` : ''}
        ${det.ndt_protocol ? `<div style="font-size:11px;color:var(--text-muted);margin-top:4px;"><strong>NDT Protocol:</strong> ${det.ndt_protocol}</div>` : ''}
      </div>
    </div>
  `;
}

function toggleCM(el) {
  const body = el.nextElementSibling;
  body.classList.toggle('open');
  el.querySelector('span:last-child').textContent = body.classList.contains('open') ? '▴' : '▾';
}

function getUrgency(sev) {
  const map = {
    critical: { cls: 'immediate', icon: '🚨', label: 'Immediate Action Required' },
    high:     { cls: 'soon',      icon: '⚠️', label: 'Action Required Soon' },
    moderate: { cls: 'scheduled', icon: '📅', label: 'Schedule Maintenance' },
    low:      { cls: 'monitor',   icon: '👁',  label: 'Monitor Regularly' },
  };
  return map[sev] || map.moderate;
}

function getMaxSeverity(detections) {
  const order = ['critical', 'high', 'moderate', 'low'];
  for (const sev of order) {
    if (detections.some(d => (d.severity_estimate || d.severity || '').toLowerCase() === sev)) {
      return sev.charAt(0).toUpperCase() + sev.slice(1);
    }
  }
  return 'None';
}

// ─── Spinner ──────────────────────────────────────────────────────────────────
function showSpinner(text = 'Processing...') {
  document.getElementById('spinner-overlay').classList.add('show');
  document.getElementById('spinner-text').textContent = text;
}

function hideSpinner() {
  document.getElementById('spinner-overlay').classList.remove('show');
}

// ─── Toast Notifications ──────────────────────────────────────────────────────
function showToast(type, title, message, duration = 5000) {
  const container = document.getElementById('toast-container');
  const icons = { error: '❌', success: '✅', info: 'ℹ️', warning: '⚠️' };

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.innerHTML = `
    <span class="toast-icon">${icons[type] || '🔔'}</span>
    <div class="toast-body">
      <div class="toast-title">${title}</div>
      <div class="toast-msg">${message}</div>
    </div>
  `;

  container.appendChild(toast);

  setTimeout(() => {
    toast.classList.add('leaving');
    setTimeout(() => toast.remove(), 250);
  }, duration);
}

// ─── Dataset Tab ──────────────────────────────────────────────────────────────
let allDatasetImages = [];

async function initDatasetTab() {
  const grid = document.getElementById('dataset-grid');
  const countEl = document.getElementById('dataset-count');

  grid.innerHTML = `
    ${Array(6).fill('<div class="skeleton" style="height:200px;border-radius:10px;"></div>').join('')}
  `;

  try {
    const res  = await fetch('/api/dataset/images');
    const data = await res.json();

    if (!res.ok) throw new Error(data.error || 'Failed to load dataset');

    allDatasetImages = data.images || data || [];

    if (countEl) countEl.textContent = `${allDatasetImages.length} images`;

    // Build class filter chips
    const classes = [...new Set(allDatasetImages.map(img => img.class || img.label || 'unknown'))];
    const filterBar = document.getElementById('filter-bar');
    filterBar.innerHTML = `<button class="filter-chip active" data-class="all" onclick="filterDataset(this,'all')">All Classes</button>`;
    classes.forEach(cls => {
      const chip = document.createElement('button');
      chip.className = 'filter-chip';
      chip.dataset.class = cls;
      chip.textContent = cls;
      chip.onclick = function() { filterDataset(this, cls); };
      filterBar.appendChild(chip);
    });

    renderDatasetGrid(allDatasetImages);

  } catch (err) {
    grid.innerHTML = `
      <div style="grid-column:1/-1;text-align:center;padding:48px;color:var(--text-muted);">
        <div style="font-size:32px;margin-bottom:12px;">📭</div>
        <div style="font-size:15px;font-weight:600;color:var(--text-secondary);margin-bottom:6px;">Dataset Unavailable</div>
        <div style="font-size:13px;">${err.message}</div>
      </div>
    `;
    if (countEl) countEl.textContent = '—';
  }
}

function renderDatasetGrid(images) {
  const grid = document.getElementById('dataset-grid');

  if (images.length === 0) {
    grid.innerHTML = `<div style="grid-column:1/-1;text-align:center;padding:40px;color:var(--text-muted);">No images match this filter</div>`;
    return;
  }

  grid.innerHTML = images.slice(0, 60).map(img => {
    const name   = img.filename || img.name || 'image';
    const cls    = img.class || img.label || 'unknown';
    const imgSrc = img.url ? `/api/image-proxy?path=${encodeURIComponent(img.path || img.url)}` : '/api/image-proxy?path=' + encodeURIComponent(img.path || '');
    return `
      <div class="dataset-img-card" onclick="analyzeDatasetImage(${JSON.stringify(img).replace(/"/g, '&quot;')})">
        <img class="dataset-img-thumb" src="${imgSrc}" alt="${name}"
             onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22200%22 height=%22140%22><rect fill=%22%23111827%22 width=%22200%22 height=%22140%22/><text x=%2250%25%22 y=%2250%25%22 fill=%22%236b7280%22 text-anchor=%22middle%22 dy=%22.3em%22>No Preview</text></svg>'" />
        <div class="dataset-img-info">
          <div class="dataset-img-name" title="${name}">${name}</div>
          <div class="dataset-img-class">
            <span class="severity-badge ${mapClassToSeverity(cls)}" style="font-size:9px;padding:2px 6px;">${cls}</span>
          </div>
        </div>
      </div>
    `;
  }).join('');
}

function filterDataset(chipEl, className) {
  document.querySelectorAll('.filter-chip').forEach(c => c.classList.remove('active'));
  chipEl.classList.add('active');

  const filtered = className === 'all'
    ? allDatasetImages
    : allDatasetImages.filter(img => (img.class || img.label || '').toLowerCase() === className.toLowerCase());

  renderDatasetGrid(filtered);
}

function mapClassToSeverity(cls) {
  const map = { 'crack': 'critical', 'corrosion': 'high', 'spalling': 'high', 'delamination': 'moderate', 'efflorescence': 'low' };
  return map[cls.toLowerCase()] || 'moderate';
}

async function analyzeDatasetImage(imgData) {
  switchTab('inspect');
  showToast('info', 'Loading Dataset Image', `Loading ${imgData.filename || imgData.name || 'image'} for analysis...`);

  try {
    // Fetch the image as a blob
    const proxyUrl = `/api/image-proxy?path=${encodeURIComponent(imgData.path || imgData.url || '')}`;
    const res = await fetch(proxyUrl);
    if (!res.ok) throw new Error('Could not fetch image');

    const blob = await res.blob();
    const file = new File([blob], imgData.filename || 'dataset_image.jpg', { type: blob.type || 'image/jpeg' });
    loadFile(file);
  } catch (err) {
    showToast('error', 'Load Failed', err.message);
  }
}

// ─── PDF Export ───────────────────────────────────────────────────────────────
function exportPDF() {
  if (!APP.currentResult) {
    showToast('warning', 'No Results', 'Run an analysis first before exporting PDF.');
    return;
  }
  PDFExporter.generate(APP.currentResult, APP.currentFileURL, APP.currentFile?.name || 'bridge_image.jpg');
}

// ─── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  // Session start time
  document.getElementById('session-start-time') &&
    (document.getElementById('session-start-time').textContent = APP.sessionStart.toLocaleTimeString());

  // Health check
  checkHealth();
  setInterval(checkHealth, 30000);

  // Dashboard stats
  refreshDashboardStats();
});
