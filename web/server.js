const express = require('express');
const multer = require('multer');
const axios = require('axios');
const FormData = require('form-data');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = 3000;
const PYTHON_API = 'http://localhost:8000';

// ─── Middleware ────────────────────────────────────────────────────────────────
app.use(express.json());
app.use(express.urlencoded({ extended: true }));
app.use(express.static(path.join(__dirname, 'public')));

// Memory storage for uploads (no disk write needed before forwarding)
const storage = multer.memoryStorage();
const upload = multer({
  storage,
  limits: { fileSize: 50 * 1024 * 1024 }, // 50 MB
  fileFilter: (req, file, cb) => {
    const allowed = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp'];
    if (allowed.includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error('Only image files are allowed (JPEG, PNG, WEBP, BMP)'));
    }
  }
});

// ─── Helper: forward to Python API ────────────────────────────────────────────
async function pythonGet(endpoint, res, label) {
  try {
    const response = await axios.get(`${PYTHON_API}${endpoint}`, { timeout: 30000 });
    return res.json(response.data);
  } catch (err) {
    if (err.code === 'ECONNREFUSED') {
      return res.status(503).json({
        error: 'Python API server is not running',
        detail: `Could not connect to ${PYTHON_API}. Start the FastAPI server first.`,
        endpoint
      });
    }
    const status = err.response?.status || 500;
    return res.status(status).json({
      error: err.response?.data?.detail || err.message,
      endpoint
    });
  }
}

// ─── API Routes ───────────────────────────────────────────────────────────────

// Health check
app.get('/api/health', async (req, res) => {
  try {
    const response = await axios.get(`${PYTHON_API}/api/health`, { timeout: 5000 });
    res.json({ node: 'ok', python: response.data });
  } catch (err) {
    res.status(503).json({
      node: 'ok',
      python: 'unavailable',
      detail: err.code === 'ECONNREFUSED'
        ? 'Python FastAPI server is not running on port 8000'
        : err.message
    });
  }
});

// Analyze image — forward multipart to Python
app.post('/api/analyze', upload.single('file'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No image file provided' });
  }

  const form = new FormData();
  form.append('file', req.file.buffer, {
    filename: req.file.originalname,
    contentType: req.file.mimetype
  });

  // Forward optional params
  if (req.body.confidence) form.append('confidence', req.body.confidence);
  if (req.body.iou)        form.append('iou', req.body.iou);

  try {
    const response = await axios.post(`${PYTHON_API}/api/analyze`, form, {
      headers: form.getHeaders(),
      timeout: 120000,
      maxContentLength: Infinity,
      maxBodyLength: Infinity,
      responseType: 'json'
    });
    return res.json(response.data);
  } catch (err) {
    if (err.code === 'ECONNREFUSED') {
      return res.status(503).json({
        error: 'Python API server is not running',
        detail: `Could not connect to ${PYTHON_API}. Please start the FastAPI server.`
      });
    }
    const status = err.response?.status || 500;
    return res.status(status).json({
      error: err.response?.data?.detail || err.message
    });
  }
});

// Get metrics
app.get('/api/metrics', (req, res) => pythonGet('/api/metrics', res, 'metrics'));

// Get dataset info
app.get('/api/dataset', (req, res) => pythonGet('/api/dataset-stats', res, 'dataset'));

// Get dataset images list
app.get('/api/dataset/images', async (req, res) => {
  try {
    const response = await axios.get(`${PYTHON_API}/api/dataset-stats`, { timeout: 30000 });
    const samples = response.data.sample_images || [];
    const formatted = samples.map(img => ({
      filename: img.filename,
      name: img.filename,
      path: img.path,
      class: (img.defect_types && img.defect_types[0]) ? img.defect_types[0] : 'cracks',
      defect_types: img.defect_types || [],
      count: img.defect_count || 1
    }));
    return res.json({ images: formatted, total: response.data.total, counts: response.data.counts });
  } catch (err) {
    if (err.code === 'ECONNREFUSED') {
      return res.status(503).json({ error: 'Python API server offline' });
    }
    return res.status(500).json({ error: err.message });
  }
});

// Proxy voice report
app.post('/api/voice-report', express.json(), async (req, res) => {
  try {
    const response = await axios.post(`${PYTHON_API}/api/voice-report`, req.body, {
      timeout: 60000,
    });
    return res.json(response.data);
  } catch (err) {
    if (err.code === 'ECONNREFUSED') {
      return res.status(503).json({
        error: 'Python API server is not running',
        detail: 'Start the FastAPI server to use voice analysis.'
      });
    }
    return res.status(err.response?.status || 500).json({
      error: err.response?.data?.detail || err.message
    });
  }
});

// Serve dataset images directly from disk if available, else proxy
app.get('/api/image-proxy', async (req, res) => {
  const { path: imgPath } = req.query;
  if (!imgPath) return res.status(400).json({ error: 'path param required' });

  // Try direct local file resolution first
  const resolved = path.resolve(imgPath);
  if (fs.existsSync(resolved)) {
    return res.sendFile(resolved);
  }

  // Fallback to Python API
  try {
    const response = await axios.get(`${PYTHON_API}/image?path=${encodeURIComponent(imgPath)}`, {
      responseType: 'arraybuffer',
      timeout: 15000
    });
    res.set('Content-Type', response.headers['content-type'] || 'image/jpeg');
    return res.send(Buffer.from(response.data));
  } catch (err) {
    return res.status(err.response?.status || 500).json({ error: err.message });
  }
});

// ─── Catch-all: serve SPA ─────────────────────────────────────────────────────
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// ─── Error handler ─────────────────────────────────────────────────────────────
app.use((err, req, res, next) => {
  if (err instanceof multer.MulterError) {
    if (err.code === 'LIMIT_FILE_SIZE') {
      return res.status(413).json({ error: 'File too large. Maximum size is 50 MB.' });
    }
    return res.status(400).json({ error: err.message });
  }
  if (err.message && err.message.includes('Only image files')) {
    return res.status(415).json({ error: err.message });
  }
  console.error('Unhandled error:', err);
  res.status(500).json({ error: 'Internal server error' });
});

// ─── Start ────────────────────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n  ╔══════════════════════════════════════════════╗`);
  console.log(`  ║   BridgeAI  –  Structural Defect Platform    ║`);
  console.log(`  ║   Node.js Express Server                     ║`);
  console.log(`  ╠══════════════════════════════════════════════╣`);
  console.log(`  ║   Web UI  →  http://localhost:${PORT}           ║`);
  console.log(`  ║   Python API expected at port 8000           ║`);
  console.log(`  ╚══════════════════════════════════════════════╝\n`);
});
