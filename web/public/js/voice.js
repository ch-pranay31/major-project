/* ═══════════════════════════════════════════════════════════════════════
   BridgeAI — voice.js (Voice Analysis & Audio Waveform Player)
   ═══════════════════════════════════════════════════════════════════════ */

'use strict';

const VoicePlayer = {
  audio: null,
  audioCtx: null,
  analyser: null,
  dataArray: null,
  animationId: null,
  isPlaying: false,
  currentAudioUrl: null,

  initAudio(audioSrc) {
    if (this.audio) {
      this.audio.pause();
      if (this.currentAudioUrl) URL.revokeObjectURL(this.currentAudioUrl);
    }

    this.audio = new Audio(audioSrc);
    this.isPlaying = false;
    const playBtn = document.getElementById('play-pause-btn');
    if (playBtn) {
      playBtn.textContent = '▶';
      playBtn.disabled = false;
    }

    this.audio.addEventListener('play', () => {
      this.isPlaying = true;
      if (playBtn) playBtn.textContent = '⏸';
      const status = document.getElementById('voice-status');
      if (status) status.textContent = 'Playing structural engineering acoustic diagnostic...';
      this.startWaveform();
    });

    this.audio.addEventListener('pause', () => {
      this.isPlaying = false;
      if (playBtn) playBtn.textContent = '▶';
      const status = document.getElementById('voice-status');
      if (status) status.textContent = 'Playback paused';
      this.stopWaveform();
    });

    this.audio.addEventListener('ended', () => {
      this.isPlaying = false;
      if (playBtn) playBtn.textContent = '▶';
      const status = document.getElementById('voice-status');
      if (status) status.textContent = 'Analysis audio playback complete';
      this.stopWaveform();
    });
  },

  startWaveform() {
    const canvas = document.getElementById('waveform-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const width = canvas.width = canvas.offsetWidth || 300;
    const height = canvas.height = canvas.offsetHeight || 50;

    const draw = () => {
      if (!this.isPlaying) return;
      ctx.clearRect(0, 0, width, height);
      
      const bars = 32;
      const barWidth = (width / bars) - 2;
      const t = Date.now() / 150;

      for (let i = 0; i < bars; i++) {
        // Dynamic simulated acoustic harmonic waveform
        const h = Math.abs(Math.sin(t + i * 0.35)) * (height * 0.75) + 4;
        const x = i * (barWidth + 2);
        const y = (height - h) / 2;

        const grad = ctx.createLinearGradient(0, y, 0, y + h);
        grad.addColorStop(0, '#60a5fa');
        grad.addColorStop(1, '#3b82f6');

        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, h, 2);
        ctx.fill();
      }
      this.animationId = requestAnimationFrame(draw);
    };

    if (this.animationId) cancelAnimationFrame(this.animationId);
    this.animationId = requestAnimationFrame(draw);
  },

  stopWaveform() {
    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
      this.animationId = null;
    }
    const canvas = document.getElementById('waveform-canvas');
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      // Flat idle line
      ctx.fillStyle = '#374151';
      for (let i = 0; i < 32; i++) {
        const barWidth = (canvas.width / 32) - 2;
        ctx.fillRect(i * (barWidth + 2), canvas.height / 2 - 2, barWidth, 4);
      }
    }
  },

  toggle() {
    if (!this.audio) return;
    if (this.isPlaying) {
      this.audio.pause();
    } else {
      this.audio.play().catch(e => console.error("Playback error:", e));
    }
  }
};

async function requestVoiceReport() {
  if (!APP.currentResult) {
    showToast('warning', 'No Defects', 'Run an analysis on an image first.');
    return;
  }

  const voicePanel = document.getElementById('voice-panel');
  const voiceStatus = document.getElementById('voice-status');
  const transcriptBox = document.getElementById('transcript-box');
  const playBtn = document.getElementById('play-pause-btn');

  voicePanel.style.display = 'block';
  voiceStatus.textContent = 'Generating engineering voice analysis via Groq / gTTS...';
  transcriptBox.innerHTML = '<span style="color:var(--text-muted)">Synthesizing expert diagnostic statement...</span>';
  if (playBtn) playBtn.disabled = true;

  try {
    const payload = {
      defects: APP.currentResult.defects || [],
      summary: APP.currentResult.summary || {}
    };

    const res = await fetch('/api/voice-report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: 'Voice service unavailable' }));
      throw new Error(err.error || err.detail || 'Failed to synthesize voice analysis');
    }

    const contentType = res.headers.get('content-type') || '';

    // Handle binary MP3 stream or JSON with base64
    if (contentType.includes('audio/')) {
      const blob = await res.blob();
      const audioUrl = URL.createObjectURL(blob);
      VoicePlayer.currentAudioUrl = audioUrl;
      VoicePlayer.initAudio(audioUrl);
      voiceStatus.textContent = 'Voice alert generated. Press Play to listen.';
      // Synthesize fallback transcript if purely binary
      transcriptBox.innerHTML = `<strong>Spoken Diagnostic:</strong> AI Senior Engineer report dispatched. Audio stream loaded successfully.`;
      VoicePlayer.toggle(); // Auto play
    } else {
      const data = await res.json();
      if (data.transcript) {
        transcriptBox.innerHTML = `<strong>Spoken Diagnostic Statement:</strong><br>${data.transcript}`;
      }
      if (data.audio_base64) {
        const audioSrc = `data:${data.audio_mime || 'audio/mpeg'};base64,${data.audio_base64}`;
        VoicePlayer.initAudio(audioSrc);
        voiceStatus.textContent = 'Voice analysis ready. Playing automatically...';
        VoicePlayer.toggle();
      } else {
        voiceStatus.textContent = 'Text diagnostic generated (TTS audio unavailable).';
        // Web Speech API fallback for local browser TTS!
        if ('speechSynthesis' in window && data.transcript) {
          const utter = new SpeechSynthesisUtterance(data.transcript);
          utter.rate = 0.95;
          utter.pitch = 1.0;
          utter.onstart = () => {
            VoicePlayer.isPlaying = true;
            VoicePlayer.startWaveform();
            if (playBtn) { playBtn.textContent = '⏸'; playBtn.disabled = false; }
            voiceStatus.textContent = 'Speaking via local synthesis engine...';
          };
          utter.onend = () => {
            VoicePlayer.isPlaying = false;
            VoicePlayer.stopWaveform();
            if (playBtn) playBtn.textContent = '▶';
            voiceStatus.textContent = 'Finished speaking';
          };
          window.speechSynthesis.speak(utter);
        }
      }
    }
  } catch (err) {
    voiceStatus.textContent = 'Voice generation error: ' + err.message;
    showToast('error', 'Voice Report Failed', err.message);
  }
}

function toggleVoicePlayback() {
  VoicePlayer.toggle();
}

