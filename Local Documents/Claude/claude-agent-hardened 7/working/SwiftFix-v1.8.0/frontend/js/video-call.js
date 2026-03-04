/**
 * SwiftFix — video-call.js  v25.9.1
 *
 * Two-mode video calling:
 *
 * MODE A — Daily.co (default when DAILY_API_KEY / room URL is available)
 *   - Uses Daily.co prebuilt iframe UI
 *   - TURN credentials still fetched and passed to Daily.co via callObject
 *
 * MODE B — Native WebRTC (fallback / self-hosted)
 *   - Pure RTCPeerConnection with TURN from /api/video/ice-servers
 *   - Signaling via /api/video/rooms/{id}/signal  (polling every 1.5s)
 *   - Full offer/answer/ICE-candidate exchange
 *   - Works on any infra — no third-party video service needed
 *
 * TURN setup: set TURN_SERVER_HOST + TURN_SECRET env vars on backend.
 * See /docs/coturn-setup.md for coturn installation guide.
 */

/* ═══════════════════════════════════════════════════════════════════════
   STATE
═══════════════════════════════════════════════════════════════════════ */
const API       = '/api';
const VIDEO_API = '/api/video';

let state = {
  token:           null,
  consultationId:  null,
  providerId:      null,
  serviceId:       null,
  roomUrl:         null,   // Daily.co URL (Mode A)
  roomId:          null,   // SwiftFix signaling room (Mode B)
  camOn:           true,
  micOn:           true,
  callStartTime:   null,
  callDurationSec: 0,
  hudVisible:      true,
  hudTimer:        null,
  timerInterval:   null,
  callRating:      0,
  mode:            null,   // 'daily' | 'webrtc'
  peerConn:        null,   // RTCPeerConnection (Mode B)
  localStream:     null,
  remoteStream:    null,
  signalPoller:    null,
  peerId:          null,   // 'customer' or 'provider'
  iceServers:      null,   // cached from API
};

let localStream = null;

/* ═══════════════════════════════════════════════════════════════════════
   BOOT
═══════════════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {
  state.token = sessionStorage.getItem('sf_token') || localStorage.getItem('sf_token');
  if (!state.token) { window.location.href = '/?auth=1'; return; }

  const params = new URLSearchParams(window.location.search);
  state.consultationId = params.get('id') || params.get('consultation_id');
  state.providerId     = params.get('provider') || params.get('provider_id');
  state.serviceId      = params.get('service') || 'cleaning';
  state.peerId         = params.get('peer') || 'customer';   // 'customer' | 'provider'

  setLoadingText('Checking your devices…');
  await Promise.all([setupDevices(), loadProviderInfo()]);
  await prefetchIceServers();  // fetch TURN config early so it's ready at join

  hideLoading();
  elById('precallScreen').classList.remove('hidden');
  elById('joinBtn').disabled = false;

  // Bind button events
  elById('joinBtn').onclick        = joinCall;
  elById('btnMic').onclick         = toggleMic;
  elById('btnCam').onclick         = toggleCam;
  elById('camToggle').onclick      = toggleCam;
  elById('micToggle').onclick      = toggleMic;
  document.querySelector('.ctrl-btn.end').onclick = endCall;
  document.querySelector('.tap-target').onclick   = toggleHud;

  // Post-call buttons
  const stars = document.querySelectorAll('.post-star');
  stars.forEach((s, i) => s.onclick = () => setRating(i + 1));
  document.querySelectorAll('.post-btn-primary').forEach(b => b.onclick = bookService);
  document.querySelectorAll('.post-btn-outline').forEach(b => b.onclick = () => window.history.back());
});

/* ═══════════════════════════════════════════════════════════════════════
   DEVICE SETUP
═══════════════════════════════════════════════════════════════════════ */
async function setupDevices() {
  try {
    localStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    state.localStream = localStream;
    elById('localVideo').srcObject = localStream;
    setCheckStatus('camStatus', 'ok', 'Ready');
    setCheckStatus('micStatus', 'ok', 'Ready');
    checkConnection();
  } catch (err) {
    if (err.name === 'NotAllowedError') {
      setCheckStatus('camStatus', 'err', 'Blocked');
      setCheckStatus('micStatus', 'err', 'Blocked');
      showToast('Camera/microphone blocked. Check browser permissions.');
    } else if (err.name === 'NotFoundError') {
      setCheckStatus('camStatus', 'warn', 'No camera');
      setCheckStatus('micStatus', 'warn', 'No mic');
    } else {
      setCheckStatus('camStatus', 'warn', err.name);
    }
  }
}

async function checkConnection() {
  try {
    const start = Date.now();
    await fetch('/api/health', { method: 'HEAD', cache: 'no-store' }).catch(() => {});
    const ms = Date.now() - start;
    setCheckStatus('connStatus', ms < 200 ? 'ok' : 'warn', ms < 200 ? 'Excellent' : ms < 600 ? 'Good' : 'Slow');
  } catch (_) {
    setCheckStatus('connStatus', 'warn', 'Offline?');
  }
}

/* ═══════════════════════════════════════════════════════════════════════
   ICE SERVER PRE-FETCH (TURN)
═══════════════════════════════════════════════════════════════════════ */
async function prefetchIceServers() {
  try {
    const res = await fetch(`${VIDEO_API}/ice-servers`, {
      headers: state.token ? { Authorization: `Bearer ${state.token}` } : {},
    });
    if (res.ok) {
      const data = await res.json();
      state.iceServers = data.ice_servers;
      const hasTurn = (data.ice_servers || []).some(s => (s.urls || '').toString().startsWith('turn'));
      if (!hasTurn) {
        console.warn('[SwiftFix] TURN server not configured — calls on restricted networks may fail.');
        setCheckStatus('connStatus', 'warn', 'STUN only');
      }
    }
  } catch (_) {
    // Non-fatal — fall back to default STUN
    state.iceServers = [
      { urls: 'stun:stun.l.google.com:19302' },
      { urls: 'stun:stun1.l.google.com:19302' },
    ];
  }
}

/* ═══════════════════════════════════════════════════════════════════════
   PROVIDER INFO
═══════════════════════════════════════════════════════════════════════ */
async function loadProviderInfo() {
  if (!state.providerId) {
    elById('provName').textContent = 'Service Provider';
    return;
  }
  try {
    const res = await fetch(`${API}/providers/${state.providerId}`, {
      headers: { Authorization: `Bearer ${state.token}` },
    });
    if (res.ok) {
      const p = await res.json();
      elById('provName').textContent   = p.name  || p.full_name  || 'Provider';
      elById('provMeta').textContent   = p.role  || p.service_type || 'Service Provider';
      elById('provRating').textContent = p.rating || p.average_rating || '5.0';
    }
  } catch (_) {}
}

/* ═══════════════════════════════════════════════════════════════════════
   JOIN CALL
═══════════════════════════════════════════════════════════════════════ */
async function joinCall() {
  elById('joinBtn').disabled = true;
  showLoading('Starting consultation…');

  // Make sure ICE servers are ready
  if (!state.iceServers) await prefetchIceServers();

  // Stop local preview — each mode acquires its own stream
  if (localStream) {
    localStream.getTracks().forEach(t => t.stop());
    localStream = null;
  }

  // Try Daily.co first (Mode A)
  const dailyRoomUrl = await tryGetDailyRoom();
  if (dailyRoomUrl) {
    state.mode = 'daily';
    state.roomUrl = dailyRoomUrl;
    loadDailyFrame(dailyRoomUrl);
    return;
  }

  // Fall back to native WebRTC (Mode B)
  state.mode = 'webrtc';
  await startWebRTCCall();
}

/* ═══════════════════════════════════════════════════════════════════════
   MODE A — Daily.co
═══════════════════════════════════════════════════════════════════════ */
async function tryGetDailyRoom() {
  // 1. Backend-provided room URL
  if (state.consultationId) {
    try {
      const res = await fetch(`${API}/v1/video/start`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${state.token}` },
        body:    JSON.stringify({ consultation_id: parseInt(state.consultationId) }),
      });
      if (res.ok) {
        const data = await res.json();
        const url  = data.session?.room_url || data.room_url;
        if (url) return url;
      }
    } catch (_) {}
  }

  // 2. Construct Daily.co URL directly if domain meta tag is set
  const dailyDomain = document.querySelector('meta[name="daily-domain"]')?.getAttribute('content');
  if (dailyDomain && dailyDomain !== 'YOUR_SUBDOMAIN.daily.co') {
    const roomName = `swiftfix-${state.providerId || 'demo'}-${Date.now()}`;
    return `https://${dailyDomain}/${roomName}`;
  }

  // 3. No Daily.co configured → fall through to WebRTC
  return null;
}

function loadDailyFrame(roomUrl) {
  setLoadingText('Connecting to room…');
  const iframe = elById('dailyFrame');
  iframe.src   = roomUrl;
  iframe.onload = () => {
    hideLoading();
    elById('precallScreen').classList.add('hidden');
    elById('callScreen').classList.add('active');
    state.callStartTime = Date.now();
    startCallTimer();
    scheduleHudHide();
  };
}

/* ═══════════════════════════════════════════════════════════════════════
   MODE B — Native WebRTC with TURN
═══════════════════════════════════════════════════════════════════════ */
async function startWebRTCCall() {
  setLoadingText('Connecting peer-to-peer…');

  try {
    // Acquire media
    state.localStream = await navigator.mediaDevices.getUserMedia({
      video: state.camOn, audio: state.micOn,
    });

    // Create or join signaling room
    let roomId = state.roomId || new URLSearchParams(window.location.search).get('room_id');

    if (!roomId) {
      // Caller (customer) creates the room
      const res = await fetch(`${VIDEO_API}/rooms`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${state.token}` },
        body:    JSON.stringify({
          booking_id:   state.consultationId,
          provider_id:  state.providerId,
          customer_id:  state.peerId === 'customer' ? _userId() : null,
          service_type: state.serviceId,
        }),
      });
      const data = await res.json();
      roomId = data.room_id;
      state.roomId = roomId;

      // Share room URL so provider can join (in production this is sent via push notification)
      const joinUrl = `${location.origin}${location.pathname}?room_id=${roomId}&peer=provider&provider=${state.providerId}`;
      void('[SwiftFix] Share this join URL with provider:', joinUrl);
    }

    // Build RTCPeerConnection with TURN
    const iceConfig = { iceServers: state.iceServers || [] };
    const pc = new RTCPeerConnection(iceConfig);
    state.peerConn = pc;

    // Add local tracks
    state.localStream.getTracks().forEach(t => pc.addTrack(t, state.localStream));

    // Remote stream → hidden video element in DOM
    const remoteStream = new MediaStream();
    state.remoteStream = remoteStream;
    let remoteVideo = elById('remoteVideo');
    if (!remoteVideo) {
      remoteVideo = document.createElement('video');
      remoteVideo.id = 'remoteVideo';
      remoteVideo.autoplay = remoteVideo.playsInline = true;
      remoteVideo.style.cssText = 'width:100%;height:100%;object-fit:cover;position:absolute;inset:0;';
      elById('callScreen').prepend(remoteVideo);
    }
    remoteVideo.srcObject = remoteStream;
    pc.ontrack = e => e.streams[0]?.getTracks().forEach(t => remoteStream.addTrack(t));

    // ICE candidates → signal to remote peer
    pc.onicecandidate = e => {
      if (e.candidate) {
        sendSignal(roomId, {
          from_peer: state.peerId,
          to_peer:   state.peerId === 'customer' ? 'provider' : 'customer',
          type:      'ice-candidate',
          payload:   e.candidate.toJSON(),
        });
      }
    };

    pc.onconnectionstatechange = () => {
      const s = pc.connectionState;
      if (s === 'connected') {
        hideLoading();
        elById('precallScreen').classList.add('hidden');
        elById('callScreen').classList.add('active');
        state.callStartTime = Date.now();
        startCallTimer();
        scheduleHudHide();
      } else if (s === 'failed') {
        showToast('Connection failed. Check your network and TURN server config.');
      } else if (s === 'disconnected') {
        showToast('Connection lost. Reconnecting…');
      }
    };

    // Caller creates offer; joiner waits for offer then answers
    const isCallerRole = state.peerId === 'customer';
    if (isCallerRole) {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      sendSignal(roomId, {
        from_peer: 'customer',
        to_peer:   'provider',
        type:      'offer',
        payload:   { sdp: offer.sdp, type: offer.type },
      });
    }

    // Start polling for remote signals
    state.signalPoller = setInterval(() => pollSignals(roomId, pc), 1500);

  } catch (err) {
    hideLoading();
    elById('joinBtn').disabled = false;
    showToast('Could not start call. Check your network and try again.');
    console.error('[SwiftFix] WebRTC error:', err);
  }
}

async function sendSignal(roomId, body) {
  try {
    await fetch(`${VIDEO_API}/rooms/${roomId}/signal`, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${state.token}` },
      body:    JSON.stringify(body),
    });
  } catch (_) {}
}

async function pollSignals(roomId, pc) {
  try {
    const res = await fetch(`${VIDEO_API}/rooms/${roomId}/signals?peer_id=${state.peerId}`, {
      headers: { Authorization: `Bearer ${state.token}` },
    });
    if (!res.ok) return;
    const data = await res.json();
    for (const sig of (data.signals || [])) {
      await handleRemoteSignal(sig, roomId, pc);
    }
  } catch (_) {}
}

async function handleRemoteSignal(sig, roomId, pc) {
  try {
    if (sig.type === 'offer') {
      await pc.setRemoteDescription(new RTCSessionDescription(sig.payload));
      const answer = await pc.createAnswer();
      await pc.setLocalDescription(answer);
      sendSignal(roomId, {
        from_peer: state.peerId,
        to_peer:   sig.from_peer,
        type:      'answer',
        payload:   { sdp: answer.sdp, type: answer.type },
      });
    } else if (sig.type === 'answer') {
      if (pc.signalingState === 'have-local-offer') {
        await pc.setRemoteDescription(new RTCSessionDescription(sig.payload));
      }
    } else if (sig.type === 'ice-candidate') {
      await pc.addIceCandidate(new RTCIceCandidate(sig.payload));
    }
  } catch (err) {
    console.warn('[SwiftFix] Signal handling error:', err.message);
  }
}

function _userId() {
  try {
    const u = JSON.parse(sessionStorage.getItem('sf_user') || localStorage.getItem('sf_user') || '{}');
    return String(u.id || 'unknown');
  } catch (_) { return 'unknown'; }
}

/* ═══════════════════════════════════════════════════════════════════════
   MEDIA CONTROLS
═══════════════════════════════════════════════════════════════════════ */
function toggleMic() {
  state.micOn = !state.micOn;
  // Apply to active stream (Daily or WebRTC)
  const stream = state.localStream || localStream;
  if (stream) stream.getAudioTracks().forEach(t => { t.enabled = state.micOn; });
  // Toggle visual state
  const btn = elById('btnMic');
  btn.classList.toggle('on',  state.micOn);
  btn.classList.toggle('off', !state.micOn);
  const tog = elById('micToggle');
  if (tog) tog.classList.toggle('on', state.micOn);
}

function toggleCam() {
  state.camOn = !state.camOn;
  const stream = state.localStream || localStream;
  if (stream) stream.getVideoTracks().forEach(t => { t.enabled = state.camOn; });
  elById('btnCam').classList.toggle('on',  state.camOn);
  elById('btnCam').classList.toggle('off', !state.camOn);
  elById('camOffMsg')?.classList.toggle('show', !state.camOn);
  const tog = elById('camToggle');
  if (tog) tog.classList.toggle('on', state.camOn);
}

/* ═══════════════════════════════════════════════════════════════════════
   CALL TIMER + HUD
═══════════════════════════════════════════════════════════════════════ */
function startCallTimer() {
  state.timerInterval = setInterval(() => {
    const sec  = Math.floor((Date.now() - state.callStartTime) / 1000);
    const m    = String(Math.floor(sec / 60)).padStart(2, '0');
    const s    = String(sec % 60).padStart(2, '0');
    const el   = elById('callTimer');
    if (el) el.textContent = `${m}:${s}`;
    state.callDurationSec = sec;
  }, 1000);
}

function scheduleHudHide(delay = 4000) {
  clearTimeout(state.hudTimer);
  state.hudTimer = setTimeout(() => {
    elById('callHud')?.classList.add('hidden');
    elById('callControls')?.classList.add('hidden');
    state.hudVisible = false;
  }, delay);
}

function toggleHud() {
  state.hudVisible = !state.hudVisible;
  elById('callHud')?.classList.toggle('hidden', !state.hudVisible);
  elById('callControls')?.classList.toggle('hidden', !state.hudVisible);
  if (state.hudVisible) scheduleHudHide();
}

/* ═══════════════════════════════════════════════════════════════════════
   END CALL
═══════════════════════════════════════════════════════════════════════ */
async function endCall() {
  clearInterval(state.timerInterval);
  clearTimeout(state.hudTimer);
  clearInterval(state.signalPoller);

  // Stop media
  [state.localStream, localStream].forEach(s => s?.getTracks().forEach(t => t.stop()));
  state.peerConn?.close();

  // End signaling room
  if (state.roomId) {
    try {
      await fetch(`${VIDEO_API}/rooms/${state.roomId}/end`, {
        method:  'PUT',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${state.token}` },
        body:    JSON.stringify({ duration_sec: state.callDurationSec, peer_id: state.peerId }),
      });
    } catch (_) {}
  }

  // Switch to post-call
  elById('callScreen').classList.remove('active');
  const dur = state.callDurationSec;
  const min = Math.floor(dur / 60), sec = dur % 60;
  elById('callDurationDisplay').textContent = min > 0 ? `${min} min ${sec} sec` : `${sec} sec`;
  const post = elById('postcallScreen');
  post.style.display = 'flex';
  post.classList.add('active');
}

/* ═══════════════════════════════════════════════════════════════════════
   POST-CALL
═══════════════════════════════════════════════════════════════════════ */
function setRating(r) {
  state.callRating = r;
  document.querySelectorAll('.post-star').forEach((s, i) => s.classList.toggle('lit', i < r));
}

function bookService() {
  window.location.href = `/booking.html?service=${state.serviceId || 'cleaning'}`;
}

/* ═══════════════════════════════════════════════════════════════════════
   UTILITIES
═══════════════════════════════════════════════════════════════════════ */
function elById(id) { return document.getElementById(id); }

function setCheckStatus(id, cls, text) {
  const el = elById(id);
  if (!el) return;
  el.textContent = text;
  el.className   = `check-status ${cls}`;
}

function showLoading(text) {
  setLoadingText(text);
  elById('loadingOverlay').classList.remove('hidden');
}

function hideLoading() {
  elById('loadingOverlay').classList.add('hidden');
}

function setLoadingText(text) {
  const el = elById('loadingText');
  if (el) el.textContent = text;
}

function showToast(msg, dur = 3500) {
  const t = elById('toast');
  if (!t) return;
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), dur);
}
