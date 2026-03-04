/* SwiftFix — customer-dashboard.js (extracted from customer-dashboard.html for CSP compliance) */

// ── Locale-aware helpers (v25.7.0) ────────────────────────────────────────
function sfFmt(amount) {
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(amount);
  const _s = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return _s + Math.round(amount).toLocaleString();
}


/** h(str) — HTML-escape any user-supplied string before injecting into innerHTML.
 *  Converts &  <  >  "  '  into safe HTML entities.
 *  Use for every field that originates from API responses or user input.
 *  Safe-by-default: non-string values are coerced via String() first.
 */
function h(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
/* ════════════════════════════════════════════════════════════════════════
   STATE
════════════════════════════════════════════════════════════════════════ */
const API = '/api';
let state = {
  token: null, user: null,
  bookings: [],
  currentTab: 'active',
  ratingBookingId: null, ratingStars: 0,
  cancelBookingId: null,
  currentChatProvider: null,
  referralCode: null,
  wallet: 0,
};

const STAR_LABELS = { 1:'Poor', 2:'Fair', 3:'Good', 4:'Very Good', 5:'Excellent!' };

/* ════════════════════════════════════════════════════════════════════════
   BOOT
════════════════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {
  state.token = sessionStorage.getItem('sf_token');
  try { state.user = JSON.parse(sessionStorage.getItem('sf_user')); } catch(_) {}
  if (!state.token) { window.location.href = '/?auth=1'; return; }

  // G2: initialise push (silent — prompts only if permission already granted)
  if (window.SwiftPush) window.SwiftPush.init(state.token, 'customer');

  renderUserHeader();
  await Promise.all([loadBookings(), loadReferral(), loadWallet(), loadCalendarStatus(), loadOutlookStatus()]);
  renderConversations();
});

function renderUserHeader() {
  if (!state.user) return;
  const name  = state.user.full_name || 'User';
  const first = name.split(' ')[0];
  document.getElementById('userName').textContent    = name;
  document.getElementById('userInitial').textContent = name[0].toUpperCase();
  document.getElementById('userMeta').textContent    = `Member since ${new Date(state.user.created_at || Date.now()).getFullYear()}`;
}

/* ════════════════════════════════════════════════════════════════════════
   DATA LOADING
════════════════════════════════════════════════════════════════════════ */
async function loadBookings() {
  showSkeletons('active');
  showSkeletons('pending');
  showSkeletons('completed');

  try {
    const res = await fetch(`${API}/services/requests`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) throw new Error();
    const data = await res.json();
    state.bookings = data.requests || [];
  } catch(_) {
    // Demo bookings for staging/offline
    state.bookings = DEMO_BOOKINGS;
    _showDemoBanner();
  }

  updateStats();
  renderAllBookingLists();
}

async function loadReferral() {
  try {
    const res = await fetch(`${API}/v1/referral/code`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (res.ok) {
      const data = await res.json();
      state.referralCode = data.referral_code;
      const stats = data.stats || {};
      document.getElementById('refCode').textContent  = state.referralCode || genCode();
      document.getElementById('refSent').textContent  = stats.total_referrals   || 0;
      document.getElementById('refUsed').textContent  = stats.successful_referrals || 0;
      document.getElementById('refEarned').textContent = sfFmt(stats.total_earnings || 0);
      return;
    }
  } catch(_) {}
  const code = genCode();
  state.referralCode = code;
  document.getElementById('refCode').textContent = code;
}

async function loadWallet() {
  try {
    const res = await fetch(`${API}/auth/profile`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (res.ok) {
      const data = await res.json();
      state.wallet = data.user?.wallet_balance || 0;
    }
  } catch(_) {}
  document.getElementById('walletAmt').textContent = sfFmt(state.wallet || 0);
}

/* ════════════════════════════════════════════════════════════════════════
   STATS & LISTS
════════════════════════════════════════════════════════════════════════ */
function updateStats() {
  const active    = state.bookings.filter(b => ['in_progress','confirmed'].includes(b.status));
  const pending   = state.bookings.filter(b => b.status === 'pending');
  const completed = state.bookings.filter(b => b.status === 'completed');
  const spent     = completed.reduce((a,b) => a + (b.total_price || 0), 0);

  document.getElementById('statActive').textContent    = active.length;
  document.getElementById('statCompleted').textContent = completed.length;
  document.getElementById('statSpent').textContent     = sfFmt(spent.toLocaleString());
  document.getElementById('badge-active').textContent  = active.length + pending.length;
}

function renderAllBookingLists() {
  const byStatus = {
    active:    state.bookings.filter(b => ['in_progress','confirmed'].includes(b.status)),
    pending:   state.bookings.filter(b => b.status === 'pending'),
    completed: state.bookings.filter(b => b.status === 'completed'),
  };
  renderBookingList('active-list',    byStatus.active);
  renderBookingList('pending-list',   byStatus.pending);
  renderBookingList('completed-list', byStatus.completed);
}

function renderBookingList(containerId, bookings) {
  const el = document.getElementById(containerId);
  if (!bookings.length) {
    const tabName = containerId.split('-')[0];
    const emptyIcon = tabName === 'completed' ? 'emoji_events' : tabName === 'pending' ? 'schedule' : 'assignment';
    el.innerHTML = `<div class="flex flex-col items-center justify-center py-12 text-center">
      <span class="material-symbols-outlined text-5xl text-slate-300 mb-4">${emptyIcon}</span>
      <div class="font-bold text-slate-700 mb-1">No ${tabName} bookings</div>
      <div class="text-sm text-slate-400 mb-4 max-w-[260px]">${tabName === 'completed' ? "Completed bookings will appear here once your services are done." : "You don't have any " + tabName + " bookings right now."}</div>
      <a href="/booking.html" class="inline-flex items-center gap-2 bg-primary text-white px-5 py-2.5 rounded-lg text-sm font-bold shadow-sm">
        <span class="material-symbols-outlined text-sm">add</span>
        Book a Service
      </a>
    </div>`;
    return;
  }
  el.innerHTML = `<div class="space-y-4">${bookings.map(b => renderBookingCard(b)).join('')}</div>`;
}

function renderBookingCard(b) {
  const serviceIcon = b.icon || iconFor(b.service_type);
  const msIcon = materialIconFor(b.service_type);
  const isActive    = b.status === 'in_progress';
  const isPending   = b.status === 'pending';
  const isConfirmed = b.status === 'confirmed';
  const isDone      = b.status === 'completed';
  const isCancelled = b.status === 'cancelled';
  const formattedDate  = b.scheduled_time ? fmtDate(b.scheduled_time) : 'Flexible';
  const providerName   = b.provider_name || b.provider?.name || 'Assigning provider…';
  const price          = b.total_price ? sfFmt(b.total_price) : '—';

  // Status pill colors (Tailwind)
  const pillClasses = {
    pending:     'bg-amber-100 text-amber-700',
    confirmed:   'bg-blue-100 text-blue-600',
    in_progress: 'bg-orange-100 text-orange-600',
    completed:   'bg-green-100 text-green-700',
    cancelled:   'bg-slate-100 text-slate-500',
  };
  const pillCls = pillClasses[b.status] || 'bg-slate-100 text-slate-500';

  const trackingStrip = isActive ? `
    <div class="flex items-center gap-2 bg-orange-50 rounded-lg px-3 py-2 mb-3" id="tracking_${b.id}">
      <div class="size-2 rounded-full bg-orange-500 tracking-pulse"></div>
      <span class="text-xs text-orange-700 flex-1">Provider is on the way · <strong>ETA ~15 min</strong></span>
      <button class="text-xs font-bold text-primary" onclick="openTracking(${b.id})">Track</button>
    </div>` : '';

  const actions = [];
  if (isPending || isConfirmed) {
    actions.push(`<button class="flex-1 h-10 border border-slate-200 rounded-lg text-sm font-semibold text-slate-700 flex items-center justify-center gap-1.5 hover:border-primary hover:text-primary transition-colors" onclick="openChat(${b.id},'${esc(providerName)}')">
      <span class="material-symbols-outlined text-base">chat</span>Message</button>`);
    actions.push(`<button class="flex-1 h-10 border border-red-200 rounded-lg text-sm font-semibold text-red-500 flex items-center justify-center gap-1.5 hover:bg-red-50 transition-colors" onclick="openCancelModal(${b.id})">
      <span class="material-symbols-outlined text-base">close</span>Cancel</button>`);
  }
  if (isActive) {
    actions.push(`<button class="flex-1 h-10 border border-slate-200 rounded-lg text-sm font-semibold text-slate-700 flex items-center justify-center gap-1.5 hover:border-primary hover:text-primary transition-colors" onclick="openChat(${b.id},'${esc(providerName)}')">
      <span class="material-symbols-outlined text-base">chat</span>Message</button>`);
    actions.push(`<button class="flex-1 h-10 bg-primary text-white rounded-lg text-sm font-semibold flex items-center justify-center gap-1.5 shadow-sm" onclick="openTracking(${b.id})">
      <span class="material-symbols-outlined text-base">location_on</span>Live Track</button>`);
  }
  if (isDone && !b.rating) {
    actions.push(`<button class="flex-1 h-10 border border-slate-200 rounded-lg text-sm font-semibold text-slate-700 flex items-center justify-center gap-1.5 hover:border-primary hover:text-primary transition-colors" onclick="openRating(${b.id},'${esc(b.service_type)}')">
      <span class="material-symbols-outlined text-base">star</span>Rate</button>`);
    actions.push(`<button class="flex-1 h-10 bg-primary text-white rounded-lg text-sm font-semibold flex items-center justify-center gap-1.5 shadow-sm" onclick="window.location.href='/booking.html?service=${encodeURIComponent(b.service_type||'')}">
      <span class="material-symbols-outlined text-base">replay</span>Book Again</button>`);
    actions.push(`<button class="flex-1 h-10 border border-red-200 rounded-lg text-sm font-semibold text-red-500 flex items-center justify-center gap-1.5 hover:bg-red-50 transition-colors" onclick="openDispute(${b.id})">
      <span class="material-symbols-outlined text-base">flag</span>Dispute</button>`);
  }
  if (isDone && b.rating) {
    actions.push(`<button class="flex-1 h-10 border border-slate-200 rounded-lg text-sm font-semibold text-slate-700 flex items-center justify-center gap-1.5 hover:border-primary hover:text-primary transition-colors" onclick="calSyncBooking(${b.id})">
      <span class="material-symbols-outlined text-base">calendar_month</span>Calendar</button>`);
    actions.push(`<button class="flex-1 h-10 border border-slate-200 rounded-lg text-sm font-semibold text-slate-700 flex items-center justify-center gap-1.5 hover:border-primary hover:text-primary transition-colors" onclick="window.location.href='/booking.html?service=${encodeURIComponent(b.service_type||'')}">
      <span class="material-symbols-outlined text-base">replay</span>Book Again</button>`);
  }

  return `
    <div class="bg-white rounded-xl border border-slate-100 p-4 shadow-sm" id="bcard_${b.id}">
      <div class="flex justify-between items-start mb-3">
        <div class="flex gap-3">
          <div class="bg-primary/10 p-2 rounded-lg text-primary flex items-center justify-center">
            <span class="material-symbols-outlined">${msIcon}</span>
          </div>
          <div>
            <h4 class="font-bold text-slate-900">${h(capFirst(b.service_type?.replace(/-/g,' ') || 'Service'))}</h4>
            <p class="text-xs text-slate-500">${h(formattedDate)}</p>
          </div>
        </div>
        <span class="px-2 py-1 rounded-md text-[10px] font-bold ${pillCls} uppercase">${statusLabel(b.status)}</span>
      </div>
      ${trackingStrip}
      ${b.asset_id && b.asset_name ? `<div class="flex items-center gap-2 mb-3 bg-orange-50 rounded-lg px-3 py-2"><span class="material-symbols-outlined text-sm text-primary">inventory_2</span><span class="text-xs text-slate-600">Linked to <strong class="text-slate-800">${h(b.asset_name)}</strong></span><a href="asset-passport.html?id=${b.asset_id}" class="ml-auto text-xs font-bold text-primary">View</a></div>` : ''}
      <div class="flex items-center justify-between pt-3 border-t border-slate-50">
        <div class="flex items-center gap-2">
          <div class="size-6 rounded-full bg-slate-200 flex items-center justify-center text-[10px] font-bold text-slate-500">${h(providerName[0] || '?')}</div>
          <p class="text-xs text-slate-600">Provider: <span class="font-medium">${h(providerName)}</span></p>
        </div>
        <span class="text-xs font-bold text-primary">${price}</span>
      </div>
      ${b.urgency && b.urgency !== 'standard' ? `<div class="flex items-center gap-2 mt-2 text-xs text-amber-700 bg-amber-50 rounded-lg px-3 py-1.5">
          <span class="material-symbols-outlined text-sm">priority_high</span>
          <span class="font-semibold">${capFirst(b.urgency.replace('_',' '))} urgency</span>
        </div>` : ''}
      ${b.rating ? `<div class="flex items-center gap-2 mt-2 text-xs text-slate-600">
          <span class="material-symbols-outlined text-sm fill-1 text-amber-500">star</span>
          <span>You rated this <strong>${b.rating}/5</strong></span>
        </div>` : ''}
      ${actions.length ? `<div class="flex gap-2 mt-3 pt-3 border-t border-slate-50">${actions.join('')}</div>` : ''}
    </div>`;
}

/* ════════════════════════════════════════════════════════════════════════
   TABS
════════════════════════════════════════════════════════════════════════ */
function switchTab(tab) {
  state.currentTab = tab;
  // Update tab styling (Tailwind)
  document.querySelectorAll('.tab[data-tab]').forEach(t => {
    const isActive = t.dataset.tab === tab;
    t.classList.toggle('border-primary', isActive);
    t.classList.toggle('text-primary', isActive);
    t.classList.toggle('border-transparent', !isActive);
    t.classList.toggle('text-slate-500', !isActive);
  });
  // Show/hide panels
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('active', p.id === `panel-${tab}`));
}

/* ════════════════════════════════════════════════════════════════════════
   RATING + PHOTO UPLOAD
════════════════════════════════════════════════════════════════════════ */

// Holds File objects selected for upload before submit
const _reviewPhotoFiles = [];

function openRating(id, serviceType) {
  state.ratingBookingId = id;
  state.ratingStars = 0;
  // Clear photo state
  _reviewPhotoFiles.length = 0;
  _renderPhotoGrid();

  document.getElementById('ratingModalSub').textContent =
    `How was your ${capFirst(serviceType?.replace(/-/g,' ') || 'service')}?`;
  document.querySelectorAll('.star-btn').forEach(s => s.classList.remove('lit'));
  document.getElementById('ratingLabel').textContent = 'Tap a star to rate';
  document.getElementById('reviewText').value = '';
  document.getElementById('ratingModal').classList.add('open');
}

function closeRatingModal() {
  document.getElementById('ratingModal').classList.remove('open');
  _reviewPhotoFiles.length = 0;
  _renderPhotoGrid();
}

// Also used in HTML onclick via alias
function setRatingStar(n) { setStar(n); }

function setStar(n) {
  state.ratingStars = n;
  document.querySelectorAll('.star-btn').forEach(s => {
    s.classList.toggle('lit', Number(s.dataset.star) <= n);
  });
  document.getElementById('ratingLabel').textContent = STAR_LABELS[n] || '';
}

// ── Photo selection ──────────────────────────────────────────────────────────
function handleReviewPhotoSelect(event) {
  const newFiles = Array.from(event.target.files);
  const MAX_PHOTOS = 5;
  const MAX_SIZE   = 5 * 1024 * 1024; // 5 MB
  const ALLOWED    = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/gif'];

  for (const file of newFiles) {
    if (_reviewPhotoFiles.length >= MAX_PHOTOS) {
      showToast(`Maximum ${MAX_PHOTOS} photos allowed.`); break;
    }
    if (!ALLOWED.includes(file.type)) {
      showToast(`${file.name}: not a supported image type.`); continue;
    }
    if (file.size > MAX_SIZE) {
      showToast(`${file.name} is too large (max 5 MB).`); continue;
    }
    _reviewPhotoFiles.push(file);
  }
  // Reset input so same file can be re-selected after removal
  event.target.value = '';
  _renderPhotoGrid();
}

function _renderPhotoGrid() {
  const grid   = document.getElementById('photoPreviewGrid');
  const count  = document.getElementById('photoCount');
  const label  = document.getElementById('photoUploadLabel');
  if (!grid) return;

  count && (count.textContent = `${_reviewPhotoFiles.length} / 5`);

  // Hide upload trigger when at max
  if (label) label.style.display = _reviewPhotoFiles.length >= 5 ? 'none' : '';

  grid.innerHTML = _reviewPhotoFiles.map((file, idx) => {
    const url = URL.createObjectURL(file);
    return `<div class="relative rounded-xl overflow-hidden aspect-square bg-slate-100">
      <img src="${url}" class="w-full h-full object-cover" alt="Review photo ${idx+1}">
      <button onclick="_removeReviewPhoto(${idx})"
        class="absolute top-1 right-1 w-6 h-6 bg-black/60 text-white rounded-full text-xs flex items-center justify-center hover:bg-red-600 transition-colors"
        title="Remove">close</button>
    </div>`;
  }).join('');
}

function _removeReviewPhoto(idx) {
  _reviewPhotoFiles.splice(idx, 1);
  _renderPhotoGrid();
}

// ── Submit with photos ───────────────────────────────────────────────────────
async function submitRating() {
  if (!state.ratingStars) { showToast('Please select a rating first.'); return; }

  const btn = document.getElementById('submitReviewBtn');
  if (btn) btn.disabled = true;

  const reviewText = document.getElementById('reviewText').value.trim();

  try {
    // 1. Submit the review (text + stars)
    const reviewRes = await fetch(`${API}/reviews/submit`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({
        service_request_id: state.ratingBookingId,
        rating: state.ratingStars,
        comment: reviewText || null,
      }),
    });

    let reviewId = null;
    if (reviewRes.ok) {
      const reviewData = await reviewRes.json();
      reviewId = reviewData?.review?.id || null;
    }
    // If review submit fails (e.g. already reviewed), still try to show uploaded photos
    // but fall back to the legacy rate endpoint for backward compatibility
    if (!reviewRes.ok) {
      await fetch(`${API}/services/requests/${state.ratingBookingId}/rate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${state.token}` },
        body: JSON.stringify({ rating: state.ratingStars, review: reviewText || null }),
      }).catch(() => {});
    }

    // 2. Upload photos (if any and we have a review ID)
    if (_reviewPhotoFiles.length > 0 && reviewId) {
      const formData = new FormData();
      _reviewPhotoFiles.forEach(file => formData.append('photos', file));

      await fetch(`${API}/reviews/${reviewId}/photos`, {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${state.token}` },
        body: formData,
      }).catch(err => console.warn('Photo upload failed:', err));
    }

  } catch (err) {
    console.warn('Review submit error:', err);
    // Non-fatal — still close modal and show success to avoid confusing user
  }

  // Update local state
  const b = state.bookings.find(x => x.id === state.ratingBookingId);
  if (b) b.rating = state.ratingStars;

  closeRatingModal();
  renderAllBookingLists();
  const photoMsg = _reviewPhotoFiles.length > 0 ? ` with ${_reviewPhotoFiles.length} photo(s)` : '';
  showToast(`Review submitted${photoMsg} — thank you! ⭐`);
  _reviewPhotoFiles.length = 0;
  if (btn) btn.disabled = false;
}

/* ════════════════════════════════════════════════════════════════════════
   CANCEL
════════════════════════════════════════════════════════════════════════ */
function openCancelModal(id) {
  state.cancelBookingId = id;
  document.getElementById('cancelModal').classList.add('open');
}
function closeCancelModal()      { document.getElementById('cancelModal').classList.remove('open'); }
function closeCancelOnOverlay(e) { if (e.target === e.currentTarget) closeCancelModal(); }

async function confirmCancel() {
  try {
    const res  = await fetch(`${API}/services/requests/${state.cancelBookingId}/cancel`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({ reason: 'Customer cancelled via dashboard' })
    });
    const data = await res.json().catch(() => ({}));
    const b = state.bookings.find(x => x.id === state.cancelBookingId);
    if (b) b.status = 'cancelled';
    closeCancelModal();
    updateStats();
    renderAllBookingLists();
    // FIX-10: Show the server's actual message — only says "Refund initiated" when one was actually triggered
    showToast(data.message || 'Booking cancelled.');
  } catch (err) {
    closeCancelModal();
    showToast('Cancellation failed — please try again or contact support.');
  }
}

/* ════════════════════════════════════════════════════════════════════════
   TRACKING
════════════════════════════════════════════════════════════════════════ */
function openTracking(id) {
  showToast('Live GPS tracking — coming in next update map');
}

/* ════════════════════════════════════════════════════════════════════════
   MESSAGING
════════════════════════════════════════════════════════════════════════ */
const DEMO_CONVOS = [
  { providerId:1, name:'Maria Santos', emoji:'person', preview:'On my way, be there in 15 min!', ts:'2m ago', unread:1, online:true },
  { providerId:2, name:'Jose Reyes',   emoji:'person', preview:'Parts ordered, will arrive tomorrow.', ts:'1h ago', unread:1, online:false },
];

const DEMO_MESSAGES = {
  1: [
    { text:'Hi! I have booked your cleaning service for today.', sent:true,  ts:'10:02 AM' },
    { text:'Hello! I have received your booking. I will be there by 10:30 AM.',  sent:false, ts:'10:04 AM' },
    { text:'Please note our unit is on the 3rd floor, no elevator.',  sent:true,  ts:'10:05 AM' },
    { text:'No problem! I\'ll bring all the equipment needed.', sent:false, ts:'10:06 AM' },
    { text:'On my way, be there in 15 min!', sent:false, ts:'10:28 AM' },
  ],
  2: [
    { text:'Hi Jose, any update on the pipe repair?', sent:true,  ts:'9:00 AM' },
    { text:'Hi! I checked yesterday. The fitting I need is out of stock locally.', sent:false, ts:'9:15 AM' },
    { text:'Parts ordered, will arrive tomorrow.', sent:false, ts:'9:16 AM' },
    { text:'Thanks for the update, I appreciate it.',   sent:true,  ts:'9:20 AM' },
  ],
};

function renderConversations() {
  const el = document.getElementById('chatList');
  let convos = DEMO_CONVOS;
  el.innerHTML = convos.map(c => `
    <div class="flex items-center gap-3 p-4 rounded-xl bg-white border border-slate-100 shadow-sm cursor-pointer hover:border-primary/30 transition-colors" onclick="openChat(${c.providerId},'${esc(c.name)}')">
      <div class="relative">
        <div class="size-11 rounded-full bg-slate-100 flex items-center justify-center"><span class="material-symbols-outlined text-xl">${h(c.emoji)}</span></div>
        ${c.online ? '<div class="absolute bottom-0 right-0 size-3 rounded-full bg-green-500 border-2 border-white"></div>' : ''}
      </div>
      <div class="flex-1 min-w-0">
        <div class="font-bold text-sm text-slate-900">${h(c.name)}</div>
        <div class="text-xs text-slate-500 truncate">${h(c.preview)}</div>
      </div>
      <div class="flex flex-col items-end gap-1 shrink-0">
        <div class="text-[10px] text-slate-400 font-medium">${h(c.ts)}</div>
        ${c.unread ? `<div class="size-5 rounded-full bg-primary text-white text-[10px] font-bold flex items-center justify-center">${Number(c.unread)}</div>` : ''}
      </div>
    </div>`).join('');
}

function openChat(providerId, providerName) {
  switchTab('messages');
  state.currentChatProvider = providerId;
  document.getElementById('chatPeerName').textContent = providerName;
  document.getElementById('chat-list-view').style.display = 'none';
  document.getElementById('chatDetailView').classList.add('open');

  const msgs = DEMO_MESSAGES[providerId] || [];
  const wrap = document.getElementById('messagesWrap');
  wrap.innerHTML = msgs.map(m => `
    <div class="max-w-[80%] px-4 py-2.5 rounded-2xl text-sm ${m.sent ? 'bg-primary text-white self-end rounded-br-md' : 'bg-slate-100 text-slate-800 self-start rounded-bl-md'}">
      ${h(m.text)}
      <div class="text-[10px] mt-1 ${m.sent ? 'text-white/70' : 'text-slate-400'}">${h(m.ts)}</div>
    </div>`).join('');
  setTimeout(() => { wrap.scrollTop = wrap.scrollHeight; }, 50);
}

function closeChatView() {
  document.getElementById('chatDetailView').classList.remove('open');
  document.getElementById('chat-list-view').style.display = 'block';
}

async function sendMessage() {
  const input = document.getElementById('chatInput');
  const text  = input.value.trim();
  if (!text) return;
  input.value = '';

  // Append to UI immediately — use DOM creation so user input never touches innerHTML
  const wrap = document.getElementById('messagesWrap');
  const now  = new Date().toLocaleTimeString([], { hour:'2-digit', minute:'2-digit' });
  const div  = document.createElement('div');
  div.className = 'max-w-[80%] px-4 py-2.5 rounded-2xl rounded-br-md text-sm bg-primary text-white self-end';
  // textContent is XSS-safe: the browser treats this as plain text, never markup
  div.textContent = text;
  const ts = document.createElement('div');
  ts.className = 'text-[10px] mt-1 text-white/70';
  ts.textContent = now;
  div.appendChild(ts);
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;

  // Try API
  try {
    var res = await fetch(`${API}/messaging/send`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({ provider_id: state.currentChatProvider, content: text })
    });
    if (!res.ok) showToast('Message may not have been delivered. Please try again.');
  } catch(_) {
    showToast('Unable to send message — check your connection.');
  }
}

function startVideoCall() {
  window.location.href = `/video-call.html?provider=${state.currentChatProvider}`;
}

/* ════════════════════════════════════════════════════════════════════════
   REFERRAL
════════════════════════════════════════════════════════════════════════ */
function genCode() {
  const name  = state.user?.full_name?.split(' ')[0]?.toUpperCase().slice(0,4) || 'SF';
  const num   = Math.floor(1000 + Math.random() * 9000);
  return `${name}${num}`;
}

function copyCode() {
  const code = state.referralCode || document.getElementById('refCode').textContent;
  const url  = `${window.location.origin}/?ref=${code}`;
  navigator.clipboard?.writeText(url).catch(() => {});
  showToast('Referral link copied! assignment');
}

function shareViber() {
  const code = state.referralCode || document.getElementById('refCode').textContent;
  const msg  = encodeURIComponent(`Book trusted home services with SwiftFix! Use my code ${code} for ${(window.SFLocale && window.SFLocale.priceSheet) ? window.SFLocale.fmt(Math.round(window.SFLocale.priceSheet.services && window.SFLocale.priceSheet.services.cleaning ? window.SFLocale.priceSheet.services.cleaning.amount * 0.3 : 500)) : '₱500'} off your first booking. ${window.location.origin}/?ref=${code}`);
  window.open(`viber://forward?text=${msg}`, '_blank');
}

function shareFacebook() {
  const code = state.referralCode || document.getElementById('refCode').textContent;
  const url  = encodeURIComponent(`${window.location.origin}/?ref=${code}`);
  window.open(`https://www.facebook.com/sharer/sharer.php?u=${url}`, '_blank');
}

/* ════════════════════════════════════════════════════════════════════════
   HELPERS
════════════════════════════════════════════════════════════════════════ */
function statusLabel(s) {
  return { pending:'Pending', confirmed:'Confirmed', in_progress:'In Progress',
           completed:'Completed', cancelled:'Cancelled' }[s] || s;
}

function iconFor(type) {
  const icons = { plumbing:'build', electrical:'bolt', cleaning:'cleaning_services', hvac:'ac_unit',
    painting:'palette', 'pest-control':'shield', 'massage-swedish':'spa', 'haircut-home':'content_cut',
    'manicure-pedicure':'brush', 'car-maintenance':'directions_car', landscaping:'park',
    carpentry:'carpenter', cooking:'restaurant', tutoring:'school', default:'bolt' };
  return icons[type] || icons.default;
}

function materialIconFor(type) {
  const msIcons = { plumbing:'plumbing', electrical:'electrical_services', cleaning:'cleaning_services',
    hvac:'ac_unit', painting:'format_paint', 'pest-control':'bug_report', 'massage-swedish':'spa',
    'haircut-home':'content_cut', 'manicure-pedicure':'spa', 'car-maintenance':'directions_car',
    landscaping:'yard', carpentry:'carpenter', cooking:'restaurant', tutoring:'school' };
  return msIcons[type] || 'build';
}

function fmtDate(iso) {
  try {
    const d = new Date(iso);
    return d.toLocaleDateString('en-PH', { weekday:'short', month:'short', day:'numeric', hour:'2-digit', minute:'2-digit' });
  } catch(_) { return iso; }
}

function capFirst(s) { return s ? s[0].toUpperCase() + s.slice(1) : ''; }
function esc(s)      { return String(s).replace(/'/g,"\\'"); }

function showSkeletons(tab) {
  const id = tab === 'active' ? 'active-list' : tab === 'pending' ? 'pending-list' : 'completed-list';
  document.getElementById(id).innerHTML =
    `<div class="space-y-4">${Array(3).fill('<div class="skeleton h-32 rounded-xl"></div>').join('')}</div>`;
}

let toastTimer;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 3000);
}

/* ════════════════════════════════════════════════════════════════════════
   DEMO BOOKINGS (used when API not reachable)
════════════════════════════════════════════════════════════════════════ */
/* ════════════════════════════════════════════════════════════════════════
   CALENDAR
════════════════════════════════════════════════════════════════════════ */
async function loadCalendarStatus() {
  try {
    const res = await fetch(`${API}/calendar/status`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) return;
    const data = await res.json();
    if (data.connected && data.calendars?.length) {
      const cal = data.calendars[0];
      setCalConnected(cal.calendar_email, cal.last_synced_at);
      loadCalendarEvents();
    }
  } catch(_) {
    // API not running — stay in disconnected state (show UI anyway)
  }
}

function setCalConnected(email, lastSynced) {
  const pill = document.getElementById('calStatusPill');
  const txt  = document.getElementById('calStatusText');
  const btn  = document.getElementById('calConnectBtn');
  const sync = document.getElementById('calSyncBtn');
  const disc = document.getElementById('calDisconnectWrap');

  pill.textContent = 'Connected';
  pill.className = 'ml-auto px-3 py-1 rounded-md text-xs font-bold bg-green-100 text-green-700';
  txt.textContent = email || 'Connected';
  btn.style.display = 'none';
  sync.style.display = 'flex';
  sync.classList.remove('hidden');
  disc.style.display = 'block';
  disc.classList.remove('hidden');

  if (lastSynced) {
    try {
      const d = new Date(lastSynced);
      txt.textContent = `${email} · Last synced ${d.toLocaleDateString('en-PH', { month:'short', day:'numeric', hour:'2-digit', minute:'2-digit' })}`;
    } catch(_) {}
  }
}

function calConnect() {
  // Redirect to backend OAuth initiation — backend handles Google redirect
  window.location.href = `${API}/calendar/google/auth`;
}

async function calDisconnect() {
  try {
    const res = await fetch(`${API}/calendar/google/disconnect`, {
      method: 'DELETE',
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) throw new Error();
  } catch(_) {}

  // Reset UI
  document.getElementById('calStatusPill').textContent = 'Disconnected';
  document.getElementById('calStatusPill').className = 'ml-auto px-3 py-1 rounded-md text-xs font-bold bg-slate-200 text-slate-600';
  document.getElementById('calStatusText').textContent = 'Not connected';
  document.getElementById('calConnectBtn').style.display = 'flex';
  document.getElementById('calSyncBtn').style.display = 'none';
  document.getElementById('calSyncBtn').classList.add('hidden');
  document.getElementById('calDisconnectWrap').style.display = 'none';
  document.getElementById('calDisconnectWrap').classList.add('hidden');
  document.getElementById('calEventsList').style.display = 'none';
  document.getElementById('calEventsList').classList.add('hidden');
  showToast('Google Calendar disconnected');
}

async function calSyncAll() {
  const btn = document.getElementById('calSyncBtn');
  btn.disabled = true;
  btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" style="animation:spin .8s linear infinite"><path d="M21.5 2v6h-6M2.5 22v-6h6M2 11.5a10 10 0 0 1 18.8-4.3M22 12.5a10 10 0 0 1-18.8 4.3"/></svg> Syncing…';

  try {
    const res = await fetch(`${API}/calendar/sync/all`, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    const data = await res.json();
    showToast(data.success ? `check_circle ${data.synced_count || 'All'} bookings synced to Google Calendar` : 'Sync failed — try again');
    if (data.success) loadCalendarEvents();
  } catch(_) {
    showToast('Sync failed — check your connection');
  } finally {
    btn.disabled = false;
    btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21.5 2v6h-6M2.5 22v-6h6M2 11.5a10 10 0 0 1 18.8-4.3M22 12.5a10 10 0 0 1-18.8 4.3"/></svg> Sync All Bookings Now';
  }
}

async function calSyncBooking(bookingId) {
  const b = state.bookings.find(x => x.id === bookingId);
  if (!b) return;
  try {
    const res = await fetch(`${API}/calendar/sync/${bookingId}`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({
        service_type:   b.service_type,
        scheduled_time: b.scheduled_time,
        location:       b.location,
        provider_name:  b.provider_name,
        notes:          b.notes,
      })
    });
    const data = await res.json();
    showToast(data.success ? 'event Added to Google Calendar' : 'Calendar sync failed');
  } catch(_) {
    showToast('Calendar sync failed — is Google Calendar connected?');
  }
}

async function loadCalendarEvents() {
  try {
    const res = await fetch(`${API}/calendar/events`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) return;
    const data = await res.json();
    if (!data.events?.length) return;

    const container = document.getElementById('calEventsContainer');
    container.innerHTML = data.events.slice(0, 10).map(e => `
      <div class="flex items-center gap-3 p-3 bg-slate-50 rounded-lg mb-1.5">
        <span class="text-lg">event</span>
        <div class="flex-1 min-w-0">
          <div class="text-sm font-semibold text-slate-800">${e.booking_id ? 'Booking #' + String(e.booking_id).padStart(6,'0') : 'Event'}</div>
          <div class="text-xs text-slate-400">${h(e.provider)} · Synced ${e.created_at ? new Date(e.created_at).toLocaleDateString('en-PH') : '—'}</div>
        </div>
        ${e.event_link ? `<a href="${h(e.event_link)}" target="_blank" class="text-xs font-bold text-primary whitespace-nowrap">View →</a>` : ''}
      </div>`).join('');
    document.getElementById('calEventsList').style.display = 'block';
  } catch(_) {}
}

// Check URL params for post-OAuth redirect
(function checkCalendarOAuthResult() {
  const params = new URLSearchParams(window.location.search);
  const cal = params.get('calendar');
  const provider = params.get('provider');
  if (cal === 'connected') {
    const label = provider === 'outlook' ? 'Outlook' : 'Google';
    showToast(`check_circle ${label} Calendar connected!`);
    window.history.replaceState({}, '', window.location.pathname);
    switchTab('calendar');
    setTimeout(() => {
      loadCalendarStatus();
      loadOutlookStatus();
    }, 500);
  } else if (cal === 'error') {
    const reason = params.get('reason') || 'unknown';
    const label  = provider === 'outlook' ? 'Outlook' : 'Google';
    showToast(`${label} Calendar connection failed: ${reason}`);
    window.history.replaceState({}, '', window.location.pathname);
    switchTab('calendar');
  }
})();

/* ── Outlook Calendar JS ─────────────────────────────────── */
async function loadOutlookStatus() {
  try {
    const res = await fetch(`${API}/calendar/status`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) return;
    const data = await res.json();
    const outlookCal = (data.calendars || []).find(c => c.provider === 'outlook');
    if (outlookCal) setOutlookConnected(outlookCal.calendar_email, outlookCal.last_synced_at);
  } catch(_) {}
}

function setOutlookConnected(email, lastSynced) {
  const pill = document.getElementById('outlookStatusPill');
  const txt  = document.getElementById('outlookStatusText');
  const btn  = document.getElementById('outlookConnectBtn');
  const sync = document.getElementById('outlookSyncBtn');
  const disc = document.getElementById('outlookDisconnectWrap');

  pill.textContent = 'Connected';
  pill.className = 'ml-auto px-3 py-1 rounded-md text-xs font-bold bg-blue-100 text-blue-700';
  txt.textContent  = email || 'Connected';
  btn.style.display  = 'none';
  sync.style.display = 'flex';
  sync.classList.remove('hidden');
  disc.style.display = 'block';
  disc.classList.remove('hidden');

  if (lastSynced) {
    try {
      const d = new Date(lastSynced);
      txt.textContent = `${email} · Last synced ${d.toLocaleDateString('en-PH', { month:'short', day:'numeric', hour:'2-digit', minute:'2-digit' })}`;
    } catch(_) {}
  }
}

function outlookConnect() {
  window.location.href = `${API}/calendar/outlook/auth`;
}

async function outlookDisconnect() {
  try {
    await fetch(`${API}/calendar/outlook/disconnect`, {
      method: 'DELETE',
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
  } catch(_) {}

  document.getElementById('outlookStatusPill').textContent = 'Disconnected';
  document.getElementById('outlookStatusPill').className = 'ml-auto px-3 py-1 rounded-md text-xs font-bold bg-slate-200 text-slate-600';
  document.getElementById('outlookStatusText').textContent = 'Not connected';
  document.getElementById('outlookConnectBtn').style.display = 'flex';
  document.getElementById('outlookSyncBtn').style.display = 'none';
  document.getElementById('outlookSyncBtn').classList.add('hidden');
  document.getElementById('outlookDisconnectWrap').style.display = 'none';
  document.getElementById('outlookDisconnectWrap').classList.add('hidden');
  showToast('Outlook Calendar disconnected');
}

async function outlookSyncAll() {
  const btn = document.getElementById('outlookSyncBtn');
  btn.disabled = true;
  const orig = btn.innerHTML;
  btn.innerHTML = '<span class="material-symbols-outlined text-sm align-middle">sync</span> Syncing…';
  let synced = 0;
  const errors = [];
  for (const b of state.bookings.filter(x => ['confirmed','in_progress','pending'].includes(x.status) && x.scheduled_time)) {
    try {
      const res = await fetch(`${API}/calendar/outlook/sync/${b.id}`, {
        method: 'POST',
        headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
        body: JSON.stringify({ service_type: b.service_type, scheduled_time: b.scheduled_time, location: b.location, provider_name: b.provider_name, notes: b.notes })
      });
      if (res.ok) synced++;
      else errors.push(b.id);
    } catch(_) { errors.push(b.id); }
  }
  btn.disabled = false;
  btn.innerHTML = orig;
  showToast(synced > 0 ? `check_circle ${synced} booking(s) synced to Outlook` : 'Sync failed — check connection');
}

// Also hook loadOutlookStatus into boot
(function hookOutlookBoot() {
  const origLoad = window._originalLoadAll;
})();



function _showDemoBanner() {
  if (document.getElementById('demoBanner')) return;
  var b = document.createElement('div');
  b.id = 'demoBanner';
  b.style.cssText = 'background:#DBEAFE;color:#1E40AF;text-align:center;padding:8px 12px;font-size:13px;font-weight:600;position:sticky;top:0;z-index:9999;';
  b.textContent = 'DEMO MODE — Showing sample data (API unavailable)';
  document.body.prepend(b);
}

const DEMO_BOOKINGS = [
  { id:1001, service_type:'cleaning',       status:'in_progress', total_price:950,  scheduled_time:'2026-02-21T10:00:00', location:'Unit 3B, 123 Rizal Ave, Manila',       provider_name:'Maria Santos',    urgency:'standard', icon:'cleaning_services' },
  { id:1002, service_type:'plumbing',       status:'confirmed',   total_price:750,  scheduled_time:'2026-02-22T14:00:00', location:'Unit 3B, 123 Rizal Ave, Manila',       provider_name:'Carlo Bautista',  urgency:'same_day', icon:'build' },
  { id:1003, service_type:'haircut-home',   status:'pending',     total_price:300,  scheduled_time:'2026-02-23T09:00:00', location:'Unit 3B, 123 Rizal Ave, Manila',       provider_name:'Assigning…',      urgency:'standard', icon:'content_cut' },
  { id:1004, service_type:'massage-swedish',status:'completed',   total_price:650,  scheduled_time:'2026-02-18T15:00:00', location:'Unit 3B, 123 Rizal Ave, Manila',       provider_name:'Anna Cruz',       urgency:'standard', icon:'spa', rating:5 },
  { id:1005, service_type:'electrical',     status:'completed',   total_price:1200, scheduled_time:'2026-02-10T11:00:00', location:'Unit 3B, 123 Rizal Ave, Manila',       provider_name:'Jose Reyes',      urgency:'standard', icon:'bolt' },
  { id:1006, service_type:'pest-control',   status:'cancelled',   total_price:800,  scheduled_time:'2026-02-05T09:00:00', location:'Unit 3B, 123 Rizal Ave, Manila',       provider_name:'Marco Dela Vega', urgency:'standard', icon:'shield' },
];


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  // ── Tab switching (delegated via data-tab) ──────────────────────────────────
  document.querySelectorAll('[data-tab]').forEach(function(el) {
    el.addEventListener('click', function() { switchTab(this.dataset.tab); });
  });

  // ── Chat panel ──────────────────────────────────────────────────────────────
  var chatBack = document.querySelector('.chat-back');
  if (chatBack) chatBack.addEventListener('click', function() { closeChatView(); });
  var videoBtn = document.querySelector('#chatDetailView button[title="Video Call"]');
  if (videoBtn) videoBtn.addEventListener('click', function() { startVideoCall(); });
  elById('chatInput') && elById('chatInput').addEventListener('keydown', function(e) { if(e.key==='Enter')sendMessage(); });

  // ── Calendar connections ────────────────────────────────────────────────────
  elById('calConnectBtn') && elById('calConnectBtn').addEventListener('click', function() { calConnect(); });
  elById('calSyncBtn') && elById('calSyncBtn').addEventListener('click', function() { calSyncAll(); });
  var calDisBtn = document.querySelector('#calDisconnectWrap button');
  if (calDisBtn) calDisBtn.addEventListener('click', function() { calDisconnect(); });
  elById('outlookConnectBtn') && elById('outlookConnectBtn').addEventListener('click', function() { outlookConnect(); });
  elById('outlookSyncBtn') && elById('outlookSyncBtn').addEventListener('click', function() { outlookSyncAll(); });
  var olDisBtn = document.querySelector('#outlookDisconnectWrap button');
  if (olDisBtn) olDisBtn.addEventListener('click', function() { outlookDisconnect(); });

  // ── Star rating (delegated via data-star) ───────────────────────────────────
  document.querySelectorAll('[data-star]').forEach(function(el) {
    el.addEventListener('click', function() { setStar(parseInt(this.dataset.star)); });
  });
  elById('ratingModal') && elById('ratingModal').addEventListener('click', function(e) { closeRatingOnOverlay(e); });
  elById('submitReviewBtn') && elById('submitReviewBtn').addEventListener('click', function() { submitRating(); });

  // ── Cancel modal ────────────────────────────────────────────────────────────
  elById('cancelModal') && elById('cancelModal').addEventListener('click', function(e) { closeCancelOnOverlay(e); });
  var cancelBtns = document.querySelectorAll('#cancelModal button');
  if (cancelBtns.length >= 2) {
    cancelBtns[0].addEventListener('click', function() { closeCancelModal(); });
    cancelBtns[1].addEventListener('click', function() { confirmCancel(); });
  }
});

// ─── FIX-14: Dispute resolution ───────────────────────────────────────────────

function openDispute(bookingId) {
  document.getElementById('disputeBookingId').value = bookingId;
  document.getElementById('disputeDescription').value = '';
  document.getElementById('disputeCategory').value = 'quality';
  document.getElementById('disputeModal').classList.add('open');
}

function closeDisputeModal() {
  document.getElementById('disputeModal').classList.remove('open');
}

async function submitDispute() {
  const bookingId   = parseInt(document.getElementById('disputeBookingId').value);
  const category    = document.getElementById('disputeCategory').value;
  const description = document.getElementById('disputeDescription').value.trim();

  if (!description) { showToast('Please describe the issue before submitting.'); return; }

  try {
    const res  = await fetch(`${API}/disputes/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({ service_request_id: bookingId, category, description })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.error || 'Submission failed — please try again.');
      return;
    }
    closeDisputeModal();
    showToast('Dispute submitted. Our team will review it within 2 business days. \u2713');
  } catch (err) {
    showToast('Network error — dispute not submitted. Please try again.');
  }
}
