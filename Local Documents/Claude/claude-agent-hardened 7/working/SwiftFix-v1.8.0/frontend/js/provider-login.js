/* SwiftFix — provider-login.js  (H1: extracted from provider-login.html) */

function handleLogin(e) {
  e.preventDefault();
  const form = e.target;
  const email = form.querySelector('input[type="email"]')?.value || '';
  const pass  = form.querySelector('input[type="password"]')?.value || '';
  const btn   = form.querySelector('button[type="submit"]');

  if (!email || !pass) { showToast('Please fill in all fields'); return; }

  // Disable button and show loading state
  if (btn) { btn.disabled = true; btn.dataset.origText = btn.textContent; btn.textContent = 'Signing in…'; btn.style.opacity = '0.7'; }

  fetch('/api/providers/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password: pass }),
  })
    .then(r => r.json())
    .then(data => {
      if (data.token || data.access_token) {
        const token = data.token || data.access_token;
        sessionStorage.setItem('sf_provider_token', token);
        localStorage.setItem('sf_provider_token', token);
        showToast('Login successful!', 'success');
        setTimeout(() => { window.location.href = '/provider-dashboard.html'; }, 900);
      } else {
        showToast(data.error || 'Invalid email or password');
        if (btn) { btn.disabled = false; btn.textContent = btn.dataset.origText || 'Sign In'; btn.style.opacity = ''; }
      }
    })
    .catch(() => {
      showToast('Unable to connect. Please check your internet and try again.');
      if (btn) { btn.disabled = false; btn.textContent = btn.dataset.origText || 'Sign In'; btn.style.opacity = ''; }
    });
}

function showToast(msg, type) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = msg;
  toast.className = 'toast show' + (type ? ' ' + type : '');
  setTimeout(() => toast.classList.remove('show'), 2500);
}


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  elById('login-form') && elById('login-form').addEventListener('submit', function(e) { handleLogin(e); });
  elById('forgotLink') && elById('forgotLink').addEventListener('click', function(e) {
    e.preventDefault();
    var emailInput = document.querySelector('input[type="email"]');
    var email = emailInput ? emailInput.value.trim() : '';
    if (!email) { showToast('Enter your email address first'); return; }
    fetch('/api/auth/forgot-password', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: email })
    })
      .then(function(r) { return r.json(); })
      .then(function() { showToast('If that email exists, a reset link has been sent.', 'success'); })
      .catch(function() { showToast('Unable to send reset link. Try again later.'); });
  });
  elById('googleLoginBtn') && elById('googleLoginBtn').addEventListener('click', function() { showToast('Google login coming soon'); });
  elById('fbLoginBtn') && elById('fbLoginBtn').addEventListener('click', function() { showToast('Facebook login coming soon'); });
});
