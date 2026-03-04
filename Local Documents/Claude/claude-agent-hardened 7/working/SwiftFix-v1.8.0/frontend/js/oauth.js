/**
 * SwiftFix v25.9.1 — Social OAuth Login
 * Handles Google, Facebook, and Apple sign-in flows.
 * Loaded by index.html and provider-login.html.
 */
(function () {
  'use strict';

  const SOCIAL_API = '/api/auth/social';
  let gGoogleClientId = '', gFacebookAppId = '', gFBInitialized = false;

  // ── Bootstrap ───────────────────────────────────────────────────────────────
  async function loadSocialConfig() {
    try {
      const r = await fetch(SOCIAL_API + '/config');
      if (!r.ok) return;
      const cfg = await r.json();

      gGoogleClientId = cfg.google?.client_id || '';
      gFacebookAppId  = cfg.facebook?.app_id   || '';

      // Hide buttons for unconfigured providers
      const hide = (sel) => document.querySelectorAll(sel).forEach(e => e.style.display = 'none');
      if (!cfg.google?.enabled)   hide('#googleLoginBtn');
      if (!cfg.facebook?.enabled) hide('#fbLoginBtn');
      if (!cfg.apple?.enabled)    hide('#appleLoginBtn');

      // Init Facebook SDK
      if (cfg.facebook?.enabled && gFacebookAppId) {
        window.fbAsyncInit = function () {
          FB.init({ appId: gFacebookAppId, cookie: true, xfbml: false, version: 'v18.0' });
          gFBInitialized = true;
        };
      }

      // Init Google GIS
      if (cfg.google?.enabled && gGoogleClientId) {
        const initGIS = () => {
          if (typeof google !== 'undefined' && google.accounts) {
            google.accounts.id.initialize({
              client_id:   gGoogleClientId,
              callback:    onGoogleCredential,
              auto_select: false,
            });
          }
        };
        if (document.readyState === 'complete') initGIS();
        else window.addEventListener('load', initGIS);
      }
    } catch (_) { /* non-fatal — social login just stays hidden */ }
  }

  // ── Shared helpers ──────────────────────────────────────────────────────────
  async function handleSocialToken(token, user) {
    if (!token) { showSocialError('No token returned from server'); return; }
    sessionStorage.setItem('sf_token', token);
    localStorage.setItem('sf_token', token);
    if (user) {
      sessionStorage.setItem('sf_user', JSON.stringify(user));
      localStorage.setItem('sf_user', JSON.stringify(user));
    }
    window.location.href = 'customer-dashboard.html';
  }

  function showSocialError(msg) {
    const t = document.getElementById('toast');
    if (t) {
      t.textContent = msg;
      t.classList.add('show');
      setTimeout(() => t.classList.remove('show'), 4500);
    } else alert(msg);
  }

  function setBtnLoading(id, on) {
    document.querySelectorAll('#' + id).forEach(btn => {
      btn.disabled = on;
      btn.style.opacity = on ? '0.6' : '1';
    });
  }

  async function postToBackend(provider, body) {
    let r;
    try {
      r = await fetch(`${SOCIAL_API}/${provider}`, {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify(body),
      });
    } catch (_) {
      throw new Error('Network error — check your connection');
    }
    const data = await r.json();
    if (r.ok) return data;
    throw new Error(data.error || `${provider} login failed`);
  }

  // ── Google Sign-In ──────────────────────────────────────────────────────────
  async function onGoogleCredential(response) {
    setBtnLoading('googleLoginBtn', true);
    try {
      const data = await postToBackend('google', { id_token: response.credential });
      await handleSocialToken(data.token, data.user);
    } catch (e) {
      showSocialError('Google login failed. Please try again.');
    } finally {
      setBtnLoading('googleLoginBtn', false);
    }
  }

  window.loginWithGoogle = async function () {
    setBtnLoading('googleLoginBtn', true);
    if (gGoogleClientId && typeof google !== 'undefined' && google.accounts) {
      google.accounts.id.prompt((notification) => {
        if (notification.isNotDisplayed() || notification.isSkippedMoment()) {
          setBtnLoading('googleLoginBtn', false);
          showSocialError('Google One Tap dismissed. Try again or use another method.');
        }
      });
    } else {
      // Demo / unconfigured
      try {
        const data = await postToBackend('google', { id_token: 'DEMO_GOOGLE_TOKEN' });
        await handleSocialToken(data.token, data.user);
      } catch (e) {
        showSocialError('Set GOOGLE_CLIENT_ID env var to enable Google login.');
      } finally {
        setBtnLoading('googleLoginBtn', false);
      }
    }
  };

  // ── Facebook Login ──────────────────────────────────────────────────────────
  window.loginWithFacebook = async function () {
    setBtnLoading('fbLoginBtn', true);
    if (gFBInitialized && typeof FB !== 'undefined') {
      FB.login(async (resp) => {
        if (resp.status === 'connected') {
          try {
            const data = await postToBackend('facebook', { access_token: resp.authResponse.accessToken });
            await handleSocialToken(data.token, data.user);
          } catch (e) {
            showSocialError('Facebook login failed. Please try again.');
          }
        } else {
          showSocialError('Facebook login was cancelled.');
        }
        setBtnLoading('fbLoginBtn', false);
      }, { scope: 'email,public_profile' });
    } else {
      showSocialError('Set FACEBOOK_APP_ID env var to enable Facebook login.');
      setBtnLoading('fbLoginBtn', false);
    }
  };

  // ── Apple Sign In ───────────────────────────────────────────────────────────
  window.loginWithApple = async function () {
    setBtnLoading('appleLoginBtn', true);
    if (typeof AppleID !== 'undefined') {
      try {
        const resp = await AppleID.auth.signIn();
        const data = await postToBackend('apple', {
          id_token:  resp.authorization.id_token,
          email:     resp.user?.email,
          full_name: resp.user?.name,
        });
        await handleSocialToken(data.token, data.user);
      } catch (e) {
        if (e.error !== 'popup_closed_by_user') {
          showSocialError('Apple Sign In failed. Please try again.');
        }
      } finally {
        setBtnLoading('appleLoginBtn', false);
      }
    } else {
      showSocialError('Set APPLE_CLIENT_ID env var to enable Apple Sign In.');
      setBtnLoading('appleLoginBtn', false);
    }
  };

  // ── Unlink provider (used in account settings) ──────────────────────────────
  window.unlinkSocialProvider = async function (provider) {
    const token = sessionStorage.getItem('sf_token') || localStorage.getItem('sf_token');
    if (!token) { showSocialError('Not authenticated'); return; }
    try {
      const r = await fetch(SOCIAL_API + '/unlink', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + token },
        body:    JSON.stringify({ provider }),
      });
      const data = await r.json();
      if (r.ok) showSocialError('check_circle ' + (data.message || provider + ' unlinked'));
      else      showSocialError(data.error || 'Unlink failed');
    } catch (e) { showSocialError('Failed to unlink provider. Please try again.'); }
  };

  // Boot
  document.addEventListener('DOMContentLoaded', loadSocialConfig);
})();
