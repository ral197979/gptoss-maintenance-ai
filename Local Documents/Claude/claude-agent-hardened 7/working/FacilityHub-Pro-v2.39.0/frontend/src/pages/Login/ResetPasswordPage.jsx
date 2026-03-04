import { useState, useEffect } from 'react';
import { Link, useSearchParams, useNavigate } from 'react-router-dom';
import { Building2, Lock, Eye, EyeOff, CheckCircle, AlertTriangle, RefreshCw, ArrowLeft, Shield } from 'lucide-react';
import api from '../../api/client';

// ── Password strength checker ─────────────────────────────────
const checkStrength = (pw) => {
  const checks = [
    { label: '8+ characters',      pass: pw.length >= 8 },
    { label: 'Uppercase letter',   pass: /[A-Z]/.test(pw) },
    { label: 'Number',             pass: /[0-9]/.test(pw) },
    { label: 'Special character',  pass: /[^A-Za-z0-9]/.test(pw) },
  ];
  const score = checks.filter(c => c.pass).length;
  const level = score <= 1 ? 'weak' : score === 2 ? 'fair' : score === 3 ? 'good' : 'strong';
  return { checks, score, level };
};

const STRENGTH_COLORS = {
  weak:   { bar: 'bg-red-500',    label: 'text-red-400',    text: 'Weak'   },
  fair:   { bar: 'bg-amber-500',  label: 'text-amber-400',  text: 'Fair'   },
  good:   { bar: 'bg-blue-500',   label: 'text-blue-400',   text: 'Good'   },
  strong: { bar: 'bg-emerald-500',label: 'text-emerald-400',text: 'Strong' },
};

export default function ResetPasswordPage() {
  useEffect(() => { document.title = 'Reset Password — FacilityHub Pro'; }, []);
  const [params]   = useSearchParams();
  const navigate   = useNavigate();
  const token      = params.get('token') || '';

  const [password,   setPassword]   = useState('');
  const [confirm,    setConfirm]    = useState('');
  const [showPw,     setShowPw]     = useState(false);
  const [showCf,     setShowCf]     = useState(false);
  const [status,     setStatus]     = useState('idle'); // idle | loading | success | error | invalid
  const [errorMsg,   setErrorMsg]   = useState('');
  const [fieldErrors, setFieldErrors] = useState([]);

  const strength = checkStrength(password);
  const mismatch = confirm.length > 0 && password !== confirm;
  const sc       = STRENGTH_COLORS[strength.level];

  // Validate token presence on mount
  useEffect(() => {
    if (!token || token.length !== 64) setStatus('invalid');
  }, [token]);

  const handleSubmit = async (e) => {
    e?.preventDefault();
    if (password !== confirm) return;
    if (strength.score < 2) return; // must pass at least 'fair'

    setStatus('loading');
    setErrorMsg('');
    setFieldErrors([]);

    try {
      await api.post('/auth/reset-password', { token, password });
      setStatus('success');
      setTimeout(() => navigate('/login', { state: { passwordReset: true } }), 3500);
    } catch (err) {
      const data = err.response?.data;
      if (data?.errors) {
        setFieldErrors(data.errors.map(e => e.msg));
        setStatus('error');
      } else {
        setErrorMsg(data?.error || 'Reset failed. The link may have expired.');
        setStatus('error');
      }
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 flex items-center justify-center p-4">
      <div className="w-full max-w-md">

        {/* Branding */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-3 mb-4">
            <div className="w-12 h-12 bg-blue-600 rounded-xl flex items-center justify-center">
              <Building2 className="w-7 h-7 text-white" />
            </div>
            <h1 className="text-3xl font-bold text-white">FacilityHub Pro</h1>
          </div>
          <p className="text-slate-400">Enterprise Facility Management Platform</p>
        </div>

        <div className="bg-slate-800 border border-slate-700 rounded-xl p-8">

          {/* ── Invalid token ── */}
          {status === 'invalid' && (
            <div className="text-center space-y-4">
              <div className="w-14 h-14 bg-red-500/10 border border-red-500/20 rounded-full flex items-center justify-center mx-auto">
                <AlertTriangle className="w-8 h-8 text-red-400" />
              </div>
              <div>
                <h2 className="text-lg font-bold text-white mb-1">Invalid reset link</h2>
                <p className="text-sm text-slate-400">
                  This link is missing or malformed. Reset links expire after 1 hour
                  and can only be used once.
                </p>
              </div>
              <Link to="/forgot-password"
                className="block w-full py-2.5 text-center bg-blue-600 hover:bg-blue-700 text-white rounded-lg font-medium transition-colors">
                Request a new link
              </Link>
              <Link to="/login" className="flex items-center justify-center gap-1.5 text-sm text-slate-400 hover:text-slate-300">
                <ArrowLeft className="w-4 h-4" /> Back to sign in
              </Link>
            </div>
          )}

          {/* ── Success ── */}
          {status === 'success' && (
            <div className="text-center space-y-4">
              <div className="w-14 h-14 bg-emerald-500/10 border border-emerald-500/20 rounded-full flex items-center justify-center mx-auto">
                <CheckCircle className="w-8 h-8 text-emerald-400" />
              </div>
              <div>
                <h2 className="text-lg font-bold text-white mb-1">Password updated!</h2>
                <p className="text-sm text-slate-400">
                  Your password has been changed and all other sessions have been signed out.
                  Redirecting you to sign in…
                </p>
              </div>
              <div className="flex justify-center">
                <RefreshCw className="w-5 h-5 text-slate-400 animate-spin" />
              </div>
            </div>
          )}

          {/* ── Form ── */}
          {(status === 'idle' || status === 'loading' || status === 'error') && (
            <form onSubmit={handleSubmit} className="space-y-5" noValidate>
              <div className="mb-2">
                <h2 className="text-xl font-bold text-white mb-1">Set new password</h2>
                <p className="text-sm text-slate-400">Choose a strong password for your account.</p>
              </div>

              {/* New password */}
              <div>
                <label htmlFor="pw" className="block text-sm font-medium text-slate-300 mb-1.5">
                  New password
                </label>
                <div className="relative">
                  <Lock className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
                  <input
                    id="pw" type={showPw ? 'text' : 'password'}
                    value={password}
                    onChange={e => setPassword(e.target.value)}
                    placeholder="At least 8 characters"
                    autoComplete="new-password"
                    disabled={status === 'loading'}
                    className="w-full pl-10 pr-10 py-2.5 bg-white/5 border border-white/10 rounded-lg text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
                  />
                  <button type="button" onClick={() => setShowPw(p => !p)}
                    aria-label={showPw ? 'Hide new password' : 'Show new password'}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200">
                    {showPw ? <EyeOff className="w-4 h-4"/> : <Eye className="w-4 h-4"/>}
                  </button>
                </div>

                {/* Strength meter */}
                {password.length > 0 && (
                  <div className="mt-2 space-y-1.5">
                    <div className="flex gap-1">
                      {[1, 2, 3, 4].map(n => (
                        <div key={n} className={`h-1 flex-1 rounded-full transition-colors ${
                          n <= strength.score ? sc.bar : 'bg-white/10'
                        }`}/>
                      ))}
                    </div>
                    <div className="flex items-center justify-between">
                      <div className="flex flex-wrap gap-x-3 gap-y-0.5">
                        {strength.checks.map(c => (
                          <span key={c.label} className={`text-[10px] flex items-center gap-1 ${
                            c.pass ? 'text-emerald-400' : 'text-slate-500'
                          }`}>
                            {c.pass ? '✓' : '○'} {c.label}
                          </span>
                        ))}
                      </div>
                      <span className={`text-xs font-medium ${sc.label}`}>{sc.text}</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Confirm password */}
              <div>
                <label htmlFor="cf" className="block text-sm font-medium text-slate-300 mb-1.5">
                  Confirm password
                </label>
                <div className="relative">
                  <Lock className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
                  <input
                    id="cf" type={showCf ? 'text' : 'password'}
                    value={confirm}
                    onChange={e => setConfirm(e.target.value)}
                    placeholder="Repeat your new password"
                    autoComplete="new-password"
                    disabled={status === 'loading'}
                    className={`w-full pl-10 pr-10 py-2.5 bg-white/5 border rounded-lg text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50 ${
                      mismatch ? 'border-red-500/50' : 'border-white/10'
                    }`}
                  />
                  <button type="button" onClick={() => setShowCf(p => !p)}
                    aria-label={showCf ? 'Hide confirm password' : 'Show confirm password'}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200">
                    {showCf ? <EyeOff className="w-4 h-4"/> : <Eye className="w-4 h-4"/>}
                  </button>
                </div>
                {mismatch && (
                  <p className="text-xs text-red-400 mt-1 flex items-center gap-1">
                    <AlertTriangle className="w-3 h-3"/> Passwords do not match
                  </p>
                )}
              </div>

              {/* Field / server errors */}
              {(fieldErrors.length > 0 || errorMsg) && (
                <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-sm text-red-400" role="alert">
                  <div className="flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5"/>
                    <div>
                      {errorMsg && <p>{errorMsg}</p>}
                      {fieldErrors.map((e, i) => <p key={i}>{e}</p>)}
                    </div>
                  </div>
                  {errorMsg?.includes('expired') && (
                    <Link to="/forgot-password" className="inline-block mt-2 text-xs text-blue-400 hover:underline">
                      Request a new reset link →
                    </Link>
                  )}
                </div>
              )}

              <button
                type="submit"
                disabled={
                  status === 'loading' ||
                  !password || !confirm || mismatch || strength.score < 2
                }
                className="w-full py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-600/50 text-white rounded-lg font-medium transition-colors flex items-center justify-center gap-2">
                {status === 'loading'
                  ? <><RefreshCw className="w-4 h-4 animate-spin"/> Updating…</>
                  : <><Shield className="w-4 h-4"/> Update password</>
                }
              </button>

              <Link to="/login"
                className="flex items-center justify-center gap-1.5 text-sm text-slate-400 hover:text-slate-300 transition-colors">
                <ArrowLeft className="w-4 h-4" /> Back to sign in
              </Link>
            </form>
          )}
        </div>

        <p className="text-center text-xs text-slate-500 mt-4">
          v{typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '2.63.0'} Enterprise · Links expire after 1 hour and are single-use
        </p>
      </div>
    </div>
  );
}
