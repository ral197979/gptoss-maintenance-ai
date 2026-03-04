import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { Building2, Mail, ArrowLeft, CheckCircle, AlertTriangle, RefreshCw } from 'lucide-react';
import api from '../../api/client';

export default function ForgotPasswordPage() {
  useEffect(() => { document.title = 'Forgot Password — FacilityHub Pro'; }, []);
  const [email,   setEmail]   = useState('');
  const [status,  setStatus]  = useState('idle');  // idle | loading | sent | error
  const [error,   setError]   = useState('');

  const handleSubmit = async (e) => {
    e?.preventDefault();
    if (!email.trim()) return;
    setStatus('loading');
    setError('');
    try {
      await api.post('/auth/forgot-password', { email: email.trim().toLowerCase() });
      setStatus('sent');
    } catch (err) {
      // Backend always returns 200 — any error here is network/server level
      setError(err.response?.data?.error || 'Something went wrong. Please try again.');
      setStatus('error');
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
          {status === 'sent' ? (
            /* ── Success state ── */
            <div className="text-center space-y-4">
              <div className="w-14 h-14 bg-emerald-500/10 border border-emerald-500/20 rounded-full flex items-center justify-center mx-auto">
                <CheckCircle className="w-8 h-8 text-emerald-400" />
              </div>
              <div>
                <h2 className="text-lg font-bold text-white mb-1">Check your email</h2>
                <p className="text-sm text-slate-400">
                  If <span className="text-white font-medium">{email}</span> is registered,
                  we've sent a password reset link. It expires in <strong className="text-white">1 hour</strong>.
                </p>
              </div>
              <div className="p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg text-xs text-amber-400">
                Don't see it? Check your spam folder. The link can only be used once.
              </div>
              <div className="pt-2 space-y-2">
                <button
                  onClick={() => { setStatus('idle'); setEmail(''); }}
                  className="w-full py-2.5 text-sm font-medium text-slate-300 hover:text-white border border-white/10 hover:border-white/20 rounded-lg transition-colors">
                  Try a different email
                </button>
                <Link to="/login"
                  className="flex items-center justify-center gap-1.5 text-sm text-blue-400 hover:text-blue-300 transition-colors mt-1">
                  <ArrowLeft className="w-4 h-4" /> Back to sign in
                </Link>
              </div>
            </div>
          ) : (
            /* ── Form state ── */
            <form onSubmit={handleSubmit} className="space-y-5" noValidate>
              <div className="mb-2">
                <h2 className="text-xl font-bold text-white mb-1">Reset your password</h2>
                <p className="text-sm text-slate-400">
                  Enter your account email and we'll send a reset link.
                </p>
              </div>

              <div>
                <label htmlFor="email" className="block text-sm font-medium text-slate-300 mb-1.5">
                  Email address
                </label>
                <div className="relative">
                  <Mail className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
                  <input
                    id="email" type="email" value={email}
                    onChange={e => setEmail(e.target.value)}
                    placeholder="you@facilityhub.io" autoComplete="email" autoFocus
                    disabled={status === 'loading'}
                    className="w-full pl-10 pr-4 py-2.5 bg-white/5 border border-white/10 rounded-lg text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
                  />
                </div>
              </div>

              {status === 'error' && (
                <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-sm text-red-400 flex items-center gap-2" role="alert">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0" />{error}
                </div>
              )}

              <button
                type="submit"
                disabled={status === 'loading' || !email.trim()}
                className="w-full py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-600/50 text-white rounded-lg font-medium transition-colors flex items-center justify-center gap-2">
                {status === 'loading'
                  ? <><RefreshCw className="w-4 h-4 animate-spin" /> Sending…</>
                  : <><Mail className="w-4 h-4" /> Send reset link</>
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
          v{typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '2.57.0'} Enterprise · Reset links expire after 1 hour
        </p>
      </div>
    </div>
  );
}
