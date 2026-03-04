import { useState, useEffect, useRef } from 'react';
import { useNavigate, useLocation, Link } from 'react-router-dom';
import { Shield, Building2, RefreshCw, AlertTriangle, CheckCircle, Smartphone, Eye, EyeOff } from 'lucide-react';
import { useAuthStore } from '../../context/authStore';
import { authApi, mfaApi } from '../../api/client';

export default function LoginPage() {
  const { isAuthenticated, loginWithTokens } = useAuthStore();
  const navigate  = useNavigate();
  const location  = useLocation();
  useEffect(() => { document.title = 'Sign In — FacilityHub Pro'; }, []);
  const [email,    setEmail]    = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error,    setError]    = useState('');
  const [loading,  setLoading]  = useState(false);
  const [mfaStep,  setMfaStep]  = useState(false);
  const [mfaToken, setMfaToken] = useState('');
  const [totpCode, setTotpCode] = useState('');
  const totpRef = useRef(null);
  const expired       = location.state?.expired;
  const passwordReset = location.state?.passwordReset;

  useEffect(() => { if (isAuthenticated) navigate('/dashboard', { replace: true }); }, [isAuthenticated]);
  useEffect(() => { if (mfaStep) setTimeout(() => totpRef.current?.focus(), 100); }, [mfaStep]);

  const handleSubmit = async (e) => {
    e?.preventDefault();
    if (!email || !password) return;
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { setError('Please enter a valid email address.'); return; }
    setLoading(true); setError('');
    try {
      const { data } = await authApi.login(email, password);
      if (data.mfaRequired) {
        setMfaToken(data.mfaToken); setMfaStep(true); setLoading(false); return;
      }
      loginWithTokens(data.accessToken, data.refreshToken, data.user);
      navigate('/dashboard', { replace: true });
    } catch (err) {
      setError(err.response?.data?.error || 'Login failed. Check your credentials.');
    } finally { setLoading(false); }
  };

  const handleMfaVerify = async (e) => {
    e?.preventDefault();
    const code = totpCode.replace(/\s/g,'');
    if (!code) return;
    setLoading(true); setError('');
    try {
      const { data } = await mfaApi.validate(mfaToken, code);
      loginWithTokens(data.accessToken, data.refreshToken, data.user);
      navigate('/dashboard', { replace: true });
    } catch (err) {
      setError(err.response?.data?.error || 'Invalid code. Try again.');
      setTotpCode(''); totpRef.current?.focus();
    } finally { setLoading(false); }
  };

  const handleTotpInput = (e) => {
    const val = e.target.value.replace(/[^0-9]/g,'').slice(0,6);
    setTotpCode(val);
    if (val.length === 6) setTimeout(() => handleMfaVerify(), 50);
  };

  const inputCls = "w-full px-4 py-2.5 bg-white/5 border border-white/10 rounded-lg text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500";

  return (
    <div className="min-h-screen bg-slate-900 flex items-center justify-center p-4">
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-3 mb-4">
            <div className="w-12 h-12 bg-blue-600 rounded-xl flex items-center justify-center">
              <Building2 className="w-7 h-7 text-white"/>
            </div>
            <h1 className="text-3xl font-bold text-white">FacilityHub Pro</h1>
          </div>
          <p className="text-slate-400">Enterprise Facility Management Platform</p>
        </div>
        {expired && <div className="mb-4 p-3 bg-amber-500/10 border border-amber-500/30 rounded-lg text-sm text-amber-400 flex items-center gap-2"><AlertTriangle className="w-4 h-4"/>Your session expired. Please sign in again.</div>}
        {passwordReset && <div className="mb-4 p-3 bg-emerald-500/10 border border-emerald-500/30 rounded-lg text-sm text-emerald-400 flex items-center gap-2"><CheckCircle className="w-4 h-4"/>Password updated. Please sign in with your new credentials.</div>}

        {!mfaStep && (
          <form onSubmit={handleSubmit} className="bg-slate-800 border border-slate-700 rounded-xl p-8 space-y-5" noValidate>
            <div>
              <label htmlFor="email" className="block text-sm font-medium text-slate-300 mb-1.5">Email</label>
              <input id="email" type="email" value={email} onChange={e=>setEmail(e.target.value)} placeholder="you@facilityhub.io" autoComplete="email" autoFocus className={inputCls}/>
            </div>
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label htmlFor="password" className="text-sm font-medium text-slate-300">Password</label>
                <Link to="/forgot-password" className="text-xs text-blue-400 hover:text-blue-300">Forgot password?</Link>
              </div>
              <div className="relative">
                <input id="password" type={showPassword ? 'text' : 'password'} value={password} onChange={e=>setPassword(e.target.value)} placeholder="••••••••" autoComplete="current-password" className={inputCls}/>
                <button type="button" onClick={() => setShowPassword(p => !p)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-200 transition-colors">
                  {showPassword ? <EyeOff className="w-4 h-4"/> : <Eye className="w-4 h-4"/>}
                </button>
              </div>
            </div>
            {error && <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-sm text-red-400 flex items-center gap-2" role="alert"><AlertTriangle className="w-4 h-4 flex-shrink-0"/>{error}</div>}
            <button type="submit" disabled={loading||!email||!password} className="w-full py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-600/50 text-white rounded-lg font-medium transition-colors flex items-center justify-center gap-2">
              {loading ? <><RefreshCw className="w-4 h-4 animate-spin"/>Authenticating...</> : <><Shield className="w-4 h-4"/>Sign In</>}
            </button>
          </form>
        )}

        {mfaStep && (
          <form onSubmit={handleMfaVerify} className="bg-slate-800 border border-slate-700 rounded-xl p-8 space-y-5" noValidate>
            <div className="text-center pb-2">
              <div className="w-14 h-14 bg-blue-600/20 border border-blue-500/30 rounded-2xl flex items-center justify-center mx-auto mb-3">
                <Smartphone className="w-7 h-7 text-blue-400"/>
              </div>
              <h2 className="text-lg font-semibold text-white">Two-Factor Authentication</h2>
              <p className="text-sm text-slate-400 mt-1">Enter the 6-digit code from your authenticator app.</p>
            </div>
            <div>
              <label htmlFor="totp" className="block text-sm font-medium text-slate-300 mb-1.5">Authenticator Code</label>
              <input ref={totpRef} id="totp" type="text" inputMode="numeric" pattern="[0-9]*" value={totpCode} onChange={handleTotpInput} placeholder="000000" maxLength={6} autoComplete="one-time-code"
                className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-lg text-white text-center text-2xl tracking-widest placeholder-slate-600 focus:outline-none focus:ring-2 focus:ring-blue-500"/>
              <p className="text-xs text-slate-500 text-center mt-2">You can also enter a backup code.</p>
            </div>
            {error && <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg text-sm text-red-400 flex items-center gap-2"><AlertTriangle className="w-4 h-4 flex-shrink-0"/>{error}</div>}
            <button type="submit" disabled={loading||totpCode.length<6} className="w-full py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-600/50 text-white rounded-lg font-medium transition-colors flex items-center justify-center gap-2">
              {loading ? <><RefreshCw className="w-4 h-4 animate-spin"/>Verifying...</> : <><Shield className="w-4 h-4"/>Verify</>}
            </button>
            <button type="button" onClick={() => { setMfaStep(false); setError(''); setMfaToken(''); setTotpCode(''); }} className="w-full text-sm text-slate-400 hover:text-slate-300">← Back to login</button>
          </form>
        )}
        <p className="text-center text-xs text-slate-500 mt-4">v{typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '2.60.0'} Enterprise · Session timeout: 30 min</p>
      </div>
    </div>
  );
}
