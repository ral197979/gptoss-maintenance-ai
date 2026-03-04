/**
 * MfaTab — Two-Factor Authentication setup and management
 * Used inside SettingsPage's MFA tab.
 */
import { useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Shield, ShieldCheck, ShieldOff, Smartphone, AlertTriangle,
  Copy, CheckCheck, RefreshCw, Eye, EyeOff, Key,
} from 'lucide-react';
import { mfaApi } from '../../api/client';

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  return (
    <button onClick={copy}
      className="p-1.5 text-gray-400 hover:text-blue-600 transition-colors rounded"
      title="Copy to clipboard">
      {copied ? <CheckCheck className="w-3.5 h-3.5 text-emerald-500"/> : <Copy className="w-3.5 h-3.5"/>}
    </button>
  );
}

const STEPS = { STATUS: 'status', SETUP: 'setup', CONFIRM: 'confirm', BACKUP: 'backup', DISABLE: 'disable' };

export default function MfaTab() {
  const qc = useQueryClient();
  const [step,    setStep]    = useState(STEPS.STATUS);
  const [totpCode, setTotpCode] = useState('');
  const [password, setPassword] = useState('');
  const [qrData,   setQrData]   = useState(null);
  const [secret,   setSecret]   = useState('');
  const [backupCodes, setBackupCodes] = useState([]);
  const [error,    setError]    = useState('');
  const [showPw,   setShowPw]   = useState(false);

  const { data: status, isLoading } = useQuery({
    queryKey: ['mfa-status'],
    queryFn: () => mfaApi.status().then(r => r.data),
  });

  const setupM = useMutation({
    mutationFn: () => mfaApi.setup(),
    onSuccess: (res) => {
      setQrData(res.data.qrCode);
      setSecret(res.data.secret);
      setStep(STEPS.SETUP);
      setError('');
    },
    onError: (e) => setError(e.response?.data?.error || 'Setup failed'),
  });

  const verifyM = useMutation({
    mutationFn: () => mfaApi.verify(totpCode),
    onSuccess: (res) => {
      setBackupCodes(res.data.backupCodes || []);
      setStep(STEPS.BACKUP);
      setError('');
      qc.invalidateQueries({ queryKey: ['mfa-status'] });
    },
    onError: (e) => setError(e.response?.data?.error || 'Invalid code'),
  });

  const disableM = useMutation({
    mutationFn: () => mfaApi.disable(totpCode, password),
    onSuccess: () => {
      setStep(STEPS.STATUS);
      setTotpCode(''); setPassword(''); setError('');
      qc.invalidateQueries({ queryKey: ['mfa-status'] });
    },
    onError: (e) => setError(e.response?.data?.error || 'Failed to disable MFA'),
  });

  const regenM = useMutation({
    mutationFn: () => mfaApi.regenerateBackup(totpCode),
    onSuccess: (res) => {
      setBackupCodes(res.data.backupCodes || []);
      setTotpCode(''); setError('');
    },
    onError: (e) => setError(e.response?.data?.error || 'Failed to regenerate codes'),
  });

  const busy = setupM.isPending || verifyM.isPending || disableM.isPending || regenM.isPending;

  const resetFlow = () => { setStep(STEPS.STATUS); setTotpCode(''); setPassword(''); setError(''); setQrData(null); setSecret(''); };

  if (isLoading) return (
    <div className="flex items-center justify-center h-48">
      <RefreshCw className="w-5 h-5 animate-spin text-blue-500"/>
    </div>
  );

  // ── BACKUP CODES VIEW ─────────────────────────────────────
  if (step === STEPS.BACKUP) return (
    <div className="max-w-lg">
      <div className="bg-amber-50 dark:bg-amber-900/10 border border-amber-200 dark:border-amber-800 rounded-xl p-5 mb-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-amber-600 flex-shrink-0 mt-0.5"/>
          <div>
            <h3 className="font-semibold text-amber-800 dark:text-amber-200 text-sm">Save these backup codes now</h3>
            <p className="text-xs text-amber-700 dark:text-amber-300 mt-1">
              Each code can be used once if you lose access to your authenticator app. They will not be shown again.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 mb-6">
        {backupCodes.map((code, i) => (
          <div key={i} className="flex items-center justify-between px-3 py-2 bg-gray-50 dark:bg-slate-900 border border-gray-200 dark:border-slate-700 rounded-lg">
            <span className="font-mono text-sm text-gray-800 dark:text-white">{code}</span>
            <CopyButton text={code}/>
          </div>
        ))}
      </div>

      <button onClick={resetFlow}
        className="w-full py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-xl font-medium transition-colors">
        I've saved my backup codes — Done
      </button>
    </div>
  );

  // ── SETUP STEP 1: QR Code ────────────────────────────────
  if (step === STEPS.SETUP) return (
    <div className="max-w-lg space-y-5">
      <div>
        <h3 className="font-semibold text-gray-900 dark:text-white mb-1">Step 1 — Scan the QR code</h3>
        <p className="text-sm text-gray-500 dark:text-slate-400">
          Open your authenticator app (Google Authenticator, Authy, 1Password, etc.) and scan this code.
        </p>
      </div>

      {qrData && (
        <div className="flex flex-col items-center gap-4">
          <div className="p-3 bg-white rounded-xl border border-gray-200 shadow-sm">
            <img src={qrData} alt="TOTP QR Code" className="w-48 h-48"/>
          </div>
          <details className="w-full">
            <summary className="text-xs text-blue-600 cursor-pointer hover:underline">
              Can't scan? Enter the secret key manually
            </summary>
            <div className="mt-2 flex items-center gap-2 px-3 py-2 bg-gray-50 dark:bg-slate-900 border rounded-lg">
              <code className="flex-1 text-xs font-mono text-gray-700 dark:text-white break-all">{secret}</code>
              <CopyButton text={secret}/>
            </div>
          </details>
        </div>
      )}

      <div>
        <h3 className="font-semibold text-gray-900 dark:text-white mb-1">Step 2 — Enter the 6-digit code</h3>
        <p className="text-sm text-gray-500 dark:text-slate-400 mb-3">
          Enter the code shown in your authenticator app to confirm setup.
        </p>
        <input
          id="mfa-setup-code"
          aria-label="6-digit authenticator code"
          value={totpCode}
          onChange={e => { setTotpCode(e.target.value.replace(/\D/g,'').slice(0,6)); setError(''); }}
          placeholder="000000"
          maxLength={6}
          className="w-full px-4 py-3 text-center text-2xl font-mono tracking-[0.5em] border border-gray-300 dark:border-slate-600 rounded-xl bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
        />
      </div>

      {error && (
        <div className="flex items-center gap-2 p-3 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-700 rounded-xl text-sm text-red-700 dark:text-red-300">
          <AlertTriangle className="w-4 h-4 flex-shrink-0"/>{error}
        </div>
      )}

      <div className="flex gap-3">
        <button onClick={resetFlow}
          className="flex-1 py-2.5 border border-gray-300 dark:border-slate-600 text-gray-600 dark:text-slate-300 rounded-xl hover:bg-gray-50 dark:hover:bg-slate-700 transition-colors">
          Cancel
        </button>
        <button onClick={() => verifyM.mutate()} disabled={totpCode.length !== 6 || busy}
          className="flex-1 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white rounded-xl font-medium transition-colors flex items-center justify-center gap-2">
          {busy ? <RefreshCw className="w-4 h-4 animate-spin"/> : <ShieldCheck className="w-4 h-4"/>}
          Enable MFA
        </button>
      </div>
    </div>
  );

  // ── DISABLE FLOW ─────────────────────────────────────────
  if (step === STEPS.DISABLE) return (
    <div className="max-w-md space-y-4">
      <div className="flex items-start gap-3 p-4 bg-red-50 dark:bg-red-900/10 border border-red-200 dark:border-red-800 rounded-xl">
        <AlertTriangle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5"/>
        <div>
          <h3 className="font-semibold text-red-800 dark:text-red-200 text-sm">Disable Two-Factor Authentication</h3>
          <p className="text-xs text-red-700 dark:text-red-300 mt-1">
            This will remove the extra security layer from your account. Enter your current password and authenticator code to confirm.
          </p>
        </div>
      </div>

      <div>
        <label htmlFor="mfa-disable-pw" className="block text-sm font-medium text-gray-700 dark:text-slate-300 mb-1">Current Password</label>
        <div className="relative">
          <input id="mfa-disable-pw" type={showPw ? 'text' : 'password'} value={password}
            onChange={e => { setPassword(e.target.value); setError(''); }}
            placeholder="Enter your password"
            className="w-full px-4 py-2.5 border border-gray-300 dark:border-slate-600 rounded-xl bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 pr-10"/>
          <button onClick={() => setShowPw(s => !s)}
            aria-label={showPw ? 'Hide password' : 'Show password'}
            className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-400">
            {showPw ? <EyeOff className="w-4 h-4"/> : <Eye className="w-4 h-4"/>}
          </button>
        </div>
      </div>

      <div>
        <label htmlFor="mfa-disable-code" className="block text-sm font-medium text-gray-700 dark:text-slate-300 mb-1">Authenticator Code</label>
        <input id="mfa-disable-code" value={totpCode}
          onChange={e => { setTotpCode(e.target.value.replace(/\D/g,'').slice(0,6)); setError(''); }}
          placeholder="000000" maxLength={6}
          className="w-full px-4 py-3 text-center text-xl font-mono tracking-[0.5em] border border-gray-300 dark:border-slate-600 rounded-xl bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-red-500"/>
      </div>

      {error && (
        <div className="flex items-center gap-2 p-3 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-700 rounded-xl text-sm text-red-700 dark:text-red-300">
          <AlertTriangle className="w-4 h-4 flex-shrink-0"/>{error}
        </div>
      )}

      <div className="flex gap-3">
        <button onClick={resetFlow}
          className="flex-1 py-2.5 border border-gray-300 dark:border-slate-600 text-gray-600 dark:text-slate-300 rounded-xl hover:bg-gray-50 transition-colors">
          Cancel
        </button>
        <button onClick={() => disableM.mutate()} disabled={!password || totpCode.length !== 6 || busy}
          className="flex-1 py-2.5 bg-red-600 hover:bg-red-700 disabled:bg-red-400 text-white rounded-xl font-medium transition-colors flex items-center justify-center gap-2">
          {busy ? <RefreshCw className="w-4 h-4 animate-spin"/> : <ShieldOff className="w-4 h-4"/>}
          Disable MFA
        </button>
      </div>
    </div>
  );

  // ── STATUS VIEW ───────────────────────────────────────────
  const mfaEnabled = status?.enabled;
  return (
    <div className="max-w-lg space-y-5">
      {/* Status card */}
      <div className={`flex items-center justify-between p-5 rounded-xl border-2 ${
        mfaEnabled
          ? 'bg-emerald-50 dark:bg-emerald-900/10 border-emerald-300 dark:border-emerald-700'
          : 'bg-gray-50 dark:bg-slate-900 border-gray-200 dark:border-slate-700'
      }`}>
        <div className="flex items-center gap-3">
          {mfaEnabled
            ? <ShieldCheck className="w-8 h-8 text-emerald-600"/>
            : <Shield className="w-8 h-8 text-gray-400"/>}
          <div>
            <p className={`font-semibold ${mfaEnabled ? 'text-emerald-800 dark:text-emerald-200' : 'text-gray-700 dark:text-slate-300'}`}>
              {mfaEnabled ? 'Two-Factor Authentication is ON' : 'Two-Factor Authentication is OFF'}
            </p>
            <p className={`text-xs mt-0.5 ${mfaEnabled ? 'text-emerald-600 dark:text-emerald-400' : 'text-gray-400'}`}>
              {mfaEnabled
                ? `${status.backupCodesRemaining} backup code${status.backupCodesRemaining !== 1 ? 's' : ''} remaining`
                : 'Your account has reduced security without 2FA'}
            </p>
          </div>
        </div>
        <span className={`text-xs font-bold px-2.5 py-1 rounded-full ${
          mfaEnabled ? 'bg-emerald-100 dark:bg-emerald-900/50 text-emerald-700 dark:text-emerald-300' : 'bg-gray-200 dark:bg-slate-700 text-gray-500 dark:text-slate-400'
        }`}>{mfaEnabled ? 'ENABLED' : 'DISABLED'}</span>
      </div>

      {/* What is MFA */}
      {!mfaEnabled && (
        <div className="space-y-3">
          <h3 className="font-semibold text-gray-800 dark:text-white text-sm">Why enable Two-Factor Authentication?</h3>
          <ul className="space-y-2">
            {[
              'Protects your account even if your password is compromised',
              'Required by many enterprise security policies',
              'Prevents unauthorised access to facility data and controls',
              'Generates 8 one-time backup codes for emergency access',
            ].map((t, i) => (
              <li key={i} className="flex items-start gap-2 text-sm text-gray-600 dark:text-slate-400">
                <span className="w-1.5 h-1.5 rounded-full bg-blue-500 flex-shrink-0 mt-1.5"/>
                {t}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Supported apps */}
      {!mfaEnabled && (
        <div className="p-4 bg-blue-50 dark:bg-blue-900/10 border border-blue-200 dark:border-blue-800 rounded-xl">
          <div className="flex items-center gap-2 mb-2">
            <Smartphone className="w-4 h-4 text-blue-600"/>
            <p className="text-sm font-medium text-blue-800 dark:text-blue-200">Supported authenticator apps</p>
          </div>
          <p className="text-xs text-blue-600 dark:text-blue-400">
            Google Authenticator · Authy · Microsoft Authenticator · 1Password · Bitwarden
          </p>
        </div>
      )}

      {/* Backup codes section (when enabled) */}
      {mfaEnabled && status.backupCodesRemaining < 3 && (
        <div className="p-4 bg-amber-50 dark:bg-amber-900/10 border border-amber-200 dark:border-amber-800 rounded-xl">
          <div className="flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5"/>
            <div>
              <p className="text-sm font-semibold text-amber-800 dark:text-amber-200">
                Only {status.backupCodesRemaining} backup code{status.backupCodesRemaining !== 1 ? 's' : ''} left
              </p>
              <p className="text-xs text-amber-700 dark:text-amber-300 mt-0.5">
                Regenerate backup codes to ensure you don't lose account access.
              </p>
            </div>
          </div>
          <div className="mt-3 space-y-2">
            <input aria-label="TOTP code to regenerate backup codes" value={totpCode}
              onChange={e => { setTotpCode(e.target.value.replace(/\D/g,'').slice(0,6)); setError(''); }}
              placeholder="Enter TOTP code to regenerate" maxLength={6}
              className="w-full px-3 py-2 text-sm border border-amber-300 rounded-lg bg-white dark:bg-slate-800 dark:text-white focus:outline-none focus:ring-2 focus:ring-amber-500"/>
            <button onClick={() => regenM.mutate()} disabled={totpCode.length !== 6 || busy}
              className="w-full py-2 text-sm bg-amber-600 hover:bg-amber-700 disabled:bg-amber-400 text-white rounded-lg transition-colors flex items-center justify-center gap-2">
              {busy ? <RefreshCw className="w-3.5 h-3.5 animate-spin"/> : <Key className="w-3.5 h-3.5"/>}
              Regenerate Backup Codes
            </button>
            {backupCodes.length > 0 && (
              <div className="grid grid-cols-2 gap-1.5 mt-2">
                {backupCodes.map((code, i) => (
                  <div key={i} className="flex items-center justify-between px-2 py-1.5 bg-white dark:bg-slate-900 border rounded text-xs font-mono">
                    {code}<CopyButton text={code}/>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 p-3 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-700 rounded-xl text-sm text-red-700 dark:text-red-300">
          <AlertTriangle className="w-4 h-4 flex-shrink-0"/>{error}
        </div>
      )}

      {/* Actions */}
      {!mfaEnabled ? (
        <button onClick={() => { setError(''); setupM.mutate(); }} disabled={busy}
          className="w-full py-3 bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white rounded-xl font-semibold transition-colors flex items-center justify-center gap-2">
          {busy ? <RefreshCw className="w-4 h-4 animate-spin"/> : <ShieldCheck className="w-4 h-4"/>}
          Set Up Two-Factor Authentication
        </button>
      ) : (
        <button onClick={() => { setTotpCode(''); setError(''); setStep(STEPS.DISABLE); }}
          className="w-full py-3 border-2 border-red-300 dark:border-red-700 text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-900/10 rounded-xl font-semibold transition-colors flex items-center justify-center gap-2">
          <ShieldOff className="w-4 h-4"/>Disable Two-Factor Authentication
        </button>
      )}
    </div>
  );
}
