import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Shield, Users, ClipboardList, Download, RefreshCw,
  CheckCircle, AlertTriangle, Plus, Edit, Trash2, Key,
  Sliders, Smartphone, Copy,
  UserPlus, Lock, Eye, EyeOff, Check, X, CreditCard, ExternalLink,
  Monitor, LogOut, MapPin, Search,
} from 'lucide-react';
import MfaTab from './MfaTab.jsx';
import api, { auditApi, usersApi, sessionApi, changePasswordApi, apiKeysApi } from '../../api/client';

// Inline billing API (keeps settings self-contained)
const billingApi = {
  plans:        ()               => api.get('/billing/plans'),
  subscription: ()               => api.get('/billing/subscription'),
  checkout:     (plan, interval) => api.post('/billing/checkout', { plan, interval }),
  portal:       ()               => api.post('/billing/portal'),
};
import { Badge, Modal, FormField, ConfirmDialog, SectionCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import { useAuthStore } from '../../context/authStore';

// ── Static config ──────────────────────────────────────────────
const SECURITY_FEATURES = [
  { name: 'JWT Auth (Access + Refresh Tokens)',       status: 'enabled'        },
  { name: 'RBAC (Role-Based Access Control)',         status: 'enabled'        },
  { name: 'Session Timeout (30 min access token)',    status: 'enabled'        },
  { name: 'Bcrypt Password Hashing (12 rounds)',      status: 'enabled'        },
  { name: 'Persistent Audit Log (PostgreSQL)',        status: 'enabled'        },
  { name: 'Rate Limiting (10/15min auth, 5/60min pwd-reset)',            status: 'enabled'        },
  { name: 'Session Management & Revocation',         status: 'enabled'        },
  { name: 'Password Reset (email token flow)',        status: 'enabled'        },
  { name: 'API Key Management (per-key scopes)',      status: 'enabled'        },
  { name: 'HTTPS / TLS Termination',                 status: 'infrastructure' },
  { name: 'SAML 2.0 / SSO',                          status: 'planned'        },
  { name: 'LDAP / Active Directory',                 status: 'planned'        },
  { name: 'MFA / TOTP',                              status: 'enabled'        },
];

const ROLES = {
  admin:              { label: 'Admin',              color: 'danger',  desc: 'Full platform access including user management and system configuration' },
  facility_manager:   { label: 'Facility Manager',   color: 'violet',  desc: 'Full operational access across all modules' },
  operations_manager: { label: 'Operations Manager', color: 'primary', desc: 'Access to all modules except user management and system settings' },
  technician:         { label: 'Technician',         color: 'warning', desc: 'Work orders, assets, inventory, IoT, and keys' },
  viewer:             { label: 'Read-Only Viewer',   color: 'default', desc: 'Dashboard, assets, work orders, analytics read-only' },
};

const TABS = [
  { id: 'profile',  label: 'Profile',         icon: Shield       },
  { id: 'sessions', label: 'Active Sessions', icon: Monitor      },
  { id: 'users',    label: 'User Management', icon: Users        },
  { id: 'platform', label: 'Platform Config', icon: Sliders      },
  { id: 'security', label: 'Security Status', icon: Lock         },
  { id: 'audit',    label: 'Audit Log',       icon: ClipboardList},
  { id: 'apikeys',  label: 'API Keys',        icon: Key          },
  { id: 'mfa',      label: 'Two-Factor Auth', icon: Shield       },
  { id: 'billing',  label: 'Billing & Plan',  icon: CreditCard   },
];

// ── Sub-components ─────────────────────────────────────────────
const FieldRow = ({ label, value }) => (
  <div className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700 last:border-0 text-sm">
    <span className="text-gray-500">{label}</span>
    <span className="font-medium text-gray-900 dark:text-white">{value || '—'}</span>
  </div>
);

const _ApiKeyCard = ({ label, value }) => {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    navigator.clipboard?.writeText(value).then(() => { setCopied(true); setTimeout(() => setCopied(false), 2000); }).catch(() => {});
  };
  return (
    <div className="flex items-center gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg">
      <div className="flex-1 min-w-0">
        <p className="text-xs text-gray-500 dark:text-slate-400 mb-0.5">{label}</p>
        <p className="font-mono text-xs text-gray-800 dark:text-slate-200 truncate">{value || '—'}</p>
      </div>
      <button onClick={copy} className="p-1.5 hover:bg-gray-200 dark:hover:bg-slate-600 rounded transition-colors">
        {copied ? <Check className="w-4 h-4 text-emerald-500"/> : <Copy className="w-4 h-4 text-gray-400"/>}
      </button>
    </div>
  );
};

// ── Session card ───────────────────────────────────────────────
const DeviceIcon = ({ ua = '' }) => {
  if (/iPhone|iPad|Android|Mobile/i.test(ua)) return <Smartphone className="w-5 h-5 text-gray-400"/>;
  return <Monitor className="w-5 h-5 text-gray-400"/>;
};

const SessionCard = ({ session, isCurrent, onRevoke, revoking }) => {
  const lastUsed = session.last_used_at
    ? new Date(session.last_used_at).toLocaleString()
    : new Date(session.created_at).toLocaleString();
  const expires  = new Date(session.expires_at).toLocaleDateString();

  return (
    <div className={`flex items-start gap-4 p-4 rounded-xl border transition-colors ${
      isCurrent
        ? 'border-blue-300 dark:border-blue-700 bg-blue-50 dark:bg-blue-900/10'
        : 'border-gray-200 dark:border-slate-700 hover:bg-gray-50 dark:hover:bg-slate-700/40'
    }`}>
      <div className="mt-0.5 flex-shrink-0">
        <DeviceIcon ua={session.user_agent} />
      </div>
      <div className="flex-1 min-w-0">
        <div className="flex items-center gap-2 mb-1">
          <span className="text-sm font-semibold text-gray-900 dark:text-white">{session.device}</span>
          {isCurrent && (
            <span className="inline-flex items-center gap-1 text-[10px] font-bold text-blue-600 dark:text-blue-400 bg-blue-100 dark:bg-blue-900/40 px-1.5 py-0.5 rounded-full">
              <span className="w-1.5 h-1.5 rounded-full bg-blue-500 inline-block animate-pulse"/>
              CURRENT
            </span>
          )}
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-gray-500 dark:text-slate-400">
          {session.ip_address && (
            <span className="flex items-center gap-1">
              <MapPin className="w-3 h-3"/> {session.ip_address}
            </span>
          )}
          <span>Last active: {lastUsed}</span>
          <span>Expires: {expires}</span>
        </div>
        {session.user_agent && (
          <p className="text-[10px] text-gray-400 dark:text-slate-500 mt-1 truncate">{session.user_agent}</p>
        )}
      </div>
      {!isCurrent && (
        <button
          onClick={() => onRevoke(session.id)}
          disabled={revoking}
          className="flex-shrink-0 flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-50 dark:hover:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg disabled:opacity-50 transition-colors"
          title="Revoke this session">
          <LogOut className="w-3.5 h-3.5"/> Revoke
        </button>
      )}
    </div>
  );
};

// ── User form modal ────────────────────────────────────────────
const EMPTY_USER = { name: '', email: '', role: 'technician', password: '' };
const UserModal = ({ user, onClose, onSave, saving }) => {
  const [form, setForm] = useState(user ? { ...user, password: '' } : { ...EMPTY_USER });
  const [showPwd, setShowPwd] = useState(false);
  const isEdit = !!user;
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4">
        <div className="col-span-2">
          <FormField label="Full Name" value={form.name} onChange={v=>setForm(p=>({...p,name:v}))} required name="uname" placeholder="Jane Smith"/>
        </div>
        <FormField label="Email Address" value={form.email} onChange={v=>setForm(p=>({...p,email:v}))} type="email" required name="uemail"/>
        <FormField label="Role" value={form.role} onChange={v=>setForm(p=>({...p,role:v}))}
          type="select" options={Object.entries(ROLES).map(([k,r])=>({value:k,label:r.label}))} name="urole"/>
        <div className="col-span-2">
          <label htmlFor="user-modal-password" className="block text-sm font-medium text-gray-700 dark:text-slate-300 mb-1.5">
            {isEdit ? 'New Password (leave blank to keep current)' : 'Password'}
            {!isEdit && <span className="text-red-500 ml-0.5">*</span>}
          </label>
          <div className="relative">
            <input id="user-modal-password" type={showPwd?'text':'password'} value={form.password}
              onChange={e=>setForm(p=>({...p,password:e.target.value}))}
              placeholder={isEdit ? 'Enter new password to change…' : 'Minimum 8 characters'}
              className="w-full px-3 py-2 pr-10 border border-gray-300 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-700 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500"/>
            <button type="button" onClick={()=>setShowPwd(p=>!p)}
              aria-label={showPwd ? 'Hide password' : 'Show password'}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-600">
              {showPwd ? <EyeOff className="w-4 h-4"/> : <Eye className="w-4 h-4"/>}
            </button>
          </div>
        </div>
      </div>
      {form.role && ROLES[form.role] && (
        <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
          <div className="flex items-center gap-2 mb-1">
            <Badge variant={ROLES[form.role].color} size="sm">{ROLES[form.role].label}</Badge>
          </div>
          <p className="text-xs text-gray-500 dark:text-slate-400">{ROLES[form.role].desc}</p>
        </div>
      )}
      <div className="flex justify-end gap-3 pt-3 border-t border-gray-200 dark:border-slate-700">
        <button onClick={onClose} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
        <button onClick={()=>onSave(form)} disabled={!form.name||!form.email||(!isEdit&&!form.password)||saving}
          className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
          {isEdit ? 'Save Changes' : 'Create User'}
        </button>
      </div>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function SettingsPage() {
  const { user } = useAuthStore();
  const qc       = useQueryClient();
  const { toast } = useToast();
  const isAdmin  = user?.role === 'admin';
  const isAdminOrFM = ['admin','facility_manager'].includes(user?.role);

  const [activeTab, setActiveTab]     = useState('profile');
  const [auditPage, _setAuditPage]    = useState(1);
  const [auditSearch, setAuditSearch] = useState('');
  const [showUserModal, setShowUserModal] = useState(false);
  const [editUser, setEditUser]   = useState(null);

  // ── Billing: handle checkout redirect back to this tab ──────
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get('tab') === 'billing') {
      setActiveTab('billing');
      if (params.get('checkout') === 'success') {
        toast({ type: 'success', message: 'Subscription activated! Your plan has been updated.' });
      } else if (params.get('checkout') === 'cancelled') {
        toast({ type: 'info', message: 'Checkout cancelled. Your plan has not changed.' });
      }
      // Clean the URL
      window.history.replaceState({}, '', window.location.pathname);
    }
  }, []);
  const [deleteUser, setDeleteUser] = useState(null);
  const [revokeAllConfirm, setRevokeAllConfirm] = useState(false);

  // ── Change password state ───────────────────────────────────
  const [cpForm, setCpForm]   = useState({ current: '', next: '', confirm: '' });
  const [cpShow, setCpShow]   = useState({ current: false, next: false });
  const [cpError, setCpError] = useState('');
  const [cpOk,    setCpOk]    = useState(false);

  // ── API Keys state ──────────────────────────────────────────
  const [newKey,    setNewKey]    = useState(null);   // raw key revealed once
  const [revokeKey, setRevokeKey] = useState(null);
  const [keyForm,   setKeyForm]   = useState({ name: '', scopes: ['read'], expires_at: '' });
  const [keyFormOpen, setKeyFormOpen] = useState(false);

  const [platformForm, setPlatformForm] = useState({
    org_name: 'FacilityHub Pro', timezone: 'America/New_York',
    date_format: 'MM/DD/YYYY', currency: 'USD',
    work_order_prefix: 'WO', po_prefix: 'PO', sr_prefix: 'SR',
    notification_email: '', auto_assign: false, pm_advance_days: '14',
  });
  const [platformSaved, setPlatformSaved] = useState(false);

  // ── Data queries ───────────────────────────────────────────
  const { data: auditData, isLoading: auditLoading, refetch: refetchAudit } = useQuery({
    queryKey: ['audit', { page: auditPage, search: auditSearch }],
    queryFn:  () => auditApi.list({ page: auditPage, limit: 50, search: auditSearch }).then(r => r.data),
    enabled:  activeTab === 'audit',
  });

  const { data: usersData = [], isLoading: usersLoading } = useQuery({
    queryKey: ['users'],
    queryFn:  () => usersApi.list().then(r => r.data),
    enabled:  activeTab === 'users' && isAdmin,
  });

  const { data: sessionsData, isLoading: sessionsLoading, refetch: refetchSessions } = useQuery({
    queryKey: ['sessions'],
    queryFn:  () => sessionApi.list().then(r => r.data),
    enabled:  activeTab === 'sessions',
    refetchInterval: 30_000, // auto-refresh every 30s
  });

  const { data: apiKeysData, isLoading: apiKeysLoading } = useQuery({
    queryKey: ['apikeys'],
    queryFn:  () => apiKeysApi.list().then(r => r.data),
    enabled:  activeTab === 'apikeys',
    staleTime: 30_000,
  });

  const { data: billingPlans = [] } = useQuery({
    queryKey: ['billing-plans'],
    queryFn:  () => billingApi.plans().then(r => r.data?.plans || []),
    enabled:  activeTab === 'billing',
    staleTime: 5 * 60_000,
  });

  const { data: billingSubscription, isLoading: billingLoading } = useQuery({
    queryKey: ['billing-subscription'],
    queryFn:  () => billingApi.subscription().then(r => r.data),
    enabled:  activeTab === 'billing' && isAdminOrFM,
    staleTime: 60_000,
  });

  const [billingInterval, setBillingInterval] = useState('month'); // 'month' | 'year'
  const [checkoutLoading, setCheckoutLoading] = useState(false);

  // HIGH-SEC FIX: Validate billing redirect URLs to prevent open redirect.
  // Only allow HTTPS URLs from trusted Stripe domains.
  const isSafeBillingUrl = (url) => {
    try {
      const parsed = new URL(url);
      return parsed.protocol === 'https:' && (
        parsed.hostname === 'checkout.stripe.com' ||
        parsed.hostname === 'billing.stripe.com' ||
        parsed.hostname.endsWith('.stripe.com')
      );
    } catch { return false; }
  };

  const handleUpgrade = async (plan) => {
    if (!isAdminOrFM) return;
    setCheckoutLoading(true);
    try {
      const { data } = await billingApi.checkout(plan, billingInterval);
      if (!isSafeBillingUrl(data.url)) {
        toast({ type: 'error', message: 'Invalid checkout URL received' });
        setCheckoutLoading(false);
        return;
      }
      window.location.href = data.url;
    } catch (e) {
      toast({ type: 'error', message: e.response?.data?.error || 'Failed to start checkout' });
      setCheckoutLoading(false);
    }
  };

  const handleBillingPortal = async () => {
    try {
      const { data } = await billingApi.portal();
      if (!isSafeBillingUrl(data.url)) {
        toast({ type: 'error', message: 'Invalid billing portal URL received' });
        return;
      }
      window.location.href = data.url;
    } catch (e) {
      toast({ type: 'error', message: e.response?.data?.error || 'Failed to open billing portal' });
    }
  };

  // ── Change password mutation ────────────────────────────────
  const changePasswordM = useMutation({
    mutationFn: ({ current, next }) => changePasswordApi.change(current, next),
    onSuccess: () => {
      setCpOk(true); setCpError('');
      setCpForm({ current: '', next: '', confirm: '' });
      toast('Password changed successfully', 'success');
      setTimeout(() => setCpOk(false), 4000);
    },
    onError: (e) => setCpError(e.response?.data?.error || 'Failed to change password'),
  });

  const handleChangePassword = () => {
    setCpError('');
    if (!cpForm.current || !cpForm.next || !cpForm.confirm) {
      setCpError('All fields are required'); return;
    }
    if (cpForm.next !== cpForm.confirm) {
      setCpError('New passwords do not match'); return;
    }
    if (cpForm.next.length < 8) {
      setCpError('New password must be at least 8 characters'); return;
    }
    changePasswordM.mutate({ current: cpForm.current, next: cpForm.next });
  };

  // ── API key mutations ───────────────────────────────────────
  const createKeyM = useMutation({
    mutationFn: (data) => apiKeysApi.create(data),
    onSuccess: (res) => {
      setNewKey(res.data.key);
      setKeyFormOpen(false);
      setKeyForm({ name: '', scopes: ['read'], expires_at: '' });
      qc.invalidateQueries({ queryKey: ['apikeys'] });
    },
    onError: (e) => toast(e.response?.data?.error || 'Failed to create API key', 'error'),
  });
  const revokeKeyM = useMutation({
    mutationFn: (id) => apiKeysApi.revoke(id),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['apikeys'] });
      setRevokeKey(null);
      toast('API key revoked', 'info');
    },
    onError: () => toast('Failed to revoke key', 'error'),
  });

  // ── Mutations ──────────────────────────────────────────────
  const createUserM = useMutation({
    mutationFn: (data) => usersApi.create(data),
    onSuccess: () => { qc.invalidateQueries({queryKey:['users']}); toast('User created','success'); setShowUserModal(false); },
    onError:  e => toast(e.response?.data?.error || 'Failed to create user','error'),
  });
  const editUserM = useMutation({
    mutationFn: ({id, data}) => usersApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries({queryKey:['users']}); toast('User updated','success'); setEditUser(null); },
    onError:  e => toast(e.response?.data?.error || 'Failed to update user','error'),
  });
  const deleteUserM = useMutation({
    mutationFn: (id) => usersApi.delete(id),
    onSuccess: () => { qc.invalidateQueries({queryKey:['users']}); toast('User deleted','info'); setDeleteUser(null); },
    onError:   () => toast('Failed to delete user','error'),
  });

  const revokeM = useMutation({
    mutationFn: (id) => sessionApi.revoke(id),
    onSuccess: () => { qc.invalidateQueries({queryKey:['sessions']}); toast('Session revoked','success'); },
    onError:   () => toast('Failed to revoke session','error'),
  });

  const revokeAllM = useMutation({
    // HIGH-SEC FIX: Removed vestigial localStorage.getItem('fh_refresh_token').
    // Refresh tokens are now HttpOnly cookies — revokeAll uses the cookie automatically.
    mutationFn: () => sessionApi.revokeAll(),
    onSuccess: () => {
      qc.invalidateQueries({queryKey:['sessions']});
      setRevokeAllConfirm(false);
      toast('All other sessions revoked','success');
    },
    onError: () => toast('Failed to revoke sessions','error'),
  });

  // ── Helpers ────────────────────────────────────────────────
  const exportAuditCSV = () => {
    const logs = auditData?.data || [];
    if (!logs.length) return toast('No audit entries to export','warning');
    const keys = ['created_at','user_name','user_role','action','module','details','ip_address'];
    const csv  = [keys.join(','), ...logs.map(r => keys.map(k => JSON.stringify(r[k] ?? '')).join(','))].join('\n');
    const url  = URL.createObjectURL(new Blob([csv], {type:'text/csv'}));
    Object.assign(document.createElement('a'), {href:url, download:`audit-${new Date().toISOString().slice(0,10)}.csv`}).click();
    URL.revokeObjectURL(url);
    toast('Audit log exported','success');
  };

  const savePlatform = () => { setPlatformSaved(true); setTimeout(()=>setPlatformSaved(false), 3000); toast('Platform settings saved','success'); };

  const logs    = auditData?.data || [];
  const users   = Array.isArray(usersData?.data) ? usersData.data : (Array.isArray(usersData) ? usersData : []);
  const sessions = sessionsData?.sessions || [];

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Settings</h1>
        <p className="text-sm text-gray-500 dark:text-slate-400">System configuration, user management, security status, and audit log</p>
      </div>

      {/* Tab nav */}
      <div className="flex border-b border-gray-200 dark:border-slate-700 overflow-x-auto" role="tablist" aria-label="Settings sections">
        {TABS.map(tab => {
          const Icon = tab.icon;
          const isSelected = activeTab === tab.id;
          return (
            <button key={tab.id}
              role="tab"
              aria-selected={isSelected}
              aria-controls={`tabpanel-${tab.id}`}
              id={`tab-${tab.id}`}
              onClick={()=>setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-5 py-3 text-sm font-medium whitespace-nowrap border-b-2 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 focus-visible:ring-inset ${
                isSelected
                  ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                  : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
              }`}>
              <Icon className="w-4 h-4"/>{tab.label}
            </button>
          );
        })}
      </div>

      {/* ── Profile ────────────────────────────────────────── */}
      {activeTab==='profile' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <SectionCard title="Current Session" subtitle="Your active authentication context">
            <div className="space-y-0">
              <FieldRow label="Name"       value={user?.name}/>
              <FieldRow label="Email"      value={user?.email}/>
              <FieldRow label="Role"       value={user?.role?.replace(/_/g,' ')}/>
              <FieldRow label="Last Login" value={user?.last_login ? new Date(user.last_login).toLocaleString() : '—'}/>
              <FieldRow label="Session"    value="Active (JWT + Refresh token)"/>
            </div>
          </SectionCard>

          <SectionCard title="Role Definitions" subtitle="Access control levels">
            <div className="space-y-2.5">
              {Object.entries(ROLES).map(([role, info]) => (
                <div key={role} className={`p-3 rounded-lg border ${user?.role===role
                  ? 'border-blue-300 dark:border-blue-700 bg-blue-50 dark:bg-blue-900/20'
                  : 'border-gray-100 dark:border-slate-700'}`}>
                  <div className="flex items-center justify-between mb-1">
                    <Badge variant={info.color} size="sm">{info.label}</Badge>
                    {user?.role===role && <span className="text-[10px] font-bold text-blue-600 dark:text-blue-400 uppercase tracking-wide">Your Role</span>}
                  </div>
                  <p className="text-xs text-gray-500 dark:text-slate-400">{info.desc}</p>
                </div>
              ))}
            </div>
          </SectionCard>

          <SectionCard title="Change Password" subtitle="Update your account password">
            <div className="space-y-4">
              {cpOk && (
                <div className="flex items-center gap-2 p-3 bg-emerald-50 dark:bg-emerald-900/20 border border-emerald-200 dark:border-emerald-700 rounded-lg text-sm text-emerald-700 dark:text-emerald-300">
                  <CheckCircle className="w-4 h-4 flex-shrink-0"/>Password changed successfully.
                </div>
              )}
              {cpError && (
                <div className="flex items-center gap-2 p-3 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-700 rounded-lg text-sm text-red-700 dark:text-red-300">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0"/>{cpError}
                </div>
              )}
              {[
                { field: 'current', label: 'Current password',  show: cpShow.current, key: 'current' },
                { field: 'next',    label: 'New password',      show: cpShow.next,    key: 'next'    },
                { field: 'confirm', label: 'Confirm new password', show: cpShow.next, key: 'confirm' },
              ].map(({ field, label, show, key }) => (
                <div key={field}>
                  <label htmlFor={`cp-${field}`} className="block text-xs font-medium text-gray-600 dark:text-slate-400 mb-1">{label}</label>
                  <div className="relative">
                    <input
                      id={`cp-${field}`}
                      type={show ? 'text' : 'password'}
                      value={cpForm[field]}
                      onChange={e => setCpForm(f => ({...f, [field]: e.target.value}))}
                      className="w-full px-3 py-2 pr-9 text-sm border border-gray-300 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-900 text-gray-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
                      autoComplete={field === 'current' ? 'current-password' : 'new-password'}
                    />
                    <button type="button"
                      aria-label={show ? `Hide ${label.toLowerCase()}` : `Show ${label.toLowerCase()}`}
                      onClick={() => setCpShow(s => ({...s, [key]: !s[key]}))}
                      className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-600">
                      {show ? <EyeOff className="w-3.5 h-3.5"/> : <Eye className="w-3.5 h-3.5"/>}
                    </button>
                  </div>
                </div>
              ))}
              <button
                onClick={handleChangePassword}
                disabled={changePasswordM.isPending}
                className="w-full py-2 text-sm font-medium bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white rounded-lg transition-colors flex items-center justify-center gap-2">
                {changePasswordM.isPending
                  ? <><RefreshCw className="w-3.5 h-3.5 animate-spin"/>Updating…</>
                  : <><Lock className="w-3.5 h-3.5"/>Change Password</>
                }
              </button>
            </div>
          </SectionCard>

          <SectionCard title="System Version" subtitle="Build and dependency info">
            <div className="space-y-0">
              <FieldRow label="FacilityHub Pro" value={`v${typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '2.65.0'}`}/>
              <FieldRow label="Backend"         value="Node.js 20 + Express 4"/>
              <FieldRow label="Database"        value="PostgreSQL 16"/>
              <FieldRow label="Frontend"        value="React 18.3 + Vite 5"/>
              <FieldRow label="Charting"        value="Recharts 2.10"/>
              <FieldRow label="Build"           value={new Date().toLocaleDateString()}/>
            </div>
          </SectionCard>
        </div>
      )}

      {/* ── Active Sessions ─────────────────────────────────── */}
      {activeTab==='sessions' && (
        <div className="space-y-5">
          {/* Summary banner */}
          <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-xl p-4 flex items-start gap-3">
            <Shield className="w-5 h-5 text-blue-600 dark:text-blue-400 flex-shrink-0 mt-0.5"/>
            <div className="flex-1">
              <h3 className="text-sm font-semibold text-blue-900 dark:text-blue-200">Session Security</h3>
              <p className="text-xs text-blue-700 dark:text-blue-300 mt-0.5">
                Each login creates a separate session (refresh token). You can revoke individual sessions
                or sign out everywhere at once. Sessions expire automatically after 7 days of inactivity.
              </p>
            </div>
            <div className="text-right flex-shrink-0">
              <p className="text-2xl font-bold text-blue-700 dark:text-blue-300">
                {sessionsLoading ? '…' : sessions.length}
              </p>
              <p className="text-xs text-blue-600 dark:text-blue-400">active</p>
            </div>
          </div>

          <SectionCard
            title="Your Active Sessions"
            subtitle="Devices and browsers currently signed in to your account"
            action={sessions.length > 1 ? <><LogOut className="w-3.5 h-3.5 inline mr-1"/>Sign out all other devices</> : null}
            onAction={() => setRevokeAllConfirm(true)}>

            {sessionsLoading ? (
              <div className="space-y-3">
                {[1,2,3].map(i => <div key={i} className="h-20 bg-gray-100 dark:bg-slate-700 rounded-xl animate-pulse"/>)}
              </div>
            ) : sessions.length === 0 ? (
              <div className="text-center py-10">
                <Monitor className="w-10 h-10 mx-auto text-gray-300 dark:text-slate-600 mb-3"/>
                <p className="text-sm text-gray-400">No active sessions found</p>
              </div>
            ) : (
              <div className="space-y-3">
                {sessions.map((s, idx) => (
                  <SessionCard
                    key={s.id}
                    session={s}
                    isCurrent={idx === 0}   // most recent = current (sorted by last_used_at DESC)
                    onRevoke={(id) => revokeM.mutate(id)}
                    revoking={revokeM.isPending}
                  />
                ))}
              </div>
            )}

            {!sessionsLoading && sessions.length > 0 && (
              <div className="mt-4 pt-4 border-t border-gray-100 dark:border-slate-700 flex items-center justify-between text-xs text-gray-400">
                <span>Sessions refresh automatically every 30 seconds</span>
                <button onClick={()=>refetchSessions()}
                  className="flex items-center gap-1 text-blue-600 hover:text-blue-800 dark:text-blue-400">
                  <RefreshCw className="w-3 h-3"/> Refresh now
                </button>
              </div>
            )}
          </SectionCard>

          {/* Session security tips */}
          <SectionCard title="Security Tips" subtitle="">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
              {[
                { icon: Lock,    title: 'Unrecognised session?', body: 'Revoke it immediately and change your password via Settings → Forgot Password.' },
                { icon: Monitor, title: 'Shared computer?',      body: 'Always use "Sign Out" before leaving. Sessions on shared devices can be exploited.' },
                { icon: Shield,  title: 'Suspicious IP?',        body: 'If you see an IP address you do not recognise, revoke that session and alert your admin.' },
              ].map(tip => (
                <div key={tip.title} className="flex gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg">
                  <tip.icon className="w-5 h-5 text-blue-500 flex-shrink-0 mt-0.5"/>
                  <div>
                    <p className="font-medium text-gray-900 dark:text-white text-xs">{tip.title}</p>
                    <p className="text-xs text-gray-500 dark:text-slate-400 mt-0.5">{tip.body}</p>
                  </div>
                </div>
              ))}
            </div>
          </SectionCard>
        </div>
      )}

      {/* ── User Management ───────────────────────────────── */}
      {activeTab==='users' && (
        <div className="space-y-5">
          {!isAdmin && (
            <div className="bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-xl p-4 flex items-center gap-3">
              <AlertTriangle className="w-5 h-5 text-amber-600 flex-shrink-0"/>
              <p className="text-sm font-medium text-amber-800 dark:text-amber-200">
                User management requires the Admin role. Contact your system administrator.
              </p>
            </div>
          )}
          <SectionCard
            title="Platform Users"
            subtitle="Manage user accounts and access levels"
            action={isAdmin ? <><UserPlus className="w-3.5 h-3.5 mr-1 inline"/>New User</> : null}
            onAction={()=>setShowUserModal(true)}>
            {usersLoading ? (
              <div className="space-y-2">{Array.from({length:4},(_,i)=><div key={i} className="h-14 bg-gray-100 dark:bg-slate-700 rounded-lg animate-pulse"/>)}</div>
            ) : users.length === 0 ? (
              <p className="text-sm text-gray-400 text-center py-8">
                {isAdmin ? 'No users found. Create your first user above.' : 'User list requires Admin role.'}
              </p>
            ) : (
              <div className="space-y-2">
                {users.map(u => (
                  <div key={u.id} className={`flex items-center gap-4 p-3 rounded-xl border ${
                    u.id===user?.id
                      ? 'border-blue-200 dark:border-blue-800 bg-blue-50 dark:bg-blue-900/10'
                      : 'border-gray-100 dark:border-slate-700'}`}>
                    <div className="w-9 h-9 rounded-full bg-blue-600 flex items-center justify-center flex-shrink-0">
                      <span className="text-white text-sm font-bold">{u.name?.[0]?.toUpperCase()}</span>
                    </div>
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <p className="text-sm font-semibold text-gray-900 dark:text-white">{u.name}</p>
                        {u.id===user?.id && <span className="text-[10px] font-bold text-blue-600 dark:text-blue-400 bg-blue-100 dark:bg-blue-900/40 px-1.5 py-0.5 rounded">YOU</span>}
                      </div>
                      <p className="text-xs text-gray-500 dark:text-slate-400">{u.email}</p>
                    </div>
                    <Badge variant={ROLES[u.role]?.color||'default'} size="sm">{ROLES[u.role]?.label||u.role}</Badge>
                    <Badge variant={u.active===false?'danger':'success'} size="sm">{u.active===false?'Inactive':'Active'}</Badge>
                    {isAdmin && u.id!==user?.id && (
                      <div className="flex gap-1 flex-shrink-0">
                        <button onClick={()=>setEditUser(u)} className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>setDeleteUser(u)} className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </SectionCard>
        </div>
      )}

      {/* ── Platform Config ───────────────────────────────── */}
      {activeTab==='platform' && (
        <div className="space-y-5">
          <SectionCard title="Organisation" subtitle="Core platform identity settings">
            <div className="grid grid-cols-2 gap-4">
              <FormField label="Organisation Name" value={platformForm.org_name} onChange={v=>setPlatformForm(p=>({...p,org_name:v}))} name="pf_org"/>
              <FormField label="Timezone" value={platformForm.timezone} onChange={v=>setPlatformForm(p=>({...p,timezone:v}))}
                type="select" options={['America/New_York','America/Chicago','America/Denver','America/Los_Angeles','UTC','Europe/London','Europe/Paris','Asia/Tokyo']} name="pf_tz"/>
              <FormField label="Date Format" value={platformForm.date_format} onChange={v=>setPlatformForm(p=>({...p,date_format:v}))}
                type="select" options={['MM/DD/YYYY','DD/MM/YYYY','YYYY-MM-DD']} name="pf_df"/>
              <FormField label="Currency" value={platformForm.currency} onChange={v=>setPlatformForm(p=>({...p,currency:v}))}
                type="select" options={['USD','EUR','GBP','CAD','AUD','JPY']} name="pf_cur"/>
            </div>
          </SectionCard>
          <SectionCard title="Numbering Sequences" subtitle="Auto-generated record ID prefixes">
            <div className="grid grid-cols-3 gap-4">
              <FormField label="Work Order Prefix" value={platformForm.work_order_prefix} onChange={v=>setPlatformForm(p=>({...p,work_order_prefix:v}))} name="pf_wo" placeholder="WO"/>
              <FormField label="Purchase Order Prefix" value={platformForm.po_prefix} onChange={v=>setPlatformForm(p=>({...p,po_prefix:v}))} name="pf_po" placeholder="PO"/>
              <FormField label="Service Request Prefix" value={platformForm.sr_prefix} onChange={v=>setPlatformForm(p=>({...p,sr_prefix:v}))} name="pf_sr" placeholder="SR"/>
            </div>
            <div className="mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs text-gray-500">
              Next WO: <strong>WO-2026-00042</strong> · Next PO: <strong>PO-2026-00017</strong> · Next SR: <strong>SR-2026-00089</strong>
            </div>
          </SectionCard>
          <SectionCard title="Notifications" subtitle="System-wide alert configuration">
            <div className="grid grid-cols-2 gap-4">
              <div className="col-span-2">
                <FormField label="System Notification Email" value={platformForm.notification_email} onChange={v=>setPlatformForm(p=>({...p,notification_email:v}))} type="email" name="pf_ne" placeholder="alerts@yourorg.com"/>
              </div>
              <FormField label="PM Advance Notice (days)" value={platformForm.pm_advance_days} onChange={v=>setPlatformForm(p=>({...p,pm_advance_days:v}))} type="number" name="pf_pm" placeholder="14"/>
            </div>
          </SectionCard>
          <div className="flex justify-end">
            <button onClick={savePlatform} className="px-6 py-2.5 bg-blue-600 text-white text-sm font-medium rounded-lg hover:bg-blue-700 flex items-center gap-2 transition-colors">
              {platformSaved ? <><Check className="w-4 h-4"/>Saved!</> : 'Save Platform Settings'}
            </button>
          </div>
        </div>
      )}

      {/* ── Security Status ───────────────────────────────── */}
      {activeTab==='security' && (
        <div className="space-y-5">
          <MfaSetupCard />
          <SectionCard title="Security Feature Matrix" subtitle="Current security posture of the platform">
            <div className="space-y-2">
              {SECURITY_FEATURES.map(f => (
                <div key={f.name} className="flex items-center justify-between py-2.5 border-b border-gray-100 dark:border-slate-700 last:border-0">
                  <span className="text-sm text-gray-700 dark:text-slate-300">{f.name}</span>
                  <Badge variant={f.status==='enabled'?'success':f.status==='infrastructure'?'primary':'default'} size="sm">
                    {f.status==='enabled'?'Active':f.status==='infrastructure'?'Infra':'Planned'}
                  </Badge>
                </div>
              ))}
            </div>
          </SectionCard>
        </div>
      )}

      {/* ── Audit Log ─────────────────────────────────────── */}
      {activeTab==='audit' && (
        <SectionCard title="Audit Log" subtitle="All system actions with user attribution and IP address">
          <div className="flex items-center gap-3 mb-4">
            <div className="relative flex-1">
              <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-gray-400"/>
              <input value={auditSearch} onChange={e=>setAuditSearch(e.target.value)}
                placeholder="Search user, module, action…"
                className="w-full pl-8 pr-8 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500"/>
              {auditSearch && <button onClick={()=>setAuditSearch('')} className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
            </div>
            <button onClick={()=>refetchAudit()} className="px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700 flex items-center gap-1.5 text-gray-600 dark:text-slate-400">
              <RefreshCw className="w-3.5 h-3.5"/>Refresh
            </button>
            <button onClick={exportAuditCSV} className="px-3 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
              <Download className="w-3.5 h-3.5"/>Export CSV
            </button>
          </div>
          <div className="overflow-x-auto rounded-lg border border-gray-200 dark:border-slate-700">
            <table className="w-full text-sm" aria-label="Audit log">
              <thead className="bg-gray-50 dark:bg-slate-700">
                <tr>
                  {['Timestamp','User','Role','Action','Module','Details','IP'].map(h => (
                    <th key={h} scope="col" className="px-3 py-2.5 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider whitespace-nowrap">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
                {auditLoading ? (
                  <tr><td colSpan={7} className="px-3 py-8 text-center text-gray-400 text-sm">Loading audit log…</td></tr>
                ) : logs.length===0 ? (
                  <tr><td colSpan={7} className="px-3 py-10 text-center text-gray-400 text-sm">No audit entries yet.</td></tr>
                ) : logs
                    .filter(e => !auditSearch || [e.user_name,e.module,e.action,e.details].some(v=>v?.toLowerCase().includes(auditSearch.toLowerCase())))
                    .map(e => (
                  <tr key={e.id} className="hover:bg-gray-50 dark:hover:bg-slate-700/50">
                    <td className="px-3 py-2 text-xs text-gray-500 whitespace-nowrap">{new Date(e.created_at).toLocaleString()}</td>
                    <td className="px-3 py-2 text-xs font-medium text-gray-900 dark:text-white">{e.user_name||'—'}</td>
                    <td className="px-3 py-2 text-xs text-gray-500 capitalize">{e.user_role?.replace(/_/g,' ')||'—'}</td>
                    <td className="px-3 py-2">
                      <Badge variant={e.action==='delete'?'danger':e.action==='create'?'success':e.action==='login'?'primary':e.action==='approve'?'success':'default'} size="sm">{e.action}</Badge>
                    </td>
                    <td className="px-3 py-2 text-xs text-gray-500">{e.module}</td>
                    <td className="px-3 py-2 text-xs text-gray-500 max-w-[200px] truncate">{e.details||'—'}</td>
                    <td className="px-3 py-2 text-xs text-gray-400 font-mono">{e.ip_address||'—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}


      {/* ── API Keys ───────────────────────────────────────── */}
      {activeTab==='apikeys' && (
        <div className="space-y-5">
          {/* New key revealed modal */}
          {newKey && (
            <div className="p-4 bg-emerald-50 dark:bg-emerald-900/20 border border-emerald-300 dark:border-emerald-700 rounded-xl space-y-3">
              <div className="flex items-start gap-3">
                <CheckCircle className="w-5 h-5 text-emerald-600 dark:text-emerald-400 flex-shrink-0 mt-0.5"/>
                <div>
                  <p className="text-sm font-semibold text-emerald-800 dark:text-emerald-200">API key created — copy it now</p>
                  <p className="text-xs text-emerald-700 dark:text-emerald-300 mt-0.5">This key will not be shown again.</p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <code className="flex-1 px-3 py-2 bg-white dark:bg-slate-900 border border-emerald-300 dark:border-emerald-700 rounded-lg text-xs font-mono text-gray-800 dark:text-white break-all">
                  {newKey}
                </code>
                <button onClick={() => { navigator.clipboard?.writeText(newKey).then(() => toast('API key copied to clipboard', 'success')).catch(() => toast('Failed to copy', 'error')); }}
                  className="flex-shrink-0 px-3 py-2 bg-emerald-600 hover:bg-emerald-700 text-white text-xs rounded-lg transition-colors flex items-center gap-1.5">
                  <Copy className="w-3.5 h-3.5"/>Copy
                </button>
              </div>
              <button onClick={() => setNewKey(null)}
                className="text-xs text-emerald-600 dark:text-emerald-400 hover:underline">
                I've copied the key — dismiss
              </button>
            </div>
          )}

          <SectionCard
            title="Your API Keys"
            subtitle={`${(apiKeysData?.data||[]).filter(k=>!k.revoked_at).length} active key(s) · max 10 per user`}
            action={keyFormOpen ? null : <><Plus className="w-3 h-3"/>New API Key</>}
            onAction={() => setKeyFormOpen(true)}
          >
            {/* Create form */}
            {keyFormOpen && (
              <div className="mb-5 p-4 bg-gray-50 dark:bg-slate-900 border border-gray-200 dark:border-slate-700 rounded-xl space-y-4">
                <p className="text-sm font-medium text-gray-800 dark:text-white">Create New API Key</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="apikey-name" className="block text-xs text-gray-500 dark:text-slate-400 mb-1">Key Name *</label>
                    <input
                      id="apikey-name"
                      type="text" placeholder="e.g. CI/CD Pipeline, Dashboard App"
                      value={keyForm.name}
                      onChange={e => setKeyForm(f => ({...f, name: e.target.value}))}
                      className="w-full px-3 py-2 text-sm border border-gray-300 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
                    />
                  </div>
                  <div>
                    <label htmlFor="apikey-expires" className="block text-xs text-gray-500 dark:text-slate-400 mb-1">Expires (optional)</label>
                    <input
                      id="apikey-expires"
                      type="date" value={keyForm.expires_at}
                      min={new Date().toISOString().slice(0,10)}
                      onChange={e => setKeyForm(f => ({...f, expires_at: e.target.value}))}
                      className="w-full px-3 py-2 text-sm border border-gray-300 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
                    />
                  </div>
                </div>
                <div>
                  <label className="block text-xs text-gray-500 dark:text-slate-400 mb-2">Scopes *</label>
                  <div className="flex gap-3">
                    {['read','write','admin'].map(scope => (
                      <label key={scope} className="flex items-center gap-1.5 cursor-pointer">
                        <input type="checkbox"
                          checked={keyForm.scopes.includes(scope)}
                          onChange={e => setKeyForm(f => ({
                            ...f,
                            scopes: e.target.checked
                              ? [...f.scopes, scope]
                              : f.scopes.filter(s => s !== scope)
                          }))}
                          className="w-4 h-4 accent-blue-600"
                        />
                        <span className="text-sm capitalize text-gray-700 dark:text-slate-300">{scope}</span>
                      </label>
                    ))}
                  </div>
                </div>
                <div className="flex gap-2">
                  <button
                    onClick={() => createKeyM.mutate({ ...keyForm, expires_at: keyForm.expires_at || null })}
                    disabled={!keyForm.name.trim() || keyForm.scopes.length === 0 || createKeyM.isPending}
                    className="px-4 py-2 text-sm bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white rounded-lg transition-colors flex items-center gap-2">
                    {createKeyM.isPending ? <><RefreshCw className="w-3.5 h-3.5 animate-spin"/>Creating…</> : <><Key className="w-3.5 h-3.5"/>Create Key</>}
                  </button>
                  <button onClick={() => setKeyFormOpen(false)}
                    className="px-4 py-2 text-sm border border-gray-300 dark:border-slate-600 text-gray-700 dark:text-slate-300 rounded-lg hover:bg-gray-100 dark:hover:bg-slate-700">
                    Cancel
                  </button>
                </div>
              </div>
            )}

            {apiKeysLoading ? (
              <div className="flex items-center justify-center py-10 text-gray-400">
                <RefreshCw className="w-5 h-5 animate-spin mr-2"/>Loading keys…
              </div>
            ) : (apiKeysData?.data||[]).length === 0 ? (
              <div className="text-center py-10 text-gray-400">
                <Key className="w-8 h-8 mx-auto mb-2 opacity-30"/>
                <p className="text-sm">No API keys yet</p>
                <p className="text-xs mt-1">Create a key to authenticate programmatic access to FacilityHub Pro.</p>
              </div>
            ) : (
              <div className="space-y-2">
                {(apiKeysData?.data||[]).map(key => (
                  <div key={key.id}
                    className={`p-4 rounded-xl border flex items-start justify-between gap-4 ${
                      key.revoked_at
                        ? 'bg-gray-50 dark:bg-slate-900/50 border-gray-100 dark:border-slate-800 opacity-50'
                        : 'bg-white dark:bg-slate-800 border-gray-200 dark:border-slate-700'
                    }`}>
                    <div className="space-y-1 min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-medium text-sm text-gray-900 dark:text-white">{key.name}</span>
                        {key.revoked_at && (
                          <span className="text-[10px] font-bold uppercase tracking-wide text-red-500 bg-red-50 dark:bg-red-900/20 px-1.5 py-0.5 rounded">Revoked</span>
                        )}
                        {key.expires_at && new Date(key.expires_at) < new Date() && !key.revoked_at && (
                          <span className="text-[10px] font-bold uppercase tracking-wide text-amber-500 bg-amber-50 dark:bg-amber-900/20 px-1.5 py-0.5 rounded">Expired</span>
                        )}
                        {(key.scopes||[]).map(s => (
                          <span key={s} className="text-[10px] font-medium bg-blue-50 dark:bg-blue-900/20 text-blue-700 dark:text-blue-300 px-1.5 py-0.5 rounded capitalize">{s}</span>
                        ))}
                      </div>
                      <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-gray-400">
                        <span>Prefix: <code className="font-mono">{key.key_prefix}…</code></span>
                        {key.last_used_at && <span>Last used: {new Date(key.last_used_at).toLocaleDateString()}</span>}
                        {key.expires_at && <span>Expires: {new Date(key.expires_at).toLocaleDateString()}</span>}
                        <span>Created: {new Date(key.created_at).toLocaleDateString()}</span>
                      </div>
                    </div>
                    {!key.revoked_at && (
                      <button
                        onClick={() => setRevokeKey(key)}
                        className="flex-shrink-0 px-3 py-1.5 text-xs text-red-600 hover:bg-red-50 dark:hover:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg transition-colors flex items-center gap-1.5">
                        <X className="w-3 h-3"/>Revoke
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </SectionCard>

          <SectionCard title="Usage" subtitle="Authenticating with API keys">
            <div className="space-y-3 text-sm text-gray-600 dark:text-slate-400">
              <p>Include your API key in the <code className="px-1.5 py-0.5 bg-gray-100 dark:bg-slate-700 rounded text-gray-800 dark:text-white text-xs font-mono">Authorization</code> header:</p>
              <div className="bg-gray-900 rounded-lg p-3 font-mono text-xs text-gray-100 overflow-x-auto">
                <span className="text-gray-500"># Bearer token (JWT from /api/auth/login)</span><br/>
                <span className="text-green-400">Authorization</span>: Bearer eyJhbGciOiJ...<br/><br/>
                <span className="text-gray-500"># API key (from this page)</span><br/>
                <span className="text-green-400">X-API-Key</span>: fhp_a1b2c3d4...
              </div>
              <p className="text-xs">API keys support the <code className="font-mono">X-API-Key</code> header. Scopes: <strong className="text-gray-800 dark:text-white">read</strong> (GET), <strong className="text-gray-800 dark:text-white">write</strong> (POST/PATCH/DELETE), <strong className="text-gray-800 dark:text-white">admin</strong> (user management).</p>
            </div>
          </SectionCard>
        </div>
      )}


      {/* ── Two-Factor Authentication ───────────────────────── */}
      {activeTab==='mfa' && (
        <MfaTab/>
      )}

      {/* ── Billing & Plan ─────────────────────────────────── */}
      {activeTab==='billing' && (
        <div className="space-y-5" role="tabpanel" id="tabpanel-billing" aria-labelledby="tab-billing">
          {/* Current subscription status */}
          {isAdminOrFM && (
            <SectionCard title="Current Subscription" subtitle="Your organization's active plan and billing status"
              action={billingSubscription?.billing_status === 'active' ? 'Manage Billing' : null}
              onAction={handleBillingPortal}>
              {billingLoading ? (
                <p className="text-sm text-gray-400">Loading subscription…</p>
              ) : billingSubscription ? (
                <div className="space-y-3">
                  <div className="flex items-center gap-3">
                    <span className="text-2xl font-bold text-gray-900 dark:text-white capitalize">
                      {billingSubscription.display_name || billingSubscription.plan}
                    </span>
                    <span className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${
                      billingSubscription.billing_status === 'active'   ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300' :
                      billingSubscription.billing_status === 'trialing' ? 'bg-blue-100 text-blue-700 dark:bg-blue-900/40 dark:text-blue-300' :
                      billingSubscription.billing_status === 'past_due' ? 'bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300' :
                      'bg-gray-100 text-gray-600 dark:bg-slate-700 dark:text-slate-300'
                    }`}>{billingSubscription.billing_status?.replace('_',' ')}</span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-sm">
                    <div><span className="text-gray-500 dark:text-slate-400">Seats used</span>
                      <p className="font-semibold text-gray-900 dark:text-white">{billingSubscription.active_seats} / {billingSubscription.seat_limit === 9999 ? '∞' : billingSubscription.seat_limit}</p></div>
                    {billingSubscription.current_period_end && (
                      <div><span className="text-gray-500 dark:text-slate-400">Renews</span>
                        <p className="font-semibold text-gray-900 dark:text-white">{new Date(billingSubscription.current_period_end).toLocaleDateString()}</p></div>
                    )}
                    {billingSubscription.trial_ends_at && billingSubscription.billing_status === 'trialing' && (
                      <div><span className="text-gray-500 dark:text-slate-400">Trial ends</span>
                        <p className="font-semibold text-amber-600">{new Date(billingSubscription.trial_ends_at).toLocaleDateString()}</p></div>
                    )}
                    {billingSubscription.payment_method_brand && (
                      <div><span className="text-gray-500 dark:text-slate-400">Payment</span>
                        <p className="font-semibold text-gray-900 dark:text-white capitalize">{billingSubscription.payment_method_brand} ••••{billingSubscription.payment_method_last4}</p></div>
                    )}
                  </div>
                  {billingSubscription.billing_status === 'active' && (
                    <button onClick={handleBillingPortal}
                      className="mt-2 inline-flex items-center gap-1.5 text-xs text-blue-600 dark:text-blue-400 hover:underline font-medium">
                      <ExternalLink className="w-3.5 h-3.5" />Manage invoices &amp; payment method
                    </button>
                  )}
                </div>
              ) : (
                <p className="text-sm text-gray-500 dark:text-slate-400">No subscription data found. Select a plan below to get started.</p>
              )}
            </SectionCard>
          )}

          {/* Plan selector */}
          <SectionCard title="Available Plans" subtitle="Choose the plan that fits your organization">
            <div className="mb-4 flex items-center gap-3">
              <span className="text-sm text-gray-600 dark:text-slate-400">Billing cycle:</span>
              <div className="flex rounded-lg border border-gray-200 dark:border-slate-600 overflow-hidden text-sm">
                {['month','year'].map(i => (
                  <button key={i} onClick={()=>setBillingInterval(i)}
                    className={`px-4 py-1.5 font-medium transition-colors ${billingInterval===i
                      ? 'bg-blue-600 text-white'
                      : 'text-gray-600 dark:text-slate-300 hover:bg-gray-50 dark:hover:bg-slate-700'}`}>
                    {i === 'month' ? 'Monthly' : 'Annual (save ~17%)'}
                  </button>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
              {billingPlans.map(plan => {
                const isCurrent = billingSubscription?.plan === plan.plan;
                const price = billingInterval === 'year' ? plan.price_yearly_usd : plan.price_monthly_usd;
                const isEnterprise = plan.plan === 'enterprise';
                const features = Array.isArray(plan.features) ? plan.features : JSON.parse(plan.features || '[]');
                return (
                  <div key={plan.plan} className={`rounded-xl border p-4 flex flex-col gap-3 transition-shadow ${
                    isCurrent ? 'border-blue-500 ring-2 ring-blue-500/20 bg-blue-50/50 dark:bg-blue-900/10' :
                    'border-gray-200 dark:border-slate-700 hover:shadow-md'}`}>
                    <div>
                      <p className="text-xs font-semibold text-blue-600 dark:text-blue-400 uppercase tracking-wide">{plan.plan}</p>
                      <h3 className="text-lg font-bold text-gray-900 dark:text-white">{plan.display_name}</h3>
                      {isEnterprise ? (
                        <p className="text-sm font-semibold text-gray-600 dark:text-slate-300 mt-1">Custom pricing</p>
                      ) : price !== null ? (
                        <p className="text-sm text-gray-600 dark:text-slate-300 mt-1">
                          <span className="text-2xl font-bold text-gray-900 dark:text-white">${price}</span>
                          <span className="text-xs ml-1">/{billingInterval === 'year' ? 'yr' : 'mo'}</span>
                        </p>
                      ) : null}
                    </div>
                    <ul className="space-y-1.5 flex-1">
                      {features.map((f, i) => (
                        <li key={i} className="flex items-start gap-1.5 text-xs text-gray-600 dark:text-slate-400">
                          <CheckCircle className="w-3.5 h-3.5 text-emerald-500 flex-shrink-0 mt-0.5" aria-hidden="true"/>
                          {f}
                        </li>
                      ))}
                    </ul>
                    {isAdminOrFM && (
                      isCurrent ? (
                        <span className="text-center text-xs font-semibold text-blue-600 dark:text-blue-400 py-1.5">Current plan</span>
                      ) : isEnterprise ? (
                        <a href="mailto:sales@facilityhubpro.com"
                          className="text-center text-xs font-semibold text-gray-700 dark:text-slate-300 border border-gray-300 dark:border-slate-600 rounded-lg py-1.5 hover:bg-gray-50 dark:hover:bg-slate-700 transition-colors">
                          Contact Sales
                        </a>
                      ) : (
                        <button onClick={() => handleUpgrade(plan.plan)} disabled={checkoutLoading}
                          className="w-full py-1.5 text-xs font-semibold bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 transition-colors">
                          {checkoutLoading ? 'Redirecting…' : 'Upgrade'}
                        </button>
                      )
                    )}
                  </div>
                );
              })}
            </div>
          </SectionCard>

          {!isAdminOrFM && (
            <p className="text-sm text-gray-500 dark:text-slate-400 text-center py-4">
              Billing management requires Admin or Facility Manager role.
            </p>
          )}
        </div>
      )}

      {/* ── Modals ─────────────────────────────────────────── */}
      <Modal isOpen={showUserModal} onClose={()=>setShowUserModal(false)} title="Create New User" size="md">
        <UserModal user={null} onClose={()=>setShowUserModal(false)} onSave={form=>createUserM.mutate(form)} saving={createUserM.isPending}/>
      </Modal>
      <Modal isOpen={!!editUser} onClose={()=>setEditUser(null)} title={`Edit: ${editUser?.name}`} size="md">
        {editUser && <UserModal user={editUser} onClose={()=>setEditUser(null)} onSave={form=>editUserM.mutate({id:editUser.id,data:form})} saving={editUserM.isPending}/>}
      </Modal>
      <ConfirmDialog
        isOpen={!!deleteUser} onClose={()=>setDeleteUser(null)}
        onConfirm={()=>deleteUserM.mutate(deleteUser?.id)}
        title="Delete User"
        message={`Delete user "${deleteUser?.name}" (${deleteUser?.email})? They will lose all access immediately. This cannot be undone.`}/>
      <ConfirmDialog
        isOpen={revokeAllConfirm} onClose={()=>setRevokeAllConfirm(false)}
        onConfirm={()=>revokeAllM.mutate()}
        title="Sign Out All Other Devices"
        message="This will immediately invalidate all sessions except your current one. Any other logged-in devices will be signed out on their next request."/>
      <ConfirmDialog
        isOpen={!!revokeKey} onClose={()=>setRevokeKey(null)}
        onConfirm={()=>revokeKeyM.mutate(revokeKey?.id)}
        title="Revoke API Key"
        message={`Revoke key "${revokeKey?.name}" (${revokeKey?.key_prefix}…)? Any integration using this key will stop working immediately.`}/>
    </div>
  );
}
