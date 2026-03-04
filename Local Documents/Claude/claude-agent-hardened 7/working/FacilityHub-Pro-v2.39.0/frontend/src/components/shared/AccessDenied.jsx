import { Shield } from 'lucide-react';
import { useNavigate } from 'react-router-dom';

export default function AccessDenied({ module }) {
  const navigate = useNavigate();
  return (
    <div className="flex items-center justify-center min-h-[60vh]">
      <div className="text-center bg-white dark:bg-slate-800 border border-gray-200 dark:border-slate-700 rounded-xl p-10 max-w-md">
        <Shield className="w-12 h-12 text-red-400 mx-auto mb-4" />
        <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-2">Access Denied</h2>
        <p className="text-sm text-gray-500 dark:text-slate-400 mb-5">
          You do not have permission to access {module ? <strong>{module}</strong> : 'this module'}.
          Contact your system administrator.
        </p>
        <button onClick={() => navigate('/dashboard')} className="px-5 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 text-sm font-medium">
          Return to Dashboard
        </button>
      </div>
    </div>
  );
}
