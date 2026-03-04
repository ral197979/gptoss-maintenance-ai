import { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
export default function NotFound() {
  const navigate = useNavigate();
  useEffect(() => { document.title = 'Page Not Found — FacilityHub Pro'; }, []);
  return (
    <div className="flex items-center justify-center h-screen bg-gray-100 dark:bg-slate-950">
      <div className="text-center">
        <h1 className="text-6xl font-bold text-gray-300 dark:text-slate-600 mb-4">404</h1>
        <p className="text-xl text-gray-600 dark:text-slate-400 mb-6">Page not found</p>
        <button onClick={() => navigate('/dashboard')} className="px-5 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700">Go to Dashboard</button>
      </div>
    </div>
  );
}
