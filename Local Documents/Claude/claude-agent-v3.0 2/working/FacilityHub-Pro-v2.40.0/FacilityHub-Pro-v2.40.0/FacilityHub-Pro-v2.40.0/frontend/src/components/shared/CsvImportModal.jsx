/**
 * CsvImportModal — reusable CSV upload + results viewer
 *
 * Props:
 *   isOpen    {boolean}
 *   onClose   {() => void}
 *   type      {'assets'|'workorders'}
 *   onSuccess {(result) => void}
 */
import { useState, useRef } from 'react';
import FocusTrap from 'focus-trap-react';
import { Upload, Download, X, CheckCircle, AlertTriangle, RefreshCw, FileText } from 'lucide-react';
import { importApi } from '../../api/client';

export default function CsvImportModal({ isOpen, onClose, type, onSuccess }) {
  const [file,     setFile]     = useState(null);
  const [dragging, setDragging] = useState(false);
  const [loading,  setLoading]  = useState(false);
  const [result,   setResult]   = useState(null);   // import result from server
  const [error,    setError]    = useState('');
  const [progress, setProgress] = useState(0);
  const fileRef = useRef(null);

  if (!isOpen) return null;

  const label = type === 'assets' ? 'Assets' : 'Work Orders';

  const reset = () => {
    setFile(null); setResult(null); setError(''); setProgress(0);
  };

  const handleClose = () => { reset(); onClose(); };

  const ALLOWED_CSV_TYPES = ['text/csv', 'text/plain', 'application/vnd.ms-excel', 'application/csv', ''];
  const handleFile = (f) => {
    if (!f) return;
    if (!f.name.endsWith('.csv')) { setError('Only .csv files are accepted'); return; }
    // LOW-SEC FIX: Validate MIME type in addition to extension
    if (f.type && !ALLOWED_CSV_TYPES.includes(f.type)) { setError('Invalid file type. Please select a CSV file.'); return; }
    if (f.size > 5 * 1024 * 1024) { setError('File too large. Maximum 5MB.'); return; }
    setError(''); setFile(f); setResult(null);
  };

  const handleDrop = (e) => {
    e.preventDefault(); setDragging(false);
    handleFile(e.dataTransfer.files[0]);
  };

  const handleDownloadTemplate = async () => {
    try {
      const res = await importApi.downloadTemplate(type);
      const url = URL.createObjectURL(new Blob([res.data], { type: 'text/csv' }));
      Object.assign(document.createElement('a'), {
        href: url, download: `${type}-import-template.csv`,
      }).click();
      URL.revokeObjectURL(url);
    } catch {
      setError('Failed to download template');
    }
  };

  const handleImport = async () => {
    if (!file) return;
    setLoading(true); setError(''); setProgress(0);
    try {
      const res = await importApi.uploadCSV(type, file, (e) => {
        if (e.total) setProgress(Math.round((e.loaded / e.total) * 100));
      });
      setResult(res.data);
      if (res.data.imported > 0 && onSuccess) onSuccess(res.data);
    } catch (e) {
      const msg = e.response?.data?.error || e.response?.data?.message || 'Upload failed';
      setError(msg);
      if (e.response?.data?.errors) {
        setResult({ imported: 0, skipped: e.response.data.errors?.length || 0, errors: e.response.data.errors || [] });
      }
    } finally {
      setLoading(false); setProgress(0);
    }
  };

  return (
    <FocusTrap focusTrapOptions={{ allowOutsideClick: false, escapeDeactivates: true, onDeactivate: handleClose }}>
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="presentation"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="csv-import-title"
        className="bg-white dark:bg-slate-800 rounded-2xl shadow-2xl w-full max-w-xl border border-gray-200 dark:border-slate-700"
      >
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-gray-200 dark:border-slate-700">
          <div>
            <h2 id="csv-import-title" className="font-bold text-gray-900 dark:text-white">Import {label}</h2>
            <p className="text-xs text-gray-400 dark:text-slate-500 mt-0.5">Upload a CSV file to bulk-import {label.toLowerCase()}</p>
          </div>
          <button
            onClick={handleClose}
            className="p-1.5 text-gray-400 hover:text-gray-600 dark:hover:text-white rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-500"
            aria-label="Close import dialog"
          >
            <X className="w-5 h-5" aria-hidden="true"/>
          </button>
        </div>

        <div className="p-6 space-y-5">
          {/* Template download */}
          <div className="flex items-center justify-between p-3 bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-xl">
            <div className="flex items-center gap-2 text-sm text-blue-700 dark:text-blue-300">
              <FileText className="w-4 h-4 flex-shrink-0"/>
              <span>Download the CSV template to see required columns and format.</span>
            </div>
            <button onClick={handleDownloadTemplate}
              className="flex-shrink-0 flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg transition-colors">
              <Download className="w-3.5 h-3.5"/>Template
            </button>
          </div>

          {/* Drop zone */}
          {!result && (
            <div
              role="button"
              tabIndex={0}
              aria-label={file ? `Selected: ${file.name}. Click to choose a different file` : 'Drop a CSV file here, or click to browse'}
              onDragOver={e => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileRef.current?.click()}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileRef.current?.click(); } }}
              className={`relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all ${
                dragging
                  ? 'border-blue-500 bg-blue-50 dark:bg-blue-900/20'
                  : file
                    ? 'border-emerald-400 bg-emerald-50 dark:bg-emerald-900/20'
                    : 'border-gray-300 dark:border-slate-600 hover:border-blue-400 hover:bg-gray-50 dark:hover:bg-slate-700/40'
              }`}>
              <input ref={fileRef} type="file" accept=".csv" className="hidden"
                onChange={e => handleFile(e.target.files[0])}/>
              {file ? (
                <div className="space-y-1">
                  <CheckCircle className="w-8 h-8 text-emerald-500 mx-auto"/>
                  <p className="font-medium text-sm text-gray-800 dark:text-white">{file.name}</p>
                  <p className="text-xs text-gray-400">{(file.size / 1024).toFixed(1)} KB</p>
                  <button onClick={e => { e.stopPropagation(); reset(); }}
                    className="text-xs text-blue-600 hover:underline mt-1">Choose different file</button>
                </div>
              ) : (
                <div className="space-y-2">
                  <Upload className="w-8 h-8 text-gray-400 mx-auto"/>
                  <p className="text-sm font-medium text-gray-700 dark:text-slate-300">
                    Drop CSV here or <span className="text-blue-600">browse</span>
                  </p>
                  <p className="text-xs text-gray-400">Max 5MB · Max 1000 rows</p>
                </div>
              )}
            </div>
          )}

          {/* Progress bar */}
          {loading && progress > 0 && (
            <div role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}
              aria-label="Upload progress" className="w-full bg-gray-100 dark:bg-slate-700 rounded-full h-2">
              <div className="bg-blue-500 h-2 rounded-full transition-all" style={{ width: `${progress}%` }}/>
            </div>
          )}

          {/* Error */}
          {error && (
            <div className="flex items-start gap-2 p-3 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-700 rounded-xl text-sm text-red-700 dark:text-red-300">
              <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5"/>
              <span>{error}</span>
            </div>
          )}

          {/* Results */}
          {result && (
            <div className="space-y-3">
              <div className="flex gap-3">
                <div className="flex-1 p-3 bg-emerald-50 dark:bg-emerald-900/20 border border-emerald-200 dark:border-emerald-700 rounded-xl text-center">
                  <div className="text-2xl font-bold text-emerald-600 dark:text-emerald-400">{result.imported}</div>
                  <div className="text-xs text-emerald-700 dark:text-emerald-300 mt-0.5">Imported</div>
                </div>
                <div className="flex-1 p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-700 rounded-xl text-center">
                  <div className="text-2xl font-bold text-amber-600 dark:text-amber-400">{result.skipped}</div>
                  <div className="text-xs text-amber-700 dark:text-amber-300 mt-0.5">Skipped</div>
                </div>
              </div>

              {result.errors?.length > 0 && (
                <div className="border border-red-200 dark:border-red-800 rounded-xl overflow-hidden">
                  <div className="px-3 py-2 bg-red-50 dark:bg-red-900/20 text-xs font-semibold text-red-700 dark:text-red-300">
                    {result.errors.length} row error{result.errors.length !== 1 ? 's' : ''}
                  </div>
                  <div className="max-h-48 overflow-y-auto divide-y divide-red-100 dark:divide-red-900/20">
                    {result.errors.map((e, i) => (
                      <div key={i} className="px-3 py-2 text-xs">
                        <span className="font-medium text-gray-700 dark:text-slate-300">Row {e.row}</span>
                        {e.asset_tag && <span className="text-gray-400 ml-1">({e.asset_tag})</span>}
                        {e.title && <span className="text-gray-400 ml-1">({e.title})</span>}
                        <ul className="mt-1 space-y-0.5 text-red-600 dark:text-red-400">
                          {e.errors.map((err, j) => <li key={j}>• {err}</li>)}
                        </ul>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <button onClick={reset}
                className="w-full py-2 text-sm border border-gray-300 dark:border-slate-600 text-gray-700 dark:text-slate-300 rounded-xl hover:bg-gray-50 dark:hover:bg-slate-700 transition-colors">
                Import another file
              </button>
            </div>
          )}
        </div>

        {/* Footer */}
        {!result && (
          <div className="flex justify-end gap-2 px-6 py-4 border-t border-gray-200 dark:border-slate-700">
            <button onClick={handleClose}
              className="px-4 py-2 text-sm text-gray-600 dark:text-slate-300 hover:bg-gray-100 dark:hover:bg-slate-700 rounded-lg transition-colors">
              Cancel
            </button>
            <button onClick={handleImport} disabled={!file || loading}
              className="px-4 py-2 text-sm bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white rounded-lg transition-colors flex items-center gap-2">
              {loading
                ? <><RefreshCw className="w-3.5 h-3.5 animate-spin"/>Importing…</>
                : <><Upload className="w-3.5 h-3.5"/>Import {label}</>}
            </button>
          </div>
        )}
      </div>
    </div>
    </FocusTrap>
  );
}
