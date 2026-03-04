import { Component } from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

/**
 * FacilityHub Pro — Global Error Boundary
 * Catches any unhandled render errors and shows a recovery screen
 * instead of a blank white page.
 */
export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null, errorInfo: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    this.setState({ errorInfo });
    // Forward to any external error tracker (e.g. Sentry) when configured
    if (typeof window.__FH_REPORT_ERROR === 'function') {
      window.__FH_REPORT_ERROR(error, errorInfo);
    }
    if (import.meta.env.DEV) {
      console.error('[FacilityHub ErrorBoundary]', error, errorInfo);
    }
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null, errorInfo: null });
  };

  render() {
    if (!this.state.hasError) return this.props.children;

    const isDev = import.meta.env.DEV;

    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center p-6">
        <div className="max-w-lg w-full bg-slate-900 border border-red-500/30 rounded-2xl p-8 text-center shadow-2xl">
          <div className="flex justify-center mb-4">
            <div className="p-4 bg-red-500/10 rounded-full">
              <AlertTriangle className="w-10 h-10 text-red-400" />
            </div>
          </div>
          <h1 className="text-xl font-bold text-white mb-2">Something went wrong</h1>
          <p className="text-slate-400 text-sm mb-6">
            An unexpected error occurred in this module. Your data is safe.
            Try refreshing the page or return to the dashboard.
          </p>

          {isDev && this.state.error && (
            <details className="text-left mb-6 bg-slate-800 rounded-lg p-4 text-xs text-red-300 font-mono overflow-auto max-h-48">
              <summary className="cursor-pointer text-slate-400 mb-2 font-sans text-sm">
                Error details (dev only)
              </summary>
              <p className="font-bold">{this.state.error.toString()}</p>
              <pre className="mt-2 whitespace-pre-wrap opacity-70">
                {this.state.errorInfo?.componentStack}
              </pre>
            </details>
          )}

          <div className="flex gap-3 justify-center">
            <button
              onClick={this.handleReset}
              className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium rounded-lg transition-colors"
            >
              <RefreshCw className="w-4 h-4" />
              Try again
            </button>
            <a
              href="/dashboard"
              className="px-4 py-2 bg-slate-700 hover:bg-slate-600 text-white text-sm font-medium rounded-lg transition-colors"
            >
              Go to Dashboard
            </a>
          </div>
        </div>
      </div>
    );
  }
}
