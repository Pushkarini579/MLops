import React from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error('ErrorBoundary caught an error:', error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="neu-card m-6 rounded-3xl p-8 text-[#14213D]">
          <div className="flex items-start gap-4">
            <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-[#FDECEE] text-[#F16B7A]">
              <AlertCircle className="h-6 w-6" />
            </div>
            <div className="flex-1">
              <h3 className="text-base font-bold text-[#14213D]">
                Something went wrong rendering this view
              </h3>
              <p className="mt-1 text-xs text-[#526581] font-mono whitespace-pre-wrap">
                {this.state.error?.message || 'Unknown view render error'}
              </p>
              <button
                onClick={() => {
                  this.setState({ hasError: false, error: null });
                  window.location.reload();
                }}
                className="mt-4 inline-flex items-center gap-2 rounded-xl bg-[#2878E5] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#1E6FD9] cursor-pointer"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Reload View</span>
              </button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
