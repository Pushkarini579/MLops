import React from 'react';
import { RefreshCw } from 'lucide-react';

export default function Header({
  title,
  onRefresh,
  isRefreshing,
  backendHealthy,
}) {
  return (
    <header className="flex h-16 items-center justify-between px-8 pt-4">
      <div>
        <h2 className="text-xl font-bold tracking-tight text-[#14213D]">{title}</h2>
      </div>

      <div className="flex items-center gap-3">
        {/* Backend Connectivity Status Pill */}
        <div className="neu-pill flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-semibold text-[#526581]">
          <span
            className={`h-2 w-2 rounded-full ${
              backendHealthy ? 'bg-[#20B981]' : 'bg-[#F16B7A]'
            }`}
          />
          <span className="tracking-tight">
            {backendHealthy ? 'Backend Connected' : 'Backend Offline'}
          </span>
        </div>

        {/* Real Refresh Control */}
        <button
          onClick={onRefresh}
          disabled={isRefreshing}
          className="neu-pill flex h-8 w-8 items-center justify-center rounded-full text-[#526581] transition-all hover:text-[#14213D] hover:scale-105 active:scale-95 disabled:opacity-50 cursor-pointer"
          title="Refresh live status"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isRefreshing ? 'animate-spin' : ''}`} />
        </button>
      </div>
    </header>
  );
}
