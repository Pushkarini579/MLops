import React from 'react';
import {
  Home,
  Database,
  BarChart2,
  Layers,
  Server,
  Cpu,
} from 'lucide-react';

export default function Sidebar({
  currentView,
  onNavigate,
  backendHealthy,
  modelStatus,
}) {
  const navItems = [
    {
      id: 'overview',
      label: 'Overview',
      icon: Home,
    },
    {
      id: 'dataset',
      label: 'Dataset & Validation',
      icon: Database,
    },
    {
      id: 'training',
      label: 'Model Training',
      icon: BarChart2,
    },
    {
      id: 'batches',
      label: 'Batch Simulation',
      icon: Layers,
    },
  ];

  return (
    <aside className="flex h-screen w-64 shrink-0 flex-col border-r border-[#DFE7F1] bg-[#F0F4FA] text-[#14213D] shadow-sm">
      {/* Brand Header */}
      <a
        href="#/overview"
        onClick={(e) => {
          e.preventDefault();
          onNavigate('overview');
        }}
        className="flex items-center gap-3.5 px-7 py-7 cursor-pointer"
      >
        <div className="relative flex h-7 w-7 items-center justify-center rounded-full bg-gradient-to-tr from-[#1E6FD9] to-[#4FA3FC] shadow-md shadow-[#2878E5]/30">
          <div className="h-2.5 w-2.5 rounded-full bg-white/90" />
        </div>
        <h1 className="text-lg font-bold tracking-tight text-[#14213D]">
          SmartRetrain
        </h1>
      </a>

      {/* Navigation Links */}
      <nav className="flex-1 space-y-2.5 px-4 pt-4">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = currentView === item.id;
          return (
            <a
              key={item.id}
              href={`#/${item.id}`}
              onClick={(e) => {
                e.preventDefault();
                onNavigate(item.id);
              }}
              className={`flex w-full items-center gap-3.5 rounded-2xl px-4 py-3.5 text-left text-sm font-medium transition-all cursor-pointer ${
                isActive
                  ? 'bg-[#E3EEFB] text-[#2878E5] font-semibold shadow-sm border border-[#D5E4F7]'
                  : 'text-[#526581] hover:bg-[#E6EDF6] hover:text-[#14213D]'
              }`}
            >
              <Icon
                className={`h-5 w-5 shrink-0 transition-colors ${
                  isActive ? 'text-[#2878E5] stroke-[2.3]' : 'text-[#7A8B9E] stroke-[2]'
                }`}
              />
              <span className="truncate">{item.label}</span>
            </a>
          );
        })}
      </nav>

      {/* Bottom Functional Status Indicators */}
      <div className="border-t border-[#DFE7F1] p-4 space-y-2">
        {/* Backend Connectivity */}
        <div className="flex items-center justify-between rounded-xl bg-white/80 px-3 py-2 border border-[#E2EAF4] shadow-sm">
          <div className="flex items-center gap-2">
            <Server className="h-3.5 w-3.5 text-[#7A8B9E]" />
            <span className="text-xs font-medium text-[#526581]">Backend API</span>
          </div>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
              backendHealthy
                ? 'bg-[#E6F8F0] text-[#20B981]'
                : 'bg-[#FDECEE] text-[#F16B7A]'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                backendHealthy ? 'bg-[#20B981]' : 'bg-[#F16B7A]'
              }`}
            />
            {backendHealthy ? 'Online' : 'Offline'}
          </span>
        </div>

        {/* Model Artifact State */}
        <div className="flex items-center justify-between rounded-xl bg-white/80 px-3 py-2 border border-[#E2EAF4] shadow-sm">
          <div className="flex items-center gap-2">
            <Cpu className="h-3.5 w-3.5 text-[#7A8B9E]" />
            <span className="text-xs font-medium text-[#526581]">Artifact v1</span>
          </div>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
              modelStatus?.exists
                ? 'bg-[#E6F8F0] text-[#20B981]'
                : 'bg-[#EEF3F8] text-[#7A8B9E]'
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                modelStatus?.exists ? 'bg-[#20B981]' : 'bg-[#A3B3C2]'
              }`}
            />
            {modelStatus?.exists ? 'Ready' : 'None'}
          </span>
        </div>
      </div>
    </aside>
  );
}
