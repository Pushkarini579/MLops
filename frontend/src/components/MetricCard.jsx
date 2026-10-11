import React from 'react';

export default function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  variant = 'default', // 'green' | 'blue' | 'coral' | 'purple' | 'orange' | 'default'
}) {
  const iconThemes = {
    green: {
      bg: 'bg-[#E6F8F0]',
      color: 'text-[#20B981]',
    },
    blue: {
      bg: 'bg-[#E8F1FC]',
      color: 'text-[#2878E5]',
    },
    coral: {
      bg: 'bg-[#FDECEE]',
      color: 'text-[#F16B7A]',
    },
    purple: {
      bg: 'bg-[#EEF0FE]',
      color: 'text-[#6366F1]',
    },
    orange: {
      bg: 'bg-[#FEF4E6]',
      color: 'text-[#F59E0B]',
    },
    default: {
      bg: 'bg-[#EEF3F8]',
      color: 'text-[#526581]',
    },
  };

  const theme = iconThemes[variant] || iconThemes.default;

  return (
    <div className="neu-card rounded-2xl p-4 sm:p-5 flex items-center gap-4 transition-transform hover:-translate-y-0.5">
      {Icon && (
        <div
          className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl ${theme.bg} ${theme.color} shadow-sm`}
        >
          <Icon className="h-6 w-6 stroke-[2.2]" />
        </div>
      )}

      <div className="min-w-0 flex-1">
        <div className="text-xs font-medium text-[#7A8B9E] truncate">{title}</div>
        <div className="mt-0.5 text-xl sm:text-2xl font-bold tracking-tight text-[#14213D] tabular-nums">
          {value}
        </div>
        {subtitle && (
          <div className="mt-0.5 text-[11px] font-medium text-[#8E9EAF] truncate">
            {subtitle}
          </div>
        )}
      </div>
    </div>
  );
}
