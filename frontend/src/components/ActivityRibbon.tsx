"use client";

import { useEffect, useRef, useState } from "react";
import ActivityRibbonOrig from "./vendor/ActivityRibbonOrig.jsx";
import { useTheme } from "./ThemeProvider";

export interface RibbonPoint {
  label: string;
  value: number;
  detail?: string;
}

export interface ActivityRibbonProps {
  title: string;
  subtitle?: string;
  data: RibbonPoint[];
  unit?: string;
  height?: number;
  strokeWidth?: number;
  color?: string;
  showGrid?: boolean;
  showDelta?: boolean;
  showRange?: boolean;
  decimals?: number;
  emptyMessage?: string;
}

/**
 * Thin themed wrapper around the ORIGINAL supplied ActivityRibbon component.
 * Preserves rolling drum digits, motion blur, hairline, stamp, monotone spline,
 * pointer/touch scrubbing, and keyboard navigation while adapting to all 5 themes.
 */
export function ActivityRibbon({
  title,
  subtitle,
  data,
  unit = "",
  height = 132,
  strokeWidth = 2.25,
  color,
  showGrid = true,
  showDelta = false,
  showRange = true,
  decimals = 1,
  emptyMessage = "No ordered activity records available yet.",
}: ActivityRibbonProps) {
  const { theme } = useTheme();
  const wrapRef = useRef<HTMLDivElement>(null);
  const [boxWidth, setBoxWidth] = useState<number>(320);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const measure = (w: number) => {
      if (w > 80) setBoxWidth(Math.floor(w));
    };
    measure(el.getBoundingClientRect().width);
    const ro = new ResizeObserver((entries) => {
      measure(entries[0]?.contentRect.width || 0);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  if (!data.length) {
    return (
      <div className="glass-card p-5">
        <p className="text-sm font-semibold text-[var(--foreground)]">{title}</p>
        {subtitle && <p className="mt-0.5 text-xs text-[var(--muted-foreground)]">{subtitle}</p>}
        <p className="py-10 text-center text-xs text-[var(--muted-foreground)]">{emptyMessage}</p>
      </div>
    );
  }

  return (
    <div ref={wrapRef} className="shopsmart-ribbon-wrap w-full min-w-0 overflow-hidden rounded-[24px]">
      <ActivityRibbonOrig
        data={data.map((d) => ({ label: d.label, value: d.value }))}
        label={title}
        unit={unit}
        formatValue={(v) => v.toFixed(decimals)}
        color={color || theme.vars.chartPrimary}
        width={boxWidth}
        height={height}
        strokeWidth={strokeWidth}
        rounded
        showGrid={showGrid}
        showDelta={showDelta}
        showRange={showRange}
        className="shopsmart-ribbon-card"
      />
      {subtitle && (
        <p className="mt-2 px-2 text-[11px] text-[var(--muted-foreground)]">{subtitle}</p>
      )}
    </div>
  );
}
