"use client";

import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Cell, Pie, PieChart, ResponsiveContainer } from "recharts";
import { useTheme } from "./ThemeProvider";

export interface RibbonDonutDatum {
  name: string;
  value: number;
  color: string;
}

export interface RibbonDonutChartProps {
  title: string;
  subtitle?: string;
  data: RibbonDonutDatum[];
}

/**
 * Proportional donut chart styled in the ActivityRibbon glass language with
 * rolling animated numerical readout on hover/select.
 */
export function RibbonDonutChart({ title, subtitle, data }: RibbonDonutChartProps) {
  const { reducedMotion } = useTheme();
  const [activeIdx, setActiveIdx] = useState(0);
  const total = data.reduce((acc, d) => acc + d.value, 0) || 1;
  const active = data[Math.min(activeIdx, Math.max(0, data.length - 1))];

  if (!data.length) return null;

  return (
    <div className="shopsmart-ribbon-surface rounded-[24px] p-5">
      <div className="flex items-center gap-2">
        <span
          className="h-2 w-2 rounded-full"
          style={{ backgroundColor: active?.color || "var(--chart-primary)" }}
          aria-hidden="true"
        />
        <h2 className="text-[13.5px] font-semibold tracking-tight text-[var(--foreground)]">
          {title}
        </h2>
      </div>
      {subtitle && (
        <p className="mt-0.5 pl-4 text-[11.5px] text-[var(--muted-foreground)]">{subtitle}</p>
      )}

      <div className="mt-4 grid items-center gap-4 sm:grid-cols-2">
        <div className="relative h-[210px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={data}
                dataKey="value"
                nameKey="name"
                innerRadius={56}
                outerRadius={84}
                paddingAngle={2.5}
                stroke="var(--background)"
                strokeWidth={2}
                animationDuration={reducedMotion ? 0 : 350}
                onMouseEnter={(_, idx) => setActiveIdx(idx)}
                onClick={(_, idx) => setActiveIdx(idx)}
              >
                {data.map((entry, idx) => (
                  <Cell
                    key={entry.name}
                    fill={entry.color}
                    fillOpacity={idx === activeIdx ? 1 : 0.62}
                    className="cursor-pointer outline-none transition-opacity"
                  />
                ))}
              </Pie>
            </PieChart>
          </ResponsiveContainer>

          {active && (
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
              <AnimatePresence mode="popLayout" initial={false}>
                <motion.span
                  key={active.name}
                  initial={reducedMotion ? false : { y: 10, opacity: 0 }}
                  animate={{ y: 0, opacity: 1 }}
                  exit={reducedMotion ? { opacity: 0 } : { y: -10, opacity: 0 }}
                  transition={{ duration: reducedMotion ? 0 : 0.2 }}
                  className="text-2xl font-semibold text-[var(--foreground)] tabular-nums"
                >
                  {active.value}
                </motion.span>
              </AnimatePresence>
              <span className="text-[10.5px] capitalize text-[var(--muted-foreground)]">
                {active.name} • {((active.value / total) * 100).toFixed(1)}%
              </span>
            </div>
          )}
        </div>

        <div className="space-y-2">
          {data.map((entry, idx) => {
            const pct = ((entry.value / total) * 100).toFixed(1);
            const selected = idx === activeIdx;
            return (
              <button
                key={entry.name}
                type="button"
                onMouseEnter={() => setActiveIdx(idx)}
                onFocus={() => setActiveIdx(idx)}
                onClick={() => setActiveIdx(idx)}
                className={`flex w-full items-center justify-between rounded-xl border px-3 py-2 text-left text-xs transition ${
                  selected
                    ? "border-[var(--primary)]/45 bg-[var(--surface-elevated)]/65 text-[var(--foreground)]"
                    : "border-[var(--border)] bg-[var(--background-secondary)]/45 text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
                }`}
              >
                <span className="flex items-center gap-2 capitalize">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: entry.color }}
                  />
                  {entry.name}
                </span>
                <span className="font-mono tabular-nums">
                  {entry.value} <span className="opacity-70">({pct}%)</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
