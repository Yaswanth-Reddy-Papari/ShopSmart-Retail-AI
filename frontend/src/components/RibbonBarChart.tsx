"use client";

import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { useTheme } from "./ThemeProvider";

export interface RibbonBarDatum {
  key: string;
  label: string;
  fullLabel: string;
  value: number;
  displayValue?: string;
  secondaryValue?: string;
  sharePct?: number;
  highlight?: boolean;
  meta?: string;
}

export interface RibbonBarChartProps {
  title: string;
  subtitle?: string;
  data: RibbonBarDatum[];
  height?: number;
  orientation?: "vertical" | "horizontal";
  maxValue?: number;
  unit?: string;
  formatValue?: (v: number, datum: RibbonBarDatum) => string;
  headerRight?: React.ReactNode;
  barColor?: string;
  showShare?: boolean;
  footer?: React.ReactNode;
}

/**
 * Categorical bar visualization styled directly in the original ActivityRibbon
 * visual language: smoked-glass card surface, rolling animated numerical readout,
 * luminous selected-bar marker, dashed grid guides, range labels, and smooth hover/
 * focus scrubbing — without misrepresenting unrelated categories as time trends.
 */
export function RibbonBarChart({
  title,
  subtitle,
  data,
  height = 228,
  orientation = "vertical",
  maxValue,
  unit = "",
  formatValue,
  headerRight,
  barColor,
  showShare = false,
  footer,
}: RibbonBarChartProps) {
  const { reducedMotion } = useTheme();
  const [activeIdx, setActiveIdx] = useState<number>(0);
  const [engaged, setEngaged] = useState(false);

  const safeIdx = Math.min(Math.max(0, activeIdx), Math.max(0, data.length - 1));
  const active = data[safeIdx];

  const { maxVal, totalVal } = useMemo(() => {
    const m = maxValue ?? Math.max(...data.map((d) => d.value), 1);
    const t = data.reduce((acc, d) => acc + d.value, 0);
    return { maxVal: m <= 0 ? 1 : m, totalVal: t <= 0 ? 1 : t };
  }, [data, maxValue]);

  const accent = barColor || "var(--chart-primary)";
  const readoutText = active
    ? active.displayValue || (formatValue ? formatValue(active.value, active) : active.value.toLocaleString())
    : "—";
  const shareValue = active && showShare ? ((active.value / totalVal) * 100).toFixed(1) : null;

  if (!data.length) return null;

  return (
    <div
      className="shopsmart-ribbon-surface rounded-[24px] p-5"
      onMouseLeave={() => setEngaged(false)}
    >
      {/* Header matching ActivityRibbonOrig */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: accent, boxShadow: `0 0 10px ${accent}` }}
              aria-hidden="true"
            />
            <h2 className="text-[13.5px] font-semibold tracking-tight text-[var(--foreground)]">
              {title}
            </h2>
          </div>
          {subtitle && (
            <p className="mt-0.5 pl-4 text-[11.5px] text-[var(--muted-foreground)]">{subtitle}</p>
          )}
        </div>
        {headerRight && <div className="shrink-0">{headerRight}</div>}
      </div>

      {/* Rolling ActivityRibbon readout */}
      {active && (
        <div className="mt-3 mb-4 flex flex-wrap items-baseline justify-between gap-3">
          <div className="flex flex-wrap items-baseline gap-2.5">
            <div className="relative h-10 overflow-hidden">
              <AnimatePresence mode="popLayout" initial={false}>
                <motion.span
                  key={`${active.key}-${readoutText}`}
                  initial={reducedMotion ? false : { y: 16, opacity: 0, filter: "blur(3px)" }}
                  animate={{ y: 0, opacity: 1, filter: "blur(0px)" }}
                  exit={reducedMotion ? { opacity: 0 } : { y: -16, opacity: 0, filter: "blur(3px)" }}
                  transition={{ duration: reducedMotion ? 0 : 0.24, ease: [0.22, 1, 0.36, 1] }}
                  className="block text-[32px] font-medium leading-10 tracking-[-0.045em] text-[var(--foreground)] tabular-nums"
                >
                  {readoutText}
                  {unit && !active.displayValue && (
                    <span className="ml-1 text-[13px] font-normal tracking-normal text-[var(--muted-foreground)]">
                      {unit}
                    </span>
                  )}
                </motion.span>
              </AnimatePresence>
            </div>

            <span
              className="rounded-lg border border-[var(--border)] bg-[var(--primary)]/15 px-2.5 py-0.5 text-[11.5px] font-medium text-[var(--foreground)]"
              style={{
                borderColor: engaged
                  ? "color-mix(in srgb, var(--primary) 55%, var(--border))"
                  : "var(--border)",
              }}
            >
              {active.fullLabel}
            </span>

            {shareValue !== null && (
              <span className="text-[11.5px] font-mono text-[var(--muted-foreground)] tabular-nums">
                {shareValue}% share
              </span>
            )}

            {active.secondaryValue && (
              <span className="text-[11.5px] text-[var(--muted-foreground)] tabular-nums">
                {active.secondaryValue}
              </span>
            )}
          </div>

          <span className="text-[11px] font-mono text-[var(--muted-foreground)] tabular-nums">
            Range: 0 – {formatValue ? formatValue(maxVal, active) : maxVal.toLocaleString()}
          </span>
        </div>
      )}

      {/* Plot area */}
      {orientation === "vertical" ? (
        <div className="relative" style={{ height }}>
          {/* Dashed ActivityRibbon grid guides */}
          <div className="pointer-events-none absolute inset-x-0 bottom-12 top-2 flex flex-col justify-between">
            {[1, 0.5, 0].map((frac) => (
              <div key={frac} className="relative flex items-center">
                <div
                  className="h-px w-full opacity-[0.14]"
                  style={{
                    background:
                      "repeating-linear-gradient(90deg, var(--foreground) 0 3px, transparent 3px 7px)",
                  }}
                />
              </div>
            ))}
          </div>

          <div
            className="relative grid h-full items-end gap-1.5 pb-12 pt-2 sm:gap-2"
            style={{ gridTemplateColumns: `repeat(${data.length}, minmax(0, 1fr))` }}
          >
            {data.map((d, idx) => {
              const pct = Math.max(4, Math.min(100, (d.value / maxVal) * 100));
              const isSelected = idx === safeIdx;
              const isDim = engaged && !isSelected;
              return (
                <button
                  key={d.key}
                  type="button"
                  onMouseEnter={() => {
                    setActiveIdx(idx);
                    setEngaged(true);
                  }}
                  onFocus={() => {
                    setActiveIdx(idx);
                    setEngaged(true);
                  }}
                  onClick={() => {
                    setActiveIdx(idx);
                    setEngaged(true);
                  }}
                  aria-label={`${d.fullLabel}: ${d.displayValue || (formatValue ? formatValue(d.value, d) : d.value)}`}
                  className="group relative flex h-full min-w-0 flex-col items-center justify-end outline-none"
                >
                  {/* Vertical hairline on selected bar */}
                  {isSelected && (
                    <span
                      aria-hidden="true"
                      className="pointer-events-none absolute bottom-0 top-0 w-px opacity-55"
                      style={{
                        background: `linear-gradient(transparent, ${accent} 30%, ${accent} 85%, transparent)`,
                      }}
                    />
                  )}

                  {/* Luminous top node dot */}
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute z-10 h-2.5 w-2.5 rounded-full transition-all duration-200"
                    style={{
                      bottom: `calc(${pct}% - 5px)`,
                      backgroundColor: isSelected ? accent : "transparent",
                      boxShadow: isSelected
                        ? `0 0 0 2px var(--surface), 0 0 12px ${accent}`
                        : "none",
                      opacity: isSelected ? 1 : 0,
                    }}
                  />

                  <motion.span
                    initial={reducedMotion ? false : { scaleY: 0 }}
                    animate={{ scaleY: 1 }}
                    transition={{
                      duration: reducedMotion ? 0 : 0.45,
                      delay: reducedMotion ? 0 : Math.min(idx * 0.025, 0.3),
                      ease: [0.22, 1, 0.36, 1],
                    }}
                    className="relative w-full max-w-[44px] origin-bottom rounded-t-[8px] rounded-b-[2px] transition-opacity duration-150"
                    style={{
                      height: `${pct}%`,
                      opacity: isDim ? 0.38 : isSelected || d.highlight ? 1 : 0.78,
                      background: `linear-gradient(180deg, ${accent} 0%, color-mix(in srgb, ${accent} 32%, transparent) 100%)`,
                      boxShadow:
                        isSelected || d.highlight
                          ? `inset 0 1px 0 rgba(255,255,255,0.42), 0 0 20px -6px ${accent}`
                          : "inset 0 1px 0 rgba(255,255,255,0.18)",
                    }}
                  />

                  {/* Stamp / label */}
                  <span
                    className="pointer-events-none absolute -bottom-10 w-full origin-top truncate px-0.5 text-center text-[9px] leading-tight transition-colors sm:text-[10px]"
                    style={{
                      color: isSelected ? "var(--foreground)" : "var(--muted-foreground)",
                      fontWeight: isSelected ? 600 : 400,
                      transform: data.length > 8 ? "rotate(-28deg)" : "none",
                    }}
                  >
                    {d.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="space-y-2.5 pt-1">
          {data.map((d, idx) => {
            const pct = Math.max(3, Math.min(100, (d.value / maxVal) * 100));
            const isSelected = idx === safeIdx;
            const isDim = engaged && !isSelected;
            return (
              <button
                key={d.key}
                type="button"
                onMouseEnter={() => {
                  setActiveIdx(idx);
                  setEngaged(true);
                }}
                onFocus={() => {
                  setActiveIdx(idx);
                  setEngaged(true);
                }}
                onClick={() => {
                  setActiveIdx(idx);
                  setEngaged(true);
                }}
                className="flex w-full items-center gap-3 text-left outline-none transition-opacity duration-150"
                style={{ opacity: isDim ? 0.52 : 1 }}
              >
                <span
                  className="w-28 shrink-0 truncate text-[11.5px] sm:w-44"
                  style={{
                    color: isSelected ? "var(--foreground)" : "var(--muted-foreground)",
                    fontWeight: isSelected ? 600 : 400,
                  }}
                >
                  {d.label}
                </span>
                <span className="relative h-5 flex-1 overflow-hidden rounded-md bg-black/30">
                  <motion.span
                    initial={reducedMotion ? false : { scaleX: 0 }}
                    animate={{ scaleX: 1 }}
                    transition={{
                      duration: reducedMotion ? 0 : 0.42,
                      delay: reducedMotion ? 0 : idx * 0.03,
                      ease: [0.22, 1, 0.36, 1],
                    }}
                    className="block h-full origin-left rounded-md"
                    style={{
                      width: `${pct}%`,
                      background: `linear-gradient(90deg, color-mix(in srgb, ${accent} 40%, transparent) 0%, ${accent} 100%)`,
                      boxShadow: isSelected
                        ? `inset 0 1px 0 rgba(255,255,255,0.35), 0 0 16px -4px ${accent}`
                        : "none",
                    }}
                  />
                </span>
                <span className="w-16 shrink-0 text-right font-mono text-[11.5px] text-[var(--foreground)] tabular-nums">
                  {d.displayValue || (formatValue ? formatValue(d.value, d) : d.value.toLocaleString())}
                </span>
              </button>
            );
          })}
        </div>
      )}

      {footer && <div className="mt-3 border-t border-[var(--border)] pt-2.5 text-[11px] text-[var(--muted-foreground)]">{footer}</div>}
    </div>
  );
}
