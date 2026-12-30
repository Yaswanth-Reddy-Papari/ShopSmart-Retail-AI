"use client";

import { useEffect, useId, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  ArrowDown01Icon,
  CheckmarkCircle02Icon,
  Database01Icon,
  Layers01Icon,
  Shield01Icon,
} from "@hugeicons/core-free-icons";
import { useTheme } from "./ThemeProvider";
import { AnimatedNumber } from "./GlassUI";

export interface CatalogMeterMetrics {
  totalProducts: number;
  uniqueFamilies: number;
  uniqueTitles: number;
  categoryCount: number;
  avgPriceLabel: string;
  valAccBothPct: number;
  valAccTitleLabel: string;
  meets82: boolean;
  zeroLeakage: boolean;
}

export interface ContextMeterProps {
  metrics: CatalogMeterMetrics;
  defaultOpen?: boolean;
  duration?: number;
  radius?: number;
  segments?: number;
}

const EASE = [0.22, 1, 0.36, 1] as const;

/**
 * Expandable ShopSmart Catalog Overview meter built to the React Bits ContextMeter
 * interaction spec (48 circular segments, defaultOpen={false}, duration={360}, radius={22})
 * using `motion` and `@hugeicons/react`.
 *
 * NOTE: No supplied ContextMeter source file was present in `UI_REFERENCES/`, so this
 * component implements the specified contract cleanly with retail KPI semantics
 * (no token budgets or fabricated combined percentages).
 */
export function ContextMeter({
  metrics,
  defaultOpen = false,
  duration = 360,
  radius = 22,
  segments = 48,
}: ContextMeterProps) {
  const { reducedMotion } = useTheme();
  const [open, setOpen] = useState(defaultOpen);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const panelId = useId();

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  const durSec = reducedMotion ? 0 : duration / 1000;
  const ringSize = 40;
  const center = ringSize / 2;
  const segPerMetric = Math.floor(segments / 4);

  // 4 equal decorative metric quarters (never summed as an incompatible percentage)
  const cards = [
    {
      id: "products",
      label: "Catalog Products",
      valueNode: <AnimatedNumber value={metrics.totalProducts} />,
      sublabel: `${metrics.uniqueFamilies} families • ${metrics.uniqueTitles} titles`,
      icon: Database01Icon,
      color: "var(--primary)",
    },
    {
      id: "categories",
      label: "Product Categories",
      valueNode: <AnimatedNumber value={metrics.categoryCount} />,
      sublabel: `Avg price ${metrics.avgPriceLabel}`,
      icon: Layers01Icon,
      color: "var(--accent)",
    },
    {
      id: "accuracy",
      label: "Validation Accuracy (T+D)",
      valueNode: <AnimatedNumber value={metrics.valAccBothPct} decimals={2} suffix="%" />,
      sublabel: `Title-only: ${metrics.valAccTitleLabel} • Target ≥82%`,
      icon: CheckmarkCircle02Icon,
      color: metrics.meets82 ? "var(--success)" : "var(--warning)",
    },
    {
      id: "leakage",
      label: "Leakage Verification",
      valueNode: <span>{metrics.zeroLeakage ? "Zero Overlap" : "Check Split"}</span>,
      sublabel: "Group 60/20/20 split (seed 42)",
      icon: Shield01Icon,
      color: metrics.zeroLeakage ? "var(--success)" : "var(--danger)",
    },
  ];

  return (
    <motion.div
      layout={!reducedMotion}
      transition={{ duration: durSec, ease: EASE }}
      className="glass-card w-full min-w-0 overflow-hidden"
      style={{ borderRadius: `${radius}px` }}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls={panelId}
        className="group flex w-full items-center justify-between gap-4 px-5 py-3.5 text-left transition-colors hover:bg-[var(--primary)]/[0.05] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[var(--primary)]"
      >
        <div className="flex min-w-0 items-center gap-3.5">
          {/* 48-segment circular decorative indicator */}
          <div className="relative h-10 w-10 shrink-0" aria-hidden="true">
            <svg viewBox={`0 0 ${ringSize} ${ringSize}`} className="h-full w-full -rotate-90">
              {Array.from({ length: segments }).map((_, i) => {
                const quarter = Math.min(3, Math.floor(i / segPerMetric));
                const angle = (i / segments) * Math.PI * 2;
                const inner = 13.5;
                const outer = open ? 18.2 : 17.5;
                const x1 = center + Math.cos(angle) * inner;
                const y1 = center + Math.sin(angle) * inner;
                const x2 = center + Math.cos(angle) * outer;
                const y2 = center + Math.sin(angle) * outer;
                const isGap = i % segPerMetric === segPerMetric - 1;
                const isLit = hoveredIdx === null || hoveredIdx === quarter;
                const strokeColor =
                  quarter === 0
                    ? "var(--primary)"
                    : quarter === 1
                    ? "var(--accent)"
                    : quarter === 2
                    ? metrics.meets82
                      ? "var(--success)"
                      : "var(--warning)"
                    : metrics.zeroLeakage
                    ? "var(--success)"
                    : "var(--danger)";

                return (
                  <line
                    key={i}
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke={strokeColor}
                    strokeWidth={isGap ? 0.9 : 1.75}
                    strokeLinecap="round"
                    style={{
                      opacity: isGap ? 0.16 : isLit ? (open ? 0.95 : 0.78) : 0.25,
                      transition: `opacity ${durSec * 1000}ms ease`,
                    }}
                  />
                );
              })}
            </svg>
            <span className="absolute inset-0 flex items-center justify-center text-[10px] font-bold text-[var(--foreground)] tabular-nums">
              4
            </span>
          </div>

          <div className="min-w-0">
            <p className="text-sm font-semibold tracking-tight text-[var(--foreground)]">
              Catalog Overview
            </p>
            <p className="truncate text-xs text-[var(--muted-foreground)]">
              {open
                ? "Verified catalog, category, validation & split metrics"
                : "Expand for products, categories, accuracy & leakage check"}
            </p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2.5">
          <span className="hidden rounded-full border border-[var(--border)] bg-[var(--surface-elevated)]/55 px-2.5 py-0.5 text-[11px] font-medium text-[var(--muted-foreground)] sm:inline-flex">
            {open ? "Collapse" : "4 metrics"}
          </span>
          <motion.span
            animate={{ rotate: open ? 180 : 0 }}
            transition={{ duration: durSec, ease: EASE }}
            className="flex h-8 w-8 items-center justify-center rounded-full border border-[var(--border)] bg-[var(--surface-elevated)]/60 text-[var(--foreground)] transition-colors group-hover:border-[var(--primary)]/45 group-hover:text-[var(--primary)]"
          >
            <HugeiconsIcon icon={ArrowDown01Icon} size={16} strokeWidth={2} />
          </motion.span>
        </div>
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            id={panelId}
            key="meter-panel"
            initial={reducedMotion ? { opacity: 1 } : { height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={reducedMotion ? { opacity: 0 } : { height: 0, opacity: 0 }}
            transition={{ duration: durSec, ease: EASE }}
            className="overflow-hidden border-t border-[var(--border)]"
          >
            <div className="grid gap-3.5 p-4 sm:grid-cols-2 xl:grid-cols-4">
              {cards.map((card, idx) => (
                <motion.div
                  key={card.id}
                  initial={reducedMotion ? false : { opacity: 0, y: 10, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={reducedMotion ? { opacity: 0 } : { opacity: 0, y: 6 }}
                  transition={{
                    duration: durSec * 0.85,
                    delay: reducedMotion ? 0 : idx * 0.045,
                    ease: EASE,
                  }}
                  onMouseEnter={() => setHoveredIdx(idx)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  className="group/card rounded-2xl border border-[var(--border)] bg-[var(--background-secondary)]/60 p-4 transition-colors hover:border-[var(--primary)]/40 hover:bg-[var(--surface-elevated)]/45"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-[11px] font-medium text-[var(--muted-foreground)]">
                      {card.label}
                    </span>
                    <span
                      className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)]/65"
                      style={{ color: card.color }}
                    >
                      <HugeiconsIcon icon={card.icon} size={15} strokeWidth={1.9} />
                    </span>
                  </div>
                  <p className="mt-2.5 text-2xl font-semibold tracking-tight text-[var(--foreground)] tabular-nums">
                    {card.valueNode}
                  </p>
                  <p className="mt-1 text-[11px] text-[var(--muted-foreground)]">{card.sublabel}</p>
                  <div className="mt-3 h-1 w-full overflow-hidden rounded-full bg-black/35">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width:
                          card.id === "accuracy"
                            ? `${Math.max(4, Math.min(100, metrics.valAccBothPct))}%`
                            : "100%",
                        backgroundColor: card.color,
                        opacity: hoveredIdx === idx ? 1 : 0.72,
                      }}
                    />
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
}
