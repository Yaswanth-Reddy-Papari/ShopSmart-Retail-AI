"use client";

import { useEffect, useState } from "react";
import { X, type LucideIcon } from "lucide-react";

export function GlassCard({
  children,
  className = "",
  interactive = false,
}: {
  children: React.ReactNode;
  className?: string;
  interactive?: boolean;
}) {
  return (
    <div className={`glass-card ${interactive ? "glass-card-interactive" : ""} ${className}`}>
      {children}
    </div>
  );
}

export function PageHeader({
  title,
  subtitle,
  eyebrow,
  actions,
}: {
  title: string;
  subtitle: string;
  eyebrow?: string;
  actions?: React.ReactNode;
}) {
  return (
    <header className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div className="min-w-0">
        {eyebrow && (
          <p className="mb-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-[var(--primary)]">
            {eyebrow}
          </p>
        )}
        <h1 className="text-2xl font-semibold tracking-tight text-[var(--foreground)] sm:text-[1.7rem]">
          {title}
        </h1>
        <p className="mt-1 max-w-2xl text-sm text-[var(--muted-foreground)]">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2.5">{actions}</div>}
    </header>
  );
}

export function AnimatedNumber({
  value,
  decimals = 0,
  suffix = "",
  prefix = "",
  duration = 700,
}: {
  value: number;
  decimals?: number;
  suffix?: string;
  prefix?: string;
  duration?: number;
}) {
  const [display, setDisplay] = useState(value);

  useEffect(() => {
    if (!Number.isFinite(value)) return;
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      setDisplay(value);
      return;
    }
    const start = performance.now();
    const from = 0;
    let raf = 0;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setDisplay(from + (value - from) * eased);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [value, duration]);

  const formatted =
    decimals > 0
      ? display.toFixed(decimals)
      : Math.round(display).toLocaleString();

  return (
    <span className="tabular-nums">
      {prefix}
      {formatted}
      {suffix}
    </span>
  );
}

export function MetricCard({
  label,
  value,
  sublabel,
  icon: Icon,
  tone = "default",
}: {
  label: string;
  value: React.ReactNode;
  sublabel?: string;
  icon: LucideIcon;
  tone?: "default" | "success" | "warning" | "danger";
}) {
  const iconColor =
    tone === "success"
      ? "text-[var(--success)]"
      : tone === "warning"
      ? "text-[var(--warning)]"
      : tone === "danger"
      ? "text-[var(--danger)]"
      : "text-[var(--primary)]";

  return (
    <GlassCard interactive className="p-4.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-[var(--muted-foreground)]">{label}</span>
        <span
          className={`flex h-8 w-8 items-center justify-center rounded-xl border border-[var(--border)] bg-[var(--surface-elevated)]/65 ${iconColor}`}
        >
          <Icon className="h-4 w-4" />
        </span>
      </div>
      <div className="mt-2.5 text-2xl font-semibold tracking-tight text-[var(--foreground)] tabular-nums">
        {value}
      </div>
      {sublabel && <p className="mt-1 text-xs text-[var(--muted-foreground)]">{sublabel}</p>}
    </GlassCard>
  );
}

export function StatusIndicator({
  status,
  label,
}: {
  status: "online" | "offline" | "checking" | "warning" | "success";
  label: string;
}) {
  const color =
    status === "online" || status === "success"
      ? "var(--success)"
      : status === "offline"
      ? "var(--danger)"
      : "var(--warning)";

  return (
    <span className="inline-flex items-center gap-2 text-xs font-medium text-[var(--foreground)]">
      <span
        className="h-2 w-2 rounded-full"
        style={{
          backgroundColor: color,
          boxShadow: `0 0 10px ${color}`,
        }}
      />
      <span>{label}</span>
    </span>
  );
}

export function LoadingSkeleton({ className = "h-28 w-full" }: { className?: string }) {
  return <div className={`skeleton-shimmer rounded-[18px] border border-[var(--border)] ${className}`} />;
}

export function EmptyState({
  icon: Icon,
  title,
  description,
}: {
  icon: LucideIcon;
  title: string;
  description: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center py-12 text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--border)] bg-[var(--surface-elevated)]/55 text-[var(--primary)]">
        <Icon className="h-5 w-5" />
      </div>
      <p className="text-sm font-medium text-[var(--foreground)]">{title}</p>
      <p className="mt-1 max-w-xs text-xs text-[var(--muted-foreground)]">{description}</p>
    </div>
  );
}

export function GlassDialog({
  open,
  title,
  description,
  onClose,
  children,
}: {
  open: boolean;
  title: string;
  description?: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="glass-dialog-title"
    >
      <div
        className="absolute inset-0 bg-black/65 backdrop-blur-sm"
        onClick={onClose}
      />
      <GlassCard className="relative z-10 w-full max-w-md p-6">
        <button
          type="button"
          onClick={onClose}
          aria-label="Close dialog"
          className="absolute right-4 top-4 rounded-xl border border-[var(--border)] p-1.5 text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
        >
          <X className="h-4 w-4" />
        </button>
        <h2 id="glass-dialog-title" className="text-base font-semibold text-[var(--foreground)]">
          {title}
        </h2>
        {description && (
          <p className="mt-1.5 text-sm text-[var(--muted-foreground)]">{description}</p>
        )}
        <div className="mt-5">{children}</div>
      </GlassCard>
    </div>
  );
}
