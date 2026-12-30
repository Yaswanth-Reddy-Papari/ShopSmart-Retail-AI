"use client";

import { Check, Palette } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTheme } from "./ThemeProvider";

export function ThemeSelector({ compact = false }: { compact?: boolean }) {
  const { themeId, theme, setThemeId, themes } = useTheme();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onOutside);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onOutside);
      document.removeEventListener("keydown", onKey);
    };
  }, []);

  if (compact) {
    return (
      <div className="relative" ref={ref}>
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          className="flex h-11 w-11 items-center justify-center rounded-full border border-[var(--border)] bg-[var(--surface-elevated)]/70 text-[var(--foreground)] transition hover:border-[var(--primary)] hover:shadow-[0_0_16px_var(--glow)]"
          aria-label={`Change theme (current: ${theme.name})`}
          aria-expanded={open}
          title={`Theme: ${theme.name}`}
        >
          <Palette className="h-4 w-4 text-[var(--primary)]" />
        </button>

        {open && (
          <div
            role="menu"
            aria-label="Theme selector"
            className="glass-card fixed left-[94px] bottom-5 z-50 w-60 p-2.5 sm:absolute sm:bottom-0 sm:left-14"
          >
            <p className="px-2 pb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
              Workspace Theme
            </p>
            <div className="space-y-1">
              {themes.map((t) => {
                const active = t.id === themeId;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="menuitemradio"
                    aria-checked={active}
                    onClick={() => {
                      setThemeId(t.id);
                      setOpen(false);
                    }}
                    className={`flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs transition ${
                      active
                        ? "border border-[var(--primary)]/50 bg-[var(--primary)]/15 text-[var(--foreground)]"
                        : "border border-transparent text-[var(--muted-foreground)] hover:bg-[var(--surface-elevated)]/60 hover:text-[var(--foreground)]"
                    }`}
                  >
                    <span className="flex shrink-0 overflow-hidden rounded-md border border-white/15">
                      {t.swatches.map((hex) => (
                        <span key={hex} className="h-4 w-2.5" style={{ backgroundColor: hex }} />
                      ))}
                    </span>
                    <span className="truncate font-medium">{t.name}</span>
                    {active && <Check className="ml-auto h-3.5 w-3.5 shrink-0 text-[var(--primary)]" />}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between px-1">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
          <Palette className="h-3.5 w-3.5 text-[var(--primary)]" />
          Theme
        </span>
        <span className="text-[11px] text-[var(--foreground)]/80">{theme.shortName}</span>
      </div>
      <div className="grid grid-cols-5 gap-1.5" role="radiogroup" aria-label="Select theme">
        {themes.map((t) => {
          const active = t.id === themeId;
          return (
            <button
              key={t.id}
              type="button"
              role="radio"
              aria-checked={active}
              aria-label={t.name}
              onClick={() => setThemeId(t.id)}
              title={`${t.name} — ${t.description}`}
              className={`group relative flex h-9 flex-col overflow-hidden rounded-xl border p-0.5 transition-all ${
                active
                  ? "scale-[1.04] border-[var(--primary)] shadow-[0_0_16px_var(--glow)]"
                  : "border-[var(--border)] opacity-80 hover:opacity-100 hover:border-white/30"
              }`}
            >
              <span className="flex h-full w-full overflow-hidden rounded-[8px]">
                {t.swatches.map((hex) => (
                  <span key={hex} className="h-full flex-1" style={{ backgroundColor: hex }} />
                ))}
              </span>
              {active && (
                <span className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/25">
                  <Check className="h-3.5 w-3.5 text-white drop-shadow" />
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
