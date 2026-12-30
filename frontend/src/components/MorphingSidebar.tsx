"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion, AnimatePresence } from "motion/react";
import {
  Activity,
  BookOpen,
  ChartNoAxesCombined,
  ChevronLeft,
  ChevronRight,
  FileSpreadsheet,
  History,
  LayoutDashboard,
  Menu,
  Package,
  Pin,
  PinOff,
  ScanSearch,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { ThemeSelector } from "./ThemeSelector";
import { StatusIndicator } from "./GlassUI";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/classifier", label: "AI Classifier", icon: ScanSearch, core: true },
  { href: "/catalog", label: "Product Catalog", icon: Package },
  { href: "/batch", label: "Batch Classification", icon: FileSpreadsheet },
  { href: "/analytics", label: "Retail Analytics", icon: ChartNoAxesCombined },
  { href: "/model", label: "Model Performance", icon: Activity },
  { href: "/history", label: "Prediction History", icon: History },
  { href: "/docs", label: "Documentation", icon: BookOpen },
];

const PIN_KEY = "shopsmart-sidebar-pinned";

export function MorphingSidebar({
  expanded,
  pinned,
  onPinnedChange,
  onHoverChange,
}: {
  expanded: boolean;
  pinned: boolean;
  onPinnedChange: (v: boolean) => void;
  onHoverChange: (v: boolean) => void;
}) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">("checking");
  const [modelId, setModelId] = useState<string | null>(null);
  const suppressHoverUntilRef = useRef<number>(0);

  useEffect(() => {
    let active = true;
    api
      .health()
      .then((h) => {
        if (!active) return;
        setApiStatus(h.model_loaded ? "online" : "offline");
        setModelId(h.model_id);
      })
      .catch(() => {
        if (!active) return;
        setApiStatus("offline");
      });
    return () => {
      active = false;
    };
  }, [pathname]);

  const togglePin = () => {
    const next = !pinned;
    onPinnedChange(next);
    try {
      window.localStorage.setItem(PIN_KEY, String(next));
    } catch {
      // ignore
    }
  };

  const renderLinks = (isWide: boolean, onNavigate?: () => void) => (
    <nav className="flex flex-1 flex-col gap-1.5 overflow-y-auto px-2.5 py-2" aria-label="Primary navigation">
      {NAV_ITEMS.map((item) => {
        const isActive = pathname === item.href;
        const Icon = item.icon;
        return (
          <Link
            key={item.href}
            href={item.href}
            onClick={onNavigate}
            aria-current={isActive ? "page" : undefined}
            title={!isWide ? item.label : undefined}
            className={`group relative flex h-11 items-center rounded-full px-3 text-sm font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-[var(--primary)] ${
              isWide ? "justify-start gap-3" : "justify-center"
            } ${
              isActive
                ? "text-[var(--foreground)]"
                : "text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
            }`}
          >
            {isActive && (
              <motion.span
                layoutId={isWide ? "sidebar-active-wide" : "sidebar-active-rail"}
                transition={{ type: "spring", stiffness: 380, damping: 32 }}
                className="absolute inset-0 rounded-full"
                style={{
                  background: isWide
                    ? "linear-gradient(135deg, var(--foreground) 0%, color-mix(in srgb, var(--foreground) 88%, var(--primary) 12%) 100%)"
                    : "radial-gradient(circle at 35% 25%, #ffffff 0%, color-mix(in srgb, var(--foreground) 86%, var(--primary) 14%) 100%)",
                  boxShadow:
                    "inset 0 1px 0 rgba(255,255,255,0.9), 0 10px 24px -8px var(--glow), 0 4px 12px rgba(0,0,0,0.45)",
                }}
              />
            )}

            <span
              className={`relative z-10 flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors ${
                isActive
                  ? "text-[var(--background)]"
                  : "border border-white/[0.06] bg-white/[0.05] text-[var(--muted-foreground)] group-hover:border-[var(--primary)]/35 group-hover:bg-[var(--surface-elevated)]/70 group-hover:text-[var(--foreground)]"
              }`}
            >
              <Icon className="h-[18px] w-[18px]" />
            </span>

            <AnimatePresence initial={false}>
              {isWide && (
                <motion.span
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -6 }}
                  transition={{ duration: 0.18 }}
                  className={`relative z-10 flex min-w-0 flex-1 items-center justify-between gap-2 whitespace-nowrap ${
                    isActive ? "font-semibold text-[var(--background)]" : ""
                  }`}
                >
                  <span className="truncate">{item.label}</span>
                  {item.core && (
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        isActive
                          ? "bg-[var(--background)]/15 text-[var(--background)]"
                          : "border border-[var(--primary)]/40 bg-[var(--primary)]/15 text-[var(--primary)]"
                      }`}
                    >
                      Core
                    </span>
                  )}
                </motion.span>
              )}
            </AnimatePresence>
          </Link>
        );
      })}
    </nav>
  );

  return (
    <>
      {/* Desktop floating morphing glass dock */}
      <motion.aside
        initial={false}
        animate={{ width: expanded ? 268 : 80 }}
        transition={{ type: "spring", stiffness: 290, damping: 30 }}
        onMouseEnter={() => {
          if (!pinned && Date.now() > suppressHoverUntilRef.current) onHoverChange(true);
        }}
        onMouseLeave={() => {
          if (!pinned) onHoverChange(false);
        }}
        className="glass-card sidebar-capsule-surface fixed left-4 top-4 bottom-4 z-30 hidden flex-col rounded-[36px] py-4 lg:flex"
      >
        {/* Top brand + pin button */}
        <div
          className={`mb-3 flex items-center border-b border-[var(--border)] px-3.5 pb-3.5 ${
            expanded ? "justify-between" : "justify-center"
          }`}
        >
          <Link href="/" className="flex items-center gap-2.5 outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] rounded-xl">
            <span
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl text-sm font-bold"
              style={{
                background:
                  "linear-gradient(145deg, var(--primary) 0%, color-mix(in srgb, var(--primary) 62%, black) 100%)",
                color: "var(--primary-ink)",
                boxShadow: "inset 0 1px 0 rgba(255,255,255,0.4), 0 8px 20px -8px var(--glow)",
              }}
            >
              SS
            </span>
            {expanded && (
              <motion.span
                initial={{ opacity: 0, x: -6 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0 }}
                className="min-w-0 whitespace-nowrap"
              >
                <span className="block text-sm font-semibold leading-tight text-[var(--foreground)]">
                  ShopSmart Retail
                </span>
                <span className="block text-[11px] text-[var(--muted-foreground)]">
                  Catalog Intelligence
                </span>
              </motion.span>
            )}
          </Link>

          {expanded && (
            <button
              type="button"
              onClick={togglePin}
              aria-label={pinned ? "Unpin sidebar (enable hover collapse)" : "Pin sidebar open"}
              title={pinned ? "Unpin sidebar" : "Pin sidebar open"}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition hover:border-[var(--primary)] hover:text-[var(--foreground)]"
            >
              {pinned ? <PinOff className="h-3.5 w-3.5" /> : <Pin className="h-3.5 w-3.5" />}
            </button>
          )}
        </div>

        {/* Navigation links */}
        {renderLinks(expanded)}

        {/* Bottom theme + API status + collapse chevron */}
        <div className="mt-2 space-y-3 border-t border-[var(--border)] px-3 pt-3">
          {expanded ? (
            <>
              <ThemeSelector />
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--background-secondary)]/55 px-3 py-2.5">
                <StatusIndicator
                  status={apiStatus}
                  label={
                    apiStatus === "online"
                      ? "API Online"
                      : apiStatus === "offline"
                      ? "API Offline"
                      : "Connecting..."
                  }
                />
                {modelId && (
                  <p className="mt-1 truncate font-mono text-[10px] text-[var(--muted-foreground)]" title={modelId}>
                    {modelId}
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={() => {
                  suppressHoverUntilRef.current = Date.now() + 650;
                  onPinnedChange(false);
                  onHoverChange(false);
                  try {
                    window.localStorage.setItem(PIN_KEY, "false");
                  } catch {
                    // ignore
                  }
                }}
                className="flex w-full items-center justify-center gap-1.5 rounded-full border border-[var(--border)] py-1.5 text-[11px] font-medium text-[var(--muted-foreground)] transition hover:border-[var(--primary)] hover:text-[var(--foreground)]"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Collapse
              </button>
            </>
          ) : (
            <div className="flex flex-col items-center gap-2.5">
              <ThemeSelector compact />
              <span
                className="h-2.5 w-2.5 rounded-full"
                title={apiStatus === "online" ? "API Online" : "API Offline"}
                style={{
                  backgroundColor:
                    apiStatus === "online"
                      ? "var(--success)"
                      : apiStatus === "offline"
                      ? "var(--danger)"
                      : "var(--warning)",
                  boxShadow:
                    apiStatus === "online" ? "0 0 10px var(--success)" : undefined,
                }}
              />
              <button
                type="button"
                onClick={togglePin}
                aria-label="Expand sidebar"
                title="Expand sidebar"
                className="flex h-8 w-8 items-center justify-center rounded-full border border-[var(--border)] text-[var(--muted-foreground)] transition hover:border-[var(--primary)] hover:text-[var(--foreground)]"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </motion.aside>

      {/* Mobile glass header bar */}
      <header className="glass-card sticky top-2 z-30 mx-3 mb-4 flex items-center justify-between rounded-2xl px-4 py-2.5 lg:hidden">
        <Link href="/" className="flex items-center gap-2.5">
          <span
            className="flex h-8 w-8 items-center justify-center rounded-xl text-xs font-bold"
            style={{ backgroundColor: "var(--primary)", color: "var(--primary-ink)" }}
          >
            SS
          </span>
          <span className="text-sm font-semibold text-[var(--foreground)]">ShopSmart Retail</span>
        </Link>
        <div className="flex items-center gap-2">
          <span
            className="h-2 w-2 rounded-full"
            style={{
              backgroundColor: apiStatus === "online" ? "var(--success)" : "var(--danger)",
            }}
          />
          <button
            type="button"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation menu"
            className="flex h-9 w-9 items-center justify-center rounded-xl border border-[var(--border)] text-[var(--foreground)]"
          >
            <Menu className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* Mobile drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 bg-black/70 backdrop-blur-sm"
              onClick={() => setMobileOpen(false)}
            />
            <motion.aside
              initial={{ x: -290 }}
              animate={{ x: 0 }}
              exit={{ x: -290 }}
              transition={{ type: "spring", stiffness: 320, damping: 32 }}
              className="glass-card relative z-10 m-3 flex w-[272px] flex-col rounded-[26px] py-4"
            >
              <div className="mb-3 flex items-center justify-between border-b border-[var(--border)] px-4 pb-3">
                <span className="text-sm font-semibold text-[var(--foreground)]">Navigation</span>
                <button
                  type="button"
                  onClick={() => setMobileOpen(false)}
                  aria-label="Close navigation menu"
                  className="rounded-full border border-[var(--border)] p-1.5 text-[var(--muted-foreground)]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              {renderLinks(true, () => setMobileOpen(false))}
              <div className="mt-3 space-y-3 border-t border-[var(--border)] px-4 pt-3">
                <ThemeSelector />
                <StatusIndicator
                  status={apiStatus}
                  label={apiStatus === "online" ? "API Online" : "API Offline"}
                />
              </div>
            </motion.aside>
          </div>
        )}
      </AnimatePresence>
    </>
  );
}
