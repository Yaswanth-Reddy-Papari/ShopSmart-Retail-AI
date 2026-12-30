"use client";

import { useEffect, useId, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Loader2, Search } from "lucide-react";
import { api } from "@/lib/api";
import { getCategoryIcon } from "@/lib/categories";
import { useTheme } from "./ThemeProvider";

export interface SuggestionItem {
  title: string;
  category: string;
}

export interface ProductAutocompleteProps {
  id?: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  maxLength?: number;
  required?: boolean;
  onSelectSuggestion?: (item: SuggestionItem) => void;
  closeSignal?: number;
}

/**
 * Live catalog product-title autocomplete using the existing `/api/catalog` endpoint.
 * Triggers after 1 non-whitespace character, debounces 160ms, cancels stale requests,
 * deduplicates titles, prioritizes prefix matches, and never overwrites description
 * or triggers auto-classification.
 */
export function ProductAutocomplete({
  id = "product-title",
  value,
  onChange,
  placeholder = "e.g. Wireless Noise Cancelling Earbuds",
  maxLength = 300,
  required = true,
  onSelectSuggestion,
  closeSignal = 0,
}: ProductAutocompleteProps) {
  const { reducedMotion } = useTheme();
  const [suggestions, setSuggestions] = useState<SuggestionItem[]>([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);

  const rootRef = useRef<HTMLDivElement>(null);
  const reqIdRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const suppressNextFetchRef = useRef(false);
  const listboxId = useId();

  const cancelAndClose = () => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    abortRef.current?.abort();
    reqIdRef.current++;
    setLoading(false);
    setOpen(false);
    setActiveIndex(-1);
  };

  useEffect(() => {
    if (closeSignal > 0) cancelAndClose();
  }, [closeSignal]);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
        setActiveIndex(-1);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, []);

  useEffect(() => {
    if (suppressNextFetchRef.current) {
      suppressNextFetchRef.current = false;
      return;
    }

    const q = value.trim();
    if (q.length < 1) {
      abortRef.current?.abort();
      reqIdRef.current++;
      setSuggestions([]);
      setHasSearched(false);
      setLoading(false);
      setOpen(false);
      setActiveIndex(-1);
      return;
    }

    const currentReqId = ++reqIdRef.current;
    timerRef.current = window.setTimeout(async () => {
      timerRef.current = null;
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setLoading(true);
      setOpen(true);

      try {
        const res = await api.catalog({ page: 1, pageSize: 40, search: q }, ctrl.signal);
        if (currentReqId !== reqIdRef.current) return;

        const lower = q.toLowerCase();
        const seen = new Set<string>();
        const prefixMatches: SuggestionItem[] = [];
        const substrMatches: SuggestionItem[] = [];

        for (const row of res.items) {
          const tLower = row.product_title.toLowerCase();
          if (seen.has(tLower)) continue;
          if (!tLower.includes(lower)) continue;
          seen.add(tLower);
          const item = { title: row.product_title, category: row.category };
          if (tLower.startsWith(lower)) prefixMatches.push(item);
          else substrMatches.push(item);
        }

        const merged = [...prefixMatches, ...substrMatches].slice(0, 8);
        setSuggestions(merged);
        setHasSearched(true);
        setActiveIndex(-1);
      } catch (err) {
        if ((err as Error)?.name === "AbortError") return;
        if (currentReqId === reqIdRef.current) {
          setSuggestions([]);
          setHasSearched(true);
        }
      } finally {
        if (currentReqId === reqIdRef.current) {
          setLoading(false);
        }
      }
    }, 160);

    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      abortRef.current?.abort();
    };
  }, [value]);

  const commitSelection = (item: SuggestionItem) => {
    suppressNextFetchRef.current = true;
    cancelAndClose();
    onChange(item.title);
    onSelectSuggestion?.(item);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      cancelAndClose();
      return;
    }
    if (!open || suggestions.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIndex((prev) => (prev + 1) % suggestions.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIndex((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
    } else if (e.key === "Enter" && activeIndex >= 0 && suggestions[activeIndex]) {
      e.preventDefault();
      commitSelection(suggestions[activeIndex]);
    }
  };

  return (
    <div ref={rootRef} className="relative">
      <div className="relative">
        <input
          id={id}
          type="text"
          role="combobox"
          aria-expanded={open}
          aria-controls={listboxId}
          aria-autocomplete="list"
          aria-activedescendant={activeIndex >= 0 ? `${listboxId}-${activeIndex}` : undefined}
          autoComplete="off"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onFocus={() => {
            if (value.trim().length >= 1 && (suggestions.length > 0 || hasSearched)) {
              setOpen(true);
            }
          }}
          onKeyDown={handleKeyDown}
          maxLength={maxLength}
          placeholder={placeholder}
          className="glass-input w-full px-4 py-3 pr-9 text-sm"
          required={required}
        />
        <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[var(--muted-foreground)]">
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin text-[var(--primary)]" />
          ) : (
            <Search className="h-3.5 w-3.5 opacity-60" />
          )}
        </span>
      </div>

      <AnimatePresence>
        {open && value.trim().length >= 1 && (
          <motion.div
            initial={reducedMotion ? { opacity: 1 } : { opacity: 0, y: -6, scale: 0.985 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reducedMotion ? { opacity: 0 } : { opacity: 0, y: -4, scale: 0.985 }}
            transition={{ duration: reducedMotion ? 0 : 0.16, ease: [0.22, 1, 0.36, 1] }}
            className="absolute left-0 right-0 top-[calc(100%+6px)] z-40 overflow-hidden rounded-2xl border border-[var(--border)] shadow-[0_18px_48px_-14px_rgba(0,0,0,0.88)]"
            style={{
              background:
                "linear-gradient(170deg, color-mix(in srgb, var(--surface-elevated) 92%, black 8%) 0%, color-mix(in srgb, var(--surface) 96%, black 4%) 100%)",
              backdropFilter: "blur(20px) saturate(145%)",
              WebkitBackdropFilter: "blur(20px) saturate(145%)",
            }}
          >
            <ul
              id={listboxId}
              role="listbox"
              aria-label="Catalog product title suggestions"
              className="glass-table-scroll max-h-64 space-y-1 overflow-y-auto p-1.5"
            >
              {loading && suggestions.length === 0 && (
                <li className="flex items-center gap-2 px-3 py-3 text-xs text-[var(--muted-foreground)]">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-[var(--primary)]" />
                  Searching catalog titles...
                </li>
              )}

              {!loading && hasSearched && suggestions.length === 0 && (
                <li className="px-3 py-3 text-xs text-[var(--muted-foreground)]">
                  No catalog titles match &ldquo;{value.trim()}&rdquo;. You can still classify it as a new product.
                </li>
              )}

              {suggestions.map((item, idx) => {
                const Icon = getCategoryIcon(item.category);
                const isActive = idx === activeIndex;
                return (
                  <motion.li
                    key={item.title}
                    id={`${listboxId}-${idx}`}
                    role="option"
                    aria-selected={isActive}
                    initial={reducedMotion ? false : { opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{
                      duration: reducedMotion ? 0 : 0.14,
                      delay: reducedMotion ? 0 : idx * 0.02,
                    }}
                    onMouseEnter={() => setActiveIndex(idx)}
                    onMouseDown={(e) => {
                      e.preventDefault();
                      commitSelection(item);
                    }}
                    className={`flex cursor-pointer items-center justify-between gap-3 rounded-xl border px-3 py-2 text-left transition-colors ${
                      isActive
                        ? "border-[var(--primary)]/50 bg-[var(--primary)]/16 text-[var(--foreground)]"
                        : "border-transparent bg-transparent text-[var(--foreground)]/90 hover:border-[var(--border)] hover:bg-[var(--surface-elevated)]/55"
                    }`}
                  >
                    <span className="flex min-w-0 items-center gap-2.5">
                      <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--background-secondary)]/70 text-[var(--primary)]">
                        <Icon className="h-3.5 w-3.5" />
                      </span>
                      <span className="truncate text-xs font-medium">{item.title}</span>
                    </span>
                    <span className="hidden shrink-0 rounded-full border border-[var(--border)] bg-[var(--background-secondary)]/65 px-2 py-0.5 text-[10px] text-[var(--muted-foreground)] sm:inline-block">
                      {item.category}
                    </span>
                  </motion.li>
                );
              })}
            </ul>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
