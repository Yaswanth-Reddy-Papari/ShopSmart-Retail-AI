"use client";

import AnimatedListOrig from "./vendor/AnimatedListOrig.jsx";
import { useTheme } from "./ThemeProvider";

export interface AnimatedListItem<T = unknown> {
  id: string;
  title: string;
  subtitle?: string;
  meta?: string;
  badge?: string;
  icon?: React.ReactNode;
  data?: T;
}

export interface AnimatedListProps<T = unknown> {
  items: AnimatedListItem<T>[];
  onItemSelect?: (item: AnimatedListItem<T>, index: number) => void;
  maxHeight?: number | string;
  gap?: number;
  stagger?: number;
  fadeSize?: number;
  frame?: boolean;
  showGradients?: boolean;
  selectOnHover?: boolean;
  enableArrowNavigation?: boolean;
  loop?: boolean;
  initialSelectedIndex?: number;
  selectedId?: string;
  className?: string;
  ariaLabel?: string;
}

/**
 * Thin themed wrapper around the ORIGINAL supplied AnimatedList component.
 * Preserves exact SPRING linear() pop motion, frosted frame rim, smooth mask fades,
 * arrow/Home/End keyboard navigation, and sliding spring selection ring.
 */
export function AnimatedList<T = unknown>({
  items,
  onItemSelect,
  maxHeight = 400,
  gap = 8,
  stagger = 0.05,
  fadeSize = 56,
  frame = true,
  showGradients = true,
  selectOnHover = true,
  enableArrowNavigation = true,
  loop = false,
  initialSelectedIndex = -1,
  selectedId,
  className = "",
}: AnimatedListProps<T>) {
  const { theme } = useTheme();

  const resolvedSelected = selectedId
    ? items.findIndex((i) => i.id === selectedId)
    : initialSelectedIndex;

  const origItems = items.map((item) => ({
    id: item.id,
    icon: item.icon,
    title: item.title,
    description: item.subtitle,
    meta: item.badge ? (item.meta ? `${item.meta} • ${item.badge}` : item.badge) : item.meta,
  }));

  return (
    <AnimatedListOrig
      items={origItems}
      onItemSelect={(_, index) => {
        if (items[index]) onItemSelect?.(items[index], index);
      }}
      initialSelectedIndex={resolvedSelected}
      selectOnHover={selectOnHover}
      enableArrowNavigation={enableArrowNavigation}
      loop={loop}
      animation="pop"
      animateOnce={false}
      stagger={stagger}
      showGradients={showGradients}
      fadeSize={fadeSize}
      displayScrollbar
      frame={frame}
      theme="dark"
      accentColor={theme.vars.primary}
      radius={14}
      gap={gap}
      width="100%"
      maxHeight={maxHeight}
      className={className}
      style={{
        "--al-frame": "var(--surface-glass)",
        "--al-frame-edge": "var(--border)",
        "--al-frame-highlight": "var(--glass-highlight)",
        "--al-tile":
          "linear-gradient(180deg, color-mix(in srgb, var(--surface-elevated) 72%, transparent) 0%, color-mix(in srgb, var(--surface) 88%, transparent) 100%)",
        "--al-tile-edge": "var(--border)",
        "--al-tile-highlight": "var(--glass-highlight)",
        "--al-well": "color-mix(in srgb, var(--primary) 14%, transparent)",
        "--al-ink": "var(--foreground)",
        "--al-muted": "var(--muted-foreground)",
        "--al-thumb": "var(--scrollbar-thumb)",
      }}
    />
  );
}
