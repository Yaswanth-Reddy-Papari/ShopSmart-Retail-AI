# Frontend Redesign Architecture — ShopSmart Retail

## Design System Overview
The Next.js 15 App Router frontend (`frontend/`) was redesigned into a dark smoked-glass enterprise AI workspace without altering the backend, models, dataset splits, API contracts, or approved submission packages.

## 5 Selectable Dark Themes (`frontend/src/lib/themes.ts`, `frontend/src/app/globals.css`)
- **Midnight Amethyst (Default):** `#0D0B14` base, `#1E1829` surface, `#352E46` elevated, `#6B5F84` secondary accent, `#B8AFCC` accent, `#9280FF` luminous chart accent, `#F4F2FA` foreground.
- **Midnight Nitro:** `#0B0B0C` black, `#093E78` deep blue, `#C5F231` lime accent.
- **Crimson Forest:** `#06110C` forest dark, `#171717` charcoal, `#A31C1B` / `#C72B2A` crimson highlight.
- **Amber Royale:** Deep dark mocha (`#120D09` / `#231911` / `#5B4632`), `#F4D9A0` champagne gold, `#C8792C` burnt amber.
- **Velvet Gold:** `#141117` / `#26212C` charcoal-plum, `#6B587C` dusty purple, `#F3BF4C` gold accent.

All themes persist in `localStorage` (`shopsmart-theme-id`) with a pre-hydration inline script in `src/app/layout.tsx` to prevent theme flashing and enforce `color-scheme: dark`.

## Original Supplied Components Integrated (`frontend/src/components/vendor/`)
Exact user-supplied component sources and CSS from `UI_REFERENCES/` are preserved under `src/components/vendor/` and wired via thin, theme-adaptive TypeScript wrappers in `src/components/`:

- **`AmbientBackground.tsx` → `vendor/AeroShards.jsx` + `vendor/AeroShards.css` (`vgpu` WebGPU):** Persistent fixed-position WebGPU glass-shard background synchronized with all 5 themes (`#896ABD` / `#A855F7` for Midnight Amethyst, `shardColor`/`shardAccent` for other themes), `markers="plus"`, adaptive count (`1650` desktop / `1300` laptop / `750` mobile), `dpr={1.75}`, hidden-tab pause, and reduced-motion respect. Includes a small documented patch adding optional `attractCursor` prop (default `false`) to `AeroShards.jsx` so shards smoothly attract toward and follow the pointer ray with damping. Falls back cleanly to `FallbackCanvasShards` (Canvas2D, 148/105/68 diamonds + trailing crystalline particles + cursor attraction) when WebGPU or a GPU adapter is unavailable or `onError` fires.
- **`ContextMeter.tsx`:** Expandable Catalog Overview meter built to the React Bits ContextMeter interaction contract (`48` circular segments, `defaultOpen={false}`, `duration={360}`, `radius={22}`, `motion`, `@hugeicons/react`). Displays the 4 verified platform KPIs (`5,000` products, `12` categories, `84.91%` val accuracy T+D with `73.44%` title-only detail, `Zero Overlap` leakage check) with no token terminology or fabricated combined percentages. *(No supplied ContextMeter source file was present in `UI_REFERENCES/`.)*
- **`ProductAutocomplete.tsx`:** Live single-letter catalog title autocomplete using existing `/api/catalog` (`AbortController`, 160ms debounce, stale-request cancellation, prefix-first deduplication, max 8 suggestions, keyboard ArrowUp/ArrowDown/Enter/Escape, click/outside-click handling, no description overwrite, no auto-classification).
- **`RibbonBarChart.tsx` & `RibbonDonutChart.tsx`:** Categorical and proportional chart components styled in the original `ActivityRibbon` glass language (rolling animated readouts, dashed grid guides, luminous selected mark, theme-synchronized accents, zero fabricated trends) used across Overview, Retail Analytics, and Model Performance.
- **`ActivityRibbon.tsx` → `vendor/ActivityRibbonOrig.jsx` + `vendor/ActivityRibbon.css`:** Original rolling-digit animated ribbon chart with monotone spline, hairline scrubber, stamp badge, range guides, and keyboard navigation. Wrapped with `ResizeObserver` sizing and theme overrides (`.shopsmart-ribbon-wrap`), displaying genuine chronological SQLite prediction confidence history.
- **`AnimatedList.tsx` → `vendor/AnimatedListOrig.jsx` + `vendor/AnimatedList.css`:** Original staggered `pop` glossy tile list with frosted frame rim, smooth scroll fade gradients, custom themed scrollbars, arrow/Home/End keyboard navigation, and sliding spring selection ring.
- **`FoldSendButton.tsx` → `vendor/FoldSendOrig.jsx` + `vendor/FoldSend.css` (`motion`):** Original origami-wing perspective fold button (`480ms` fold, `570ms` flight, `1700ms` reset delay) wired to primary async actions (`Classify Product`, `Run Batch`). Secondary controls (`Reset`, `Refresh`, `Template CSV`, `Export CSV`, `Clear History`) use `AnimatedActionButton` with contextual Lucide icons sharing the same timing language. Scoped CSS (`.shopsmart-fold-send[data-state="done"] .fold-send__surface`) keeps the done-state pill full width so longer labels never clip.

## Remaining Fallback & Shell Components (`frontend/src/components/`)
- **`ArcCursorLayer.tsx`:** Lightweight Canvas2D theme-aware continuous glowing cursor line trail with tapered fade and micro-diamond particles (`pointer-events: none`, hidden-tab pause, disabled on touch and reduced motion). *(The official licensed React Bits Pro Arc Cursor was NOT installed or bypassed because `REACTBITS_LICENSE_KEY` is not configured.)*
- **`MorphingSidebar.tsx`:** Refined floating glossy vertical glass capsule (`sidebar-capsule-surface`) morphing smoothly with spring animation between Collapsed (`80px`, circular icon wells, tooltips, compact theme swatch) and Expanded (`268px`, contrasting floating active pill, full labels, persisted pin toggle, integrated `ThemeSelector`, live API status).
- **`ThemeProvider.tsx`, `ThemeSelector.tsx`, `GlassUI.tsx`, `AppShell.tsx`:** Core theme context, 5-palette selector, `GlassCard`, `PageHeader`, `MetricCard`, `AnimatedNumber`, `StatusIndicator`, `LoadingSkeleton`, `EmptyState`, `GlassDialog`.

## Routes Preserved
`/` (Overview) · `/classifier` · `/catalog` · `/batch` · `/analytics` · `/model` · `/history` · `/docs`
