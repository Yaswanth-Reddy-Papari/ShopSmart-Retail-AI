"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  ScanSearch,
} from "lucide-react";
import { api } from "@/lib/api";
import type { AnalyticsOverview, CategoryStat, HistoryItem } from "@/lib/types";
import { formatINR, formatPercent, getCategoryIcon, shortCategory } from "@/lib/categories";
import {
  GlassCard,
  LoadingSkeleton,
  PageHeader,
  StatusIndicator,
} from "@/components/GlassUI";
import { ContextMeter } from "@/components/ContextMeter";
import { RibbonBarChart } from "@/components/RibbonBarChart";
import { ActivityRibbon } from "@/components/ActivityRibbon";
import { AnimatedList } from "@/components/AnimatedList";
import { ThemeSelector } from "@/components/ThemeSelector";

export default function OverviewPage() {
  const [overview, setOverview] = useState<AnalyticsOverview | null>(null);
  const [categories, setCategories] = useState<CategoryStat[]>([]);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.analyticsOverview(), api.analyticsCategories(), api.history(16).catch(() => [])])
      .then(([ov, cat, hist]) => {
        setOverview(ov);
        setCategories(cat.categories);
        setHistory(hist);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load overview."))
      .finally(() => setLoading(false));
  }, []);

  const ribbonData = useMemo(() => {
    // Chronological sequence from real SQLite prediction history (oldest -> newest)
    return [...history].reverse().map((h, i) => ({
      label: `#${i + 1} ${h.product_title.slice(0, 18)}`,
      value: Math.round(h.confidence * 1000) / 10,
      detail: h.predicted_category,
    }));
  }, [history]);

  if (loading) {
    return (
      <div className="space-y-6">
        <LoadingSkeleton className="h-16 w-2/3" />
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[0, 1, 2, 3].map((i) => (
            <LoadingSkeleton key={i} className="h-28" />
          ))}
        </div>
        <LoadingSkeleton className="h-80" />
      </div>
    );
  }

  if (error || !overview) {
    return (
      <GlassCard className="flex items-start gap-3 border-[var(--danger)]/40 p-6 text-sm">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-[var(--danger)]" />
        <div>
          <p className="font-semibold text-[var(--foreground)]">
            Unable to connect to the ShopSmart backend API
          </p>
          <p className="mt-1 text-[var(--muted-foreground)]">
            {error || "Start the FastAPI backend on port 8000 and refresh this page."}
          </p>
        </div>
      </GlassCard>
    );
  }

  const sm = overview.model_summary.selected_metrics || {};
  const valAccBoth = typeof sm.val_accuracy_title_plus_desc === "number" ? sm.val_accuracy_title_plus_desc : 0;
  const valAccTitle = typeof sm.val_accuracy_title_only === "number" ? sm.val_accuracy_title_only : 0;
  const c82 = overview.model_summary.criterion_82_status || {};
  const meets82 = Boolean(c82.title_plus_desc_val_meets);

  const chartData = categories.map((c) => ({
    key: c.category,
    label: shortCategory(c.category),
    fullLabel: c.category,
    value: c.product_count,
    secondaryValue: `${c.family_count} families`,
  }));

  const recentItems = history.slice(0, 6).map((h) => {
    const Icon = getCategoryIcon(h.predicted_category);
    return {
      id: String(h.id),
      title: h.product_title,
      subtitle: `${h.predicted_category} • ${h.input_mode_used === "title_only" ? "Title only" : "Title + Desc"}`,
      meta: formatPercent(h.confidence),
      badge: h.manual_review_recommended ? "Review" : undefined,
      icon: <Icon className="h-4 w-4" />,
    };
  });

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Catalog Intelligence"
        title="ShopSmart Retail"
        subtitle="12-category product classification and catalog analytics."
        actions={
          <>
            <GlassCard className="hidden px-3.5 py-2 sm:block">
              <StatusIndicator status="online" label="API Online" />
            </GlassCard>
            <Link href="/classifier" className="fold-btn-shell">
              <span className="fold-btn-body h-[44px] px-5 text-sm">
                <ScanSearch className="h-4 w-4" />
                Open AI Classifier
                <ArrowRight className="h-4 w-4" />
              </span>
            </Link>
          </>
        }
      />

      {/* Expandable ContextMeter KPI Section (default collapsed, no duplicate KPI cards) */}
      <section>
        <ContextMeter
          defaultOpen={false}
          duration={360}
          radius={22}
          metrics={{
            totalProducts: overview.catalog.total_products,
            uniqueFamilies: overview.catalog.unique_families,
            uniqueTitles: overview.catalog.unique_titles,
            categoryCount: overview.catalog.categories,
            avgPriceLabel: formatINR(overview.catalog.avg_price_inr),
            valAccBothPct: valAccBoth * 100,
            valAccTitleLabel: formatPercent(valAccTitle, 2),
            meets82,
            zeroLeakage: overview.zero_leakage_verified,
          }}
        />
      </section>

      {/* Main Chart + Production Model Status */}
      <section className="grid gap-6 lg:grid-cols-3">
        <div className="min-w-0 lg:col-span-2">
          <RibbonBarChart
            title="Catalog Distribution by Category"
            subtitle="11 categories × 420 records • Pet Supplies × 380 records"
            data={chartData}
            height={260}
            showShare
            unit="products"
            headerRight={
              <Link
                href="/analytics"
                className="text-xs font-medium text-[var(--primary)] hover:underline"
              >
                Full analytics →
              </Link>
            }
          />
        </div>

        <GlassCard className="flex min-w-0 flex-col justify-between gap-4 p-5">
          <div className="space-y-4">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
                Active Production Model
              </p>
              <p className="mt-1.5 text-sm font-semibold text-[var(--foreground)]">
                {overview.model_summary.model_name}
              </p>
              <p className="mt-0.5 font-mono text-[11px] text-[var(--primary)]">
                {overview.model_summary.model_id}
              </p>
            </div>

            <div className="space-y-2 border-t border-[var(--border)] pt-3 text-xs">
              <p className="font-semibold text-[var(--foreground)]">Split Allocation (Rows / Families)</p>
              {Object.entries(overview.splits).map(([name, info]) => (
                <div key={name} className="flex items-center justify-between text-[var(--muted-foreground)]">
                  <span className="capitalize">{name}</span>
                  <span className="font-mono font-medium text-[var(--foreground)] tabular-nums">
                    {info.rows.toLocaleString()} / {info.groups}
                  </span>
                </div>
              ))}
            </div>

            <div className="rounded-2xl border border-[var(--warning)]/30 bg-[var(--warning)]/10 p-3 text-xs text-[var(--foreground)]/90">
              <p className="font-semibold text-[var(--warning)]">Dataset separation enforced</p>
              <p className="mt-0.5 text-[11px] text-[var(--muted-foreground)]">
                {overview.reviews_summary.total_reviews} reviews ({overview.reviews_summary.unique_review_texts} unique texts) remain independent due to ID and taxonomy mismatch.
              </p>
            </div>
          </div>

          <div className="space-y-3 border-t border-[var(--border)] pt-3">
            <div className="lg:hidden">
              <ThemeSelector />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <Link href="/model" className="fold-btn-shell">
                <span className="fold-btn-body fold-btn-secondary h-9 w-full px-2 text-xs">
                  Model Metrics
                </span>
              </Link>
              <Link href="/batch" className="fold-btn-shell">
                <span className="fold-btn-body fold-btn-secondary h-9 w-full px-2 text-xs">
                  Batch CSV
                </span>
              </Link>
            </div>
          </div>
        </GlassCard>
      </section>

      {/* Live Prediction Activity Ribbon + Recent Activity List */}
      <section className="grid gap-6 lg:grid-cols-5">
        <div className="min-w-0 lg:col-span-3">
          <ActivityRibbon
            title="Live Prediction Confidence Sequence"
            subtitle="Ordered estimates from recent persisted SQLite classifications (not accuracy guarantees)"
            data={ribbonData}
            unit="%"
            decimals={1}
            height={162}
            showGrid
            showRange
            showDelta={false}
            emptyMessage="Run a classification in the AI Classifier to populate real confidence activity."
          />
        </div>
        <GlassCard className="min-w-0 p-5 lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[var(--foreground)]">Recent Classifications</h3>
            <Link href="/history" className="text-xs font-medium text-[var(--primary)] hover:underline">
              View all
            </Link>
          </div>
          {recentItems.length === 0 ? (
            <p className="py-8 text-center text-xs text-[var(--muted-foreground)]">
              No persisted predictions yet.
            </p>
          ) : (
            <AnimatedList
              items={recentItems}
              maxHeight={216}
              stagger={0.04}
              ariaLabel="Recent classifications"
            />
          )}
        </GlassCard>
      </section>
    </div>
  );
}
