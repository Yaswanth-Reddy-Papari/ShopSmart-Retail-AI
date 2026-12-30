"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, BarChart3, MessageSquareText, Star, Users } from "lucide-react";
import { api } from "@/lib/api";
import type { CategoryStat, ReviewsAnalytics } from "@/lib/types";
import { formatINR, shortCategory } from "@/lib/categories";
import { GlassCard, LoadingSkeleton, MetricCard, PageHeader } from "@/components/GlassUI";
import { AnimatedList } from "@/components/AnimatedList";
import { RibbonBarChart } from "@/components/RibbonBarChart";
import { RibbonDonutChart } from "@/components/RibbonDonutChart";

export default function AnalyticsPage() {
  const [tab, setTab] = useState<"catalog" | "reviews">("catalog");
  const [cats, setCats] = useState<CategoryStat[]>([]);
  const [variants, setVariants] = useState<Record<string, number>>({});
  const [reviews, setReviews] = useState<ReviewsAnalytics | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.analyticsCategories(), api.analyticsReviews()])
      .then(([c, r]) => {
        setCats(c.categories);
        setVariants(c.variant_counts);
        setReviews(r);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load analytics."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <LoadingSkeleton className="h-16 w-1/2" />
        <div className="grid gap-6 lg:grid-cols-2">
          <LoadingSkeleton className="h-80" />
          <LoadingSkeleton className="h-80" />
        </div>
      </div>
    );
  }
  if (error) {
    return (
      <GlassCard className="border-[var(--danger)]/40 p-5 text-sm text-[var(--danger)]">
        {error}
      </GlassCard>
    );
  }

  const priceData = cats.map((c) => ({
    key: c.category,
    label: shortCategory(c.category),
    fullLabel: c.category,
    value: Math.round(c.avg_price_inr),
    displayValue: formatINR(Math.round(c.avg_price_inr)),
    secondaryValue: `${c.product_count} products`,
  }));

  const variantData = Object.entries(variants).map(([name, count]) => ({
    key: name,
    label: name,
    fullLabel: name,
    value: count,
  }));

  const SENTIMENT_COLORS: Record<string, string> = {
    positive: "var(--success)",
    neutral: "var(--chart-secondary)",
    negative: "var(--danger)",
  };

  const sentimentData = reviews
    ? Object.entries(reviews.sentiment_counts).map(([name, value]) => ({
        name,
        value,
        color: SENTIMENT_COLORS[name] || "var(--chart-secondary)",
      }))
    : [];
  const ratingData = reviews
    ? Object.entries(reviews.rating_counts).map(([rating, count]) => ({
        key: rating,
        label: `${rating}★`,
        fullLabel: `${rating}-Star Reviews`,
        value: count,
      }))
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Business Intelligence"
        title="Retail Analytics"
        subtitle="Catalog metrics and independent reviews audit."
        actions={
          <div className="glass-card inline-flex rounded-full p-1">
            <button
              type="button"
              onClick={() => setTab("catalog")}
              className={`rounded-full px-4 py-1.5 text-xs font-medium transition ${
                tab === "catalog"
                  ? "bg-[var(--primary)] text-[var(--primary-ink)] shadow-[0_0_14px_var(--glow)]"
                  : "text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
              }`}
            >
              Product Catalog
            </button>
            <button
              type="button"
              onClick={() => setTab("reviews")}
              className={`rounded-full px-4 py-1.5 text-xs font-medium transition ${
                tab === "reviews"
                  ? "bg-[var(--primary)] text-[var(--primary-ink)] shadow-[0_0_14px_var(--glow)]"
                  : "text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
              }`}
            >
              Reviews (Independent)
            </button>
          </div>
        }
      />

      {tab === "catalog" && (
        <div className="space-y-6">
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="min-w-0">
              <RibbonBarChart
                title="Average Price by Category (INR)"
                subtitle="Catalog-only — excluded from NLP inputs"
                data={priceData}
                height={250}
                formatValue={(v) => formatINR(v)}
              />
            </div>

            <div className="min-w-0">
              <RibbonBarChart
                title="Title Variant Distribution"
                subtitle="120 families × 7 variants (kept in same split)"
                data={variantData}
                orientation="horizontal"
                barColor="var(--chart-secondary)"
                unit="rows"
                showShare
              />
            </div>
          </div>

          <GlassCard className="overflow-hidden">
            <div className="glass-table-scroll max-h-[440px]">
              <table className="w-full min-w-[740px] text-left text-xs">
                <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 uppercase tracking-wider text-[var(--muted-foreground)]">
                  <tr>
                    <th className="px-4 py-3">Category</th>
                    <th className="px-4 py-3 text-right">Rows</th>
                    <th className="px-4 py-3 text-right">Families</th>
                    <th className="px-4 py-3 text-right">Avg Price</th>
                    <th className="px-4 py-3 text-right">Min–Max Price</th>
                    <th className="px-4 py-3 text-right">Avg Title Words</th>
                    <th className="px-4 py-3 text-right">Avg Desc Words</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]">
                  {cats.map((c, idx) => (
                    <tr
                      key={c.category}
                      className="glass-row-enter transition-colors hover:bg-[var(--primary)]/[0.06]"
                      style={{ animationDelay: `${idx * 18}ms` }}
                    >
                      <td className="px-4 py-2.5 font-medium text-[var(--foreground)]">{c.category}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums">{c.product_count}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums">{c.family_count}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums">{formatINR(c.avg_price_inr)}</td>
                      <td className="px-4 py-2.5 text-right font-mono text-[var(--muted-foreground)] tabular-nums">
                        {formatINR(c.min_price_inr)} – {formatINR(c.max_price_inr)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums">{c.avg_title_words}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums">{c.avg_desc_words}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </GlassCard>
        </div>
      )}

      {tab === "reviews" && reviews && (
        <div className="space-y-6">
          <GlassCard className="flex items-start gap-3 border-[var(--warning)]/35 bg-[var(--warning)]/10 p-4 text-xs">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]" />
            <div>
              <p className="font-semibold text-[var(--warning)]">Independent dataset — not merged with product catalog</p>
              <p className="mt-0.5 text-[var(--muted-foreground)]">{reviews.disclaimer}</p>
            </div>
          </GlassCard>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard label="Total Reviews" value={reviews.total_reviews} icon={MessageSquareText} />
            <MetricCard
              label="Unique Review Texts"
              value={reviews.unique_review_texts}
              icon={BarChart3}
              tone="warning"
            />
            <MetricCard
              label="Exact ID Overlap"
              value={reviews.id_format_comparison.exact_id_overlap ?? 0}
              sublabel="PROD-0195 vs PROD-00001"
              icon={Users}
            />
            <MetricCard
              label="Rating ≥4 Non-Positive"
              value={reviews.rating_vs_sentiment_anomalies.rating_4_or_5_not_positive ?? 0}
              sublabel={`${reviews.review_length_char_mismatch_count} len mismatches`}
              icon={Star}
              tone="danger"
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="min-w-0">
              <RibbonDonutChart
                title="Sentiment Distribution"
                subtitle="Independent review labels (800 records)"
                data={sentimentData}
              />
            </div>

            <div className="min-w-0">
              <RibbonBarChart
                title="Star Rating Distribution"
                subtitle="1★ to 5★ independent review counts"
                data={ratingData}
                height={215}
                unit="reviews"
                showShare
              />
            </div>
          </div>

          <GlassCard className="p-5">
            <h2 className="mb-3 text-sm font-semibold text-[var(--foreground)]">
              All {reviews.unique_review_texts} Repeated Review Templates
            </h2>
            <AnimatedList
              items={Object.entries(reviews.review_text_counts).map(([txt, count], i) => ({
                id: `rev-${i}`,
                title: txt,
                meta: `${count}×`,
                icon: <MessageSquareText className="h-3.5 w-3.5" />,
              }))}
              maxHeight={340}
              stagger={0.04}
              ariaLabel="Repeated review templates"
            />
          </GlassCard>
        </div>
      )}
    </div>
  );
}
