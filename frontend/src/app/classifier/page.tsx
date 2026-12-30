"use client";

import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Info,
  RotateCcw,
  ScanSearch,
  Sparkles,
} from "lucide-react";
import { api } from "@/lib/api";
import type { PredictResponse } from "@/lib/types";
import { formatPercent, getCategoryIcon } from "@/lib/categories";
import { EmptyState, GlassCard, PageHeader } from "@/components/GlassUI";
import { AnimatedList } from "@/components/AnimatedList";
import { AnimatedActionButton, FoldSendAction } from "@/components/FoldSendButton";
import { ProductAutocomplete } from "@/components/ProductAutocomplete";

const EXAMPLES = [
  {
    id: "ex-1",
    title: "Wireless Bluetooth Headphones Pro",
    description: "Over-ear headphones with active noise cancellation and 30-hour battery life.",
    tag: "Combined",
  },
  {
    id: "ex-2",
    title: "Stainless Steel Chef Knife Set",
    description: "Sharp kitchen blades with ergonomic handles for slicing and chopping vegetables.",
    tag: "Combined",
  },
  {
    id: "ex-3",
    title: "Adjustable Dog Harness",
    description: "",
    tag: "Title only",
  },
  {
    id: "ex-4",
    title: "Car Jump Starter Power Pack",
    description: "Portable 12V battery booster with LED flashlight for emergency roadside starts.",
    tag: "Combined",
  },
  {
    id: "ex-5",
    title: "Organic Green Tea Bags 100-Pack",
    description: "",
    tag: "Title only",
  },
  {
    id: "ex-6",
    title: "Deep Work by Cal Newport",
    description: "Paperback guide on focused productivity in a distracted world.",
    tag: "Combined",
  },
];

export default function ClassifierPage() {
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [threshold, setThreshold] = useState(0.45);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [closeAcSignal, setCloseAcSignal] = useState(0);

  const runClassification = async () => {
    setCloseAcSignal((n) => n + 1);
    setError(null);
    const cleaned = title.trim();
    if (!cleaned) {
      const msg = "Please enter a product title to classify.";
      setError(msg);
      throw new Error(msg);
    }
    setLoading(true);
    try {
      const res = await api.predict({
        product_title: cleaned,
        description: description.trim() || undefined,
        review_threshold: threshold,
      });
      setResult(res);
      return res;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Prediction failed.";
      setError(msg);
      throw err;
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setTitle("");
    setDescription("");
    setError(null);
    setResult(null);
  };

  const PredictedIcon = result ? getCategoryIcon(result.predicted_category) : Sparkles;

  const exampleItems = EXAMPLES.map((ex) => ({
    id: ex.id,
    title: ex.title,
    subtitle: ex.description || "Title-only inference test",
    badge: ex.tag,
    icon: <ScanSearch className="h-3.5 w-3.5" />,
    data: ex,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Classifier"
        title="AI Product Classifier"
        subtitle="Predict one of 12 categories from a product title and optional description."
      />

      <div className="grid gap-6 lg:grid-cols-5">
        {/* LEFT PANEL: Inputs + Controls + Quick Examples */}
        <GlassCard className="min-w-0 space-y-5 p-6 lg:col-span-3">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void runClassification().catch(() => {});
            }}
            className="space-y-4"
            noValidate
          >
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label htmlFor="product-title" className="text-sm font-medium text-[var(--foreground)]">
                  Product Title <span className="text-[var(--danger)]">*</span>
                </label>
                <span className="rounded-full border border-[var(--border)] bg-[var(--surface-elevated)]/55 px-2.5 py-0.5 text-[11px] font-medium text-[var(--primary)]">
                  {description.trim() ? "Mode: Title + Description" : "Mode: Title Only"}
                </span>
              </div>
              <ProductAutocomplete
                id="product-title"
                value={title}
                onChange={setTitle}
                maxLength={300}
                placeholder="e.g. Wireless Noise Cancelling Earbuds"
                required
                closeSignal={closeAcSignal}
              />
            </div>

            <div>
              <label htmlFor="product-desc" className="mb-1.5 block text-sm font-medium text-[var(--foreground)]">
                Description{" "}
                <span className="text-xs font-normal text-[var(--muted-foreground)]">
                  (optional — improves unseen-family accuracy from 73.44% to 84.91% val)
                </span>
              </label>
              <textarea
                id="product-desc"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                rows={4}
                maxLength={2000}
                placeholder="Optional product specifications, materials, or use case..."
                className="glass-textarea w-full resize-y px-4 py-3 text-sm"
              />
            </div>

            <div className="rounded-2xl border border-[var(--border)] bg-[var(--background-secondary)]/60 p-4">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="threshold-slider" className="font-medium text-[var(--foreground)]">
                  Manual-review confidence threshold
                </label>
                <span className="font-mono text-sm font-semibold text-[var(--primary)] tabular-nums">
                  {Math.round(threshold * 100)}%
                </span>
              </div>
              <input
                id="threshold-slider"
                type="range"
                min={0.15}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="glass-slider mt-3 w-full"
              />
              <p className="mt-1.5 text-[11px] text-[var(--muted-foreground)]">
                Default is 45%. Estimates below this threshold trigger a human-review warning.
              </p>
            </div>

            {error && (
              <div
                className="flex items-start gap-2 rounded-2xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-4 py-3 text-xs text-[var(--danger)]"
                role="alert"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <FoldSendAction
                label="Classify Product"
                pendingLabel="Classifying"
                successLabel="Classified"
                retryLabel="Try again"
                onSend={runClassification}
                width={194}
                height={48}
                radius={15}
              />
              <AnimatedActionButton
                label="Reset"
                successLabel="Cleared"
                icon={RotateCcw}
                variant="secondary"
                onAction={handleReset}
              />
            </div>
          </form>

          <div className="border-t border-[var(--border)] pt-4">
            <p className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
              Quick Test Examples
            </p>
            <AnimatedList
              items={exampleItems}
              maxHeight={240}
              stagger={0.04}
              ariaLabel="Quick product classification examples"
              onItemSelect={(item) => {
                const ex = item.data as (typeof EXAMPLES)[number];
                setTitle(ex.title);
                setDescription(ex.description);
                setError(null);
              }}
            />
          </div>
        </GlassCard>

        {/* RIGHT PANEL: Prediction Result */}
        <GlassCard className="flex min-w-0 flex-col p-6 lg:col-span-2">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-[var(--foreground)]">Prediction Result</h2>
            {result && (
              <span className="rounded-full border border-[var(--border)] bg-[var(--surface-elevated)]/60 px-2.5 py-0.5 font-mono text-[10px] text-[var(--muted-foreground)]">
                {result.input_mode_used}
              </span>
            )}
          </div>

          {!result && !loading && (
            <div className="flex flex-1 items-center justify-center">
              <EmptyState
                icon={Sparkles}
                title="Ready to classify"
                description="Submit a product title or choose a quick example to inspect the predicted category, confidence estimate, and ranked alternatives."
              />
            </div>
          )}

          {loading && !result && (
            <div className="flex flex-1 flex-col items-center justify-center gap-3 py-12 text-sm text-[var(--muted-foreground)]">
              <span className="h-10 w-10 animate-spin rounded-full border-2 border-[var(--border)] border-t-[var(--primary)]" />
              <span>Running semantic inference...</span>
            </div>
          )}

          {result && (
            <div className="mt-4 space-y-4">
              <div
                className="rounded-2xl border border-[var(--primary)]/35 p-4"
                style={{
                  background:
                    "linear-gradient(155deg, color-mix(in srgb, var(--primary) 16%, var(--surface-elevated) 84%) 0%, color-mix(in srgb, var(--surface) 88%, transparent) 100%)",
                  boxShadow: "inset 0 1px 0 rgba(255,255,255,0.18), 0 10px 28px -16px var(--glow)",
                }}
              >
                <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
                  Predicted Category
                </p>
                <div className="mt-2 flex items-center gap-3">
                  <div
                    className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl"
                    style={{
                      backgroundColor: "var(--primary)",
                      color: "var(--primary-ink)",
                      boxShadow: "0 0 20px var(--glow)",
                    }}
                  >
                    <PredictedIcon className="h-5 w-5" />
                  </div>
                  <p className="text-lg font-semibold leading-tight text-[var(--foreground)]">
                    {result.predicted_category}
                  </p>
                </div>

                <div className="mt-4">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-[var(--muted-foreground)]">
                      Model Confidence Estimate
                    </span>
                    <span className="font-mono text-base font-semibold text-[var(--foreground)] tabular-nums">
                      {formatPercent(result.confidence)}
                    </span>
                  </div>
                  <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-black/40">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${Math.max(3, Math.min(100, result.confidence * 100))}%`,
                        backgroundColor: result.manual_review_recommended
                          ? "var(--warning)"
                          : "var(--success)",
                        boxShadow: `0 0 12px ${
                          result.manual_review_recommended ? "var(--warning)" : "var(--success)"
                        }`,
                      }}
                    />
                  </div>
                </div>
              </div>

              {result.manual_review_recommended ? (
                <div className="flex items-start gap-2.5 rounded-2xl border border-[var(--warning)]/40 bg-[var(--warning)]/10 p-3.5 text-xs">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]" />
                  <div>
                    <p className="font-semibold text-[var(--warning)]">Manual review recommended</p>
                    <p className="mt-0.5 text-[var(--muted-foreground)]">{result.review_reason}</p>
                  </div>
                </div>
              ) : (
                <div className="flex items-center gap-2.5 rounded-2xl border border-[var(--success)]/35 bg-[var(--success)]/10 p-3.5 text-xs text-[var(--success)]">
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  <span>
                    Above manual-review threshold ({Math.round(result.manual_review_threshold * 100)}%).
                  </span>
                </div>
              )}

              <div>
                <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
                  Top 3 Alternatives
                </p>
                <div className="space-y-2">
                  {result.top_predictions.map((item, idx) => {
                    const Icon = getCategoryIcon(item.category);
                    const pct = Math.max(2, Math.min(100, item.confidence * 100));
                    return (
                      <div
                        key={item.category}
                        className="rounded-xl border border-[var(--border)] bg-[var(--background-secondary)]/55 px-3 py-2.5"
                      >
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <span className="flex min-w-0 items-center gap-2 font-medium text-[var(--foreground)]">
                            <Icon className="h-3.5 w-3.5 shrink-0 text-[var(--primary)]" />
                            <span className="truncate">
                              #{idx + 1} {item.category}
                            </span>
                          </span>
                          <span className="font-mono text-[var(--muted-foreground)] tabular-nums">
                            {formatPercent(item.confidence)}
                          </span>
                        </div>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-black/35">
                          <div
                            className="h-full rounded-full transition-all duration-500"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: idx === 0 ? "var(--chart-primary)" : "var(--chart-secondary)",
                              opacity: idx === 0 ? 1 : 0.72,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="space-y-1.5 border-t border-[var(--border)] pt-3 text-[11px] text-[var(--muted-foreground)]">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5">
                    <Clock className="h-3.5 w-3.5" /> Server inference
                  </span>
                  <span className="font-mono text-[var(--foreground)] tabular-nums">
                    {result.inference_ms.toFixed(2)} ms
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span>Model version</span>
                  <span className="font-mono text-[var(--foreground)]">{result.model_id}</span>
                </div>
                <p className="flex items-start gap-1.5 pt-1.5 leading-relaxed">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--primary)]" />
                  <span>
                    Confidence is an uncalibrated probability estimate, not validation accuracy or a guarantee of correctness.
                  </span>
                </p>
              </div>
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
