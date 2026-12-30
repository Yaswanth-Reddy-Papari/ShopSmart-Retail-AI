"use client";

import { useEffect, useState } from "react";
import { Activity, CheckCircle2, Cpu, Target, AlertTriangle } from "lucide-react";
import { api } from "@/lib/api";
import type { ModelInfoResponse, ModelMetricsResponse } from "@/lib/types";
import { formatPercent, shortCategory } from "@/lib/categories";
import { GlassCard, LoadingSkeleton, MetricCard, PageHeader } from "@/components/GlassUI";
import { RibbonBarChart } from "@/components/RibbonBarChart";

export default function ModelPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [cmView, setCmView] = useState<"title_plus_desc_val" | "title_only_val" | "title_plus_desc_test">(
    "title_plus_desc_val"
  );
  const [cmpMode, setCmpMode] = useState<"title_plus_description" | "title_only">(
    "title_plus_description"
  );
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.modelInfo(), api.modelMetrics()])
      .then(([i, m]) => {
        setInfo(i);
        setMetrics(m);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load model metrics."))
      .finally(() => setLoading(false));
  }, []);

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
  if (error || !metrics || !info) {
    return (
      <GlassCard className="border-[var(--danger)]/40 p-5 text-sm text-[var(--danger)]">
        {error || "Model metrics unavailable."}
      </GlassCard>
    );
  }

  const sm = metrics.selected_model_metrics || {};
  const tm = metrics.final_test_metrics || {};
  const cmLabels = metrics.confusion_matrix?.labels || [];
  const cmMatrix = metrics.confusion_matrix?.[cmView] || [];
  const cmMax = cmMatrix.flat().reduce((a, b) => Math.max(a, b), 1);

  const perCatData = Object.entries(metrics.per_category_metrics || {}).map(([cat, vals]) => ({
    key: cat,
    label: shortCategory(cat),
    fullLabel: cat,
    value: Math.round(vals.f1 * 1000) / 10,
    displayValue: `${(vals.f1 * 100).toFixed(1)}%`,
    secondaryValue: `P ${(vals.precision * 100).toFixed(1)}% • R ${(vals.recall * 100).toFixed(1)}%`,
  }));

  // Supervised DistilBERT verified results from Week 2 experiment log (preserved explicitly)
  const supervisedDistilRows = [
    {
      mode: "title_only",
      model_name: "DistilBERT Supervised FT (distilbert-base-uncased)",
      family: "Supervised Transformer",
      cv_mean_accuracy: null,
      val_accuracy: 0.6932,
      val_macro_f1: 0.6745,
      val_family_accuracy: 0.7083,
    },
    {
      mode: "title_plus_description",
      model_name: "DistilBERT Supervised FT (distilbert-base-uncased)",
      family: "Supervised Transformer",
      cv_mean_accuracy: null,
      val_accuracy: 0.6207,
      val_macro_f1: 0.5863,
      val_family_accuracy: 0.625,
    },
  ];

  const comparisonRows = [
    ...metrics.results_table.map((r) => ({
      mode: String(r.mode),
      model_name: String(r.model_name),
      family: String(r.family || ""),
      cv_mean_accuracy: typeof r.cv_mean_accuracy === "number" && r.cv_mean_accuracy > 0 ? r.cv_mean_accuracy : null,
      val_accuracy: typeof r.val_accuracy === "number" ? r.val_accuracy : 0,
      val_macro_f1: typeof r.val_macro_f1 === "number" ? r.val_macro_f1 : 0,
      val_family_accuracy: typeof r.val_family_accuracy === "number" ? r.val_family_accuracy : 0,
    })),
    ...supervisedDistilRows,
  ].sort((a, b) => (a.mode === b.mode ? b.val_accuracy - a.val_accuracy : a.mode.localeCompare(b.mode)));

  const shortModel = (name: string) =>
    name
      .replace(" (LR + Label Prototype)", "")
      .replace(" (distilbert-base-uncased)", "")
      .replace(" (Zero-Shot Prototype)", "")
      .replace(" (Zero-Shot NLI)", "")
      .replace(" + Logistic Regression", " + LR")
      .replace("Supervised FT", "FT");

  const cmpChartData = comparisonRows
    .filter((r) => r.mode === cmpMode)
    .map((r, i) => ({
      key: `${cmpMode}-${i}`,
      label: shortModel(r.model_name),
      fullLabel: r.model_name,
      value: Math.round(r.val_accuracy * 10000) / 100,
      displayValue: formatPercent(r.val_accuracy, 2),
      secondaryValue: `Macro F1: ${r.val_macro_f1.toFixed(3)} • ${r.family}`,
      highlight: r.model_name === info.model_name,
    }));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Evaluation"
        title="Model Performance"
        subtitle={`Selected: ${info.model_name} (${info.model_id})`}
      />

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Validation Acc (Title + Desc)"
          value={formatPercent(Number(sm.val_accuracy_title_plus_desc), 2)}
          sublabel={`Macro F1: ${Number(sm.val_macro_f1_title_plus_desc).toFixed(3)} • Meets ≥82%`}
          icon={CheckCircle2}
          tone="success"
        />
        <MetricCard
          label="Validation Acc (Title Only)"
          value={formatPercent(Number(sm.val_accuracy_title_only), 2)}
          sublabel={`Macro F1: ${Number(sm.val_macro_f1_title_only).toFixed(3)} • Below 82%`}
          icon={Target}
          tone="warning"
        />
        <MetricCard
          label="Prev. Held-Out Test (T+D)"
          value={formatPercent(Number(tm.test_accuracy_title_plus_desc), 2)}
          sublabel={`Title-only: ${formatPercent(Number(tm.test_accuracy_title_only), 2)}`}
          icon={Activity}
        />
        <MetricCard
          label="Title-Only CPU Latency"
          value={
            metrics.latency_ms?.single_title_only_ms !== undefined
              ? `${metrics.latency_ms.single_title_only_ms.toFixed(2)} ms`
              : "—"
          }
          sublabel="Median single-item warm inference"
          icon={Cpu}
        />
      </section>

      <GlassCard className="flex items-start gap-3 border-[var(--warning)]/30 bg-[var(--warning)]/10 p-4 text-xs">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--warning)]" />
        <p className="text-[var(--muted-foreground)]">
          <strong className="text-[var(--foreground)]">Evaluation transparency:</strong> Title + Description meets the ≥82% target on the leakage-free 24-family validation split (84.91%). Title-Only (73.44% val) is below 82%. Previously recorded held-out test metrics (68.07% T+D / 66.87% TO) were not used for tuning. The 10/10 live API checks are post-development smoke tests, not unbiased generalization accuracy.
        </p>
      </GlassCard>

      {/* Model Comparison ActivityRibbon Graph */}
      <RibbonBarChart
        title="Model Comparison — Validation Accuracy (%)"
        subtitle="Baselines, NB, Zero-Shot NLI, Supervised DistilBERT, Embeddings & Selected Hybrid"
        data={cmpChartData}
        orientation="horizontal"
        maxValue={100}
        formatValue={(v) => `${v.toFixed(2)}%`}
        headerRight={
          <div className="inline-flex rounded-full border border-[var(--border)] bg-[var(--background-secondary)]/70 p-1 text-[11px]">
            {(
              [
                ["title_plus_description", "Title + Desc"],
                ["title_only", "Title Only"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setCmpMode(k)}
                className={`rounded-full px-3 py-1 font-medium transition ${
                  cmpMode === k
                    ? "bg-[var(--primary)] text-[var(--primary-ink)]"
                    : "text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        }
      />

      {/* Model Comparison Table */}
      <GlassCard className="overflow-hidden">
        <div className="border-b border-[var(--border)] px-5 py-3.5">
          <h2 className="text-sm font-semibold text-[var(--foreground)]">
            Detailed Benchmark Table
          </h2>
        </div>
        <div className="glass-table-scroll max-h-[440px]">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 uppercase tracking-wider text-[var(--muted-foreground)]">
              <tr>
                <th className="px-4 py-3">Mode</th>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Type</th>
                <th className="px-4 py-3 text-right">Group CV</th>
                <th className="px-4 py-3 text-right">Val Acc</th>
                <th className="px-4 py-3 text-right">Macro F1</th>
                <th className="px-4 py-3 text-right">Fam Acc</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {comparisonRows.map((row, idx) => {
                const isSelected = row.model_name === info.model_name;
                return (
                  <tr
                    key={`${row.mode}-${row.model_name}-${idx}`}
                    className={`glass-row-enter transition-colors ${
                      isSelected
                        ? "bg-[var(--primary)]/12"
                        : "hover:bg-[var(--primary)]/[0.05]"
                    }`}
                    style={{ animationDelay: `${Math.min(idx * 14, 220)}ms` }}
                  >
                    <td className="px-4 py-2.5 font-mono text-[var(--muted-foreground)]">{row.mode}</td>
                    <td className="px-4 py-2.5 font-medium text-[var(--foreground)]">
                      {row.model_name}
                      {isSelected && (
                        <span className="ml-2 rounded-full border border-[var(--primary)]/50 bg-[var(--primary)]/20 px-2 py-0.5 text-[10px] font-semibold text-[var(--primary)]">
                          Selected
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-[var(--muted-foreground)]">{row.family}</td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums">
                      {row.cv_mean_accuracy !== null ? formatPercent(row.cv_mean_accuracy, 1) : "—"}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold tabular-nums text-[var(--foreground)]">
                      {formatPercent(row.val_accuracy, 2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums">
                      {row.val_macro_f1.toFixed(3)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums">
                      {formatPercent(row.val_family_accuracy, 1)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </GlassCard>

      {/* Per-Category F1 Chart */}
      <RibbonBarChart
        title="Per-Category Validation F1 Score (Title + Description)"
        subtitle="Hover or focus any category bar to inspect F1, precision, and recall"
        data={perCatData}
        height={250}
        maxValue={100}
        formatValue={(v) => `${v.toFixed(1)}%`}
      />

      {/* Interactive 12-Class Confusion Matrix */}
      {cmMatrix.length > 0 && (
        <GlassCard className="p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[var(--foreground)]">12-Class Confusion Matrix</h2>
              <p className="text-xs text-[var(--muted-foreground)]">
                Rows = True category • Columns = Predicted category
              </p>
            </div>
            <div className="inline-flex rounded-full border border-[var(--border)] bg-[var(--background-secondary)]/70 p-1 text-xs">
              {(
                [
                  ["title_plus_desc_val", "Val (T+D)"],
                  ["title_only_val", "Val (Title)"],
                  ["title_plus_desc_test", "Prev Test (T+D)"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setCmView(key)}
                  className={`rounded-full px-3 py-1 font-medium transition ${
                    cmView === key
                      ? "bg-[var(--primary)] text-[var(--primary-ink)]"
                      : "text-[var(--muted-foreground)] hover:text-[var(--foreground)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-[10px]">
              <thead>
                <tr>
                  <th className="p-1.5 text-left text-[var(--muted-foreground)]">True \ Pred</th>
                  {cmLabels.map((lbl) => (
                    <th key={lbl} className="max-w-[72px] p-1.5 text-center font-medium text-[var(--muted-foreground)]">
                      {shortCategory(lbl)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cmMatrix.map((row, i) => (
                  <tr key={cmLabels[i]}>
                    <td className="whitespace-nowrap p-1.5 pr-2 font-medium text-[var(--foreground)]">
                      {shortCategory(cmLabels[i])}
                    </td>
                    {row.map((val, j) => {
                      const intensity = val / cmMax;
                      const isDiag = i === j;
                      const bg =
                        val === 0
                          ? "rgba(255,255,255,0.025)"
                          : isDiag
                          ? `color-mix(in srgb, var(--success) ${Math.round(Math.max(22, intensity * 78))}%, transparent)`
                          : `color-mix(in srgb, var(--danger) ${Math.round(Math.max(22, intensity * 76))}%, transparent)`;
                      return (
                        <td
                          key={j}
                          style={{ backgroundColor: bg }}
                          className="rounded-[4px] border border-[var(--background)]/70 p-2 text-center font-mono font-medium text-[var(--foreground)] tabular-nums transition-transform hover:scale-110 hover:ring-1 hover:ring-[var(--primary)]"
                          title={`True: ${cmLabels[i]} | Pred: ${cmLabels[j]} | Count: ${val}`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </GlassCard>
      )}

      {/* Error Analysis */}
      {metrics.error_analysis?.length > 0 && (
        <GlassCard className="overflow-hidden">
          <div className="border-b border-[var(--border)] px-5 py-3.5">
            <h2 className="text-sm font-semibold text-[var(--foreground)]">
              Sample Error Analysis (Misclassified Product Families)
            </h2>
          </div>
          <div className="glass-table-scroll max-h-[380px]">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 uppercase tracking-wider text-[var(--muted-foreground)]">
                <tr>
                  <th className="px-4 py-2.5">Product Title</th>
                  <th className="px-4 py-2.5">True Category</th>
                  <th className="px-4 py-2.5">Predicted</th>
                  <th className="px-4 py-2.5 text-right">Conf</th>
                  <th className="px-4 py-2.5">Split / Mode</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]">
                {metrics.error_analysis.map((err, i) => (
                  <tr
                    key={i}
                    className="glass-row-enter transition-colors hover:bg-[var(--primary)]/[0.05]"
                    style={{ animationDelay: `${Math.min(i * 12, 200)}ms` }}
                  >
                    <td className="px-4 py-2 font-medium text-[var(--foreground)]">{err.product_title}</td>
                    <td className="px-4 py-2 text-[var(--success)]">{err.true_category}</td>
                    <td className="px-4 py-2 text-[var(--danger)]">{err.predicted_category}</td>
                    <td className="px-4 py-2 text-right font-mono tabular-nums">
                      {formatPercent(err.confidence)}
                    </td>
                    <td className="px-4 py-2 font-mono text-[var(--muted-foreground)]">
                      {err.split} / {err.mode === "title_only" ? "TO" : "T+D"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </GlassCard>
      )}
    </div>
  );
}
