"use client";

import { useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, Download, FileSpreadsheet, Upload } from "lucide-react";
import { api } from "@/lib/api";
import type { BatchPredictResponse } from "@/lib/types";
import { formatPercent, getCategoryIcon } from "@/lib/categories";
import { GlassCard, MetricCard, PageHeader } from "@/components/GlassUI";
import { AnimatedActionButton, FoldSendAction } from "@/components/FoldSendButton";

export default function BatchPage() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BatchPredictResponse | null>(null);

  const handleRunBatch = async () => {
    setError(null);
    if (!file) {
      const msg = "Select a UTF-8 CSV file containing a 'product_title' column.";
      setError(msg);
      throw new Error(msg);
    }
    setLoading(true);
    try {
      const res = await api.predictBatch(file);
      setResult(res);
      return res;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Batch prediction failed.";
      setError(msg);
      throw err;
    } finally {
      setLoading(false);
    }
  };

  const downloadTemplate = () => {
    const csv =
      "product_title,description\n" +
      '"Bluetooth Wireless Mouse","Ergonomic silent optical mouse with USB receiver"\n' +
      '"Stainless Steel Water Bottle 1L","Double-wall insulated flask for travel and gym"\n' +
      '"Dog Chew Rope Toy",""\n';
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "shopsmart_batch_template.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportResults = () => {
    if (!result) return;
    const header = "row_index,product_title,predicted_category,confidence,input_mode,manual_review\n";
    const rows = result.predictions
      .map(
        (p) =>
          `${p.row_index},"${p.product_title.replace(/"/g, '""')}","${p.predicted_category}",${p.confidence},${p.input_mode_used},${p.manual_review_recommended}`
      )
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "shopsmart_batch_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Bulk Processing"
        title="Batch Classification"
        subtitle="Upload a UTF-8 CSV (max 2 MB / 500 rows) with a required product_title column and optional description column."
        actions={
          <AnimatedActionButton
            label="Template CSV"
            successLabel="Downloaded"
            icon={Download}
            variant="secondary"
            size="compact"
            onAction={downloadTemplate}
          />
        }
      />

      <GlassCard className="space-y-4 p-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) {
              setFile(dropped);
              setError(null);
            }
          }}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition ${
            dragOver
              ? "border-[var(--primary)] bg-[var(--primary)]/10"
              : "border-[var(--border)] bg-[var(--background-secondary)]/50 hover:border-[var(--primary)]/60"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => {
              setFile(e.target.files?.[0] || null);
              setError(null);
            }}
          />
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--border)] bg-[var(--surface-elevated)]/65 text-[var(--primary)]">
            <Upload className="h-5 w-5" />
          </div>
          {file ? (
            <>
              <p className="text-sm font-semibold text-[var(--foreground)]">{file.name}</p>
              <p className="mt-1 font-mono text-xs text-[var(--muted-foreground)] tabular-nums">
                {(file.size / 1024).toFixed(1)} KB • Click to replace
              </p>
            </>
          ) : (
            <>
              <p className="text-sm font-medium text-[var(--foreground)]">
                Drop your CSV file here or click to browse
              </p>
              <p className="mt-1 text-xs text-[var(--muted-foreground)]">
                UTF-8 CSV • max 2 MB • max 500 rows • requires product_title
              </p>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-[var(--muted-foreground)]">
            {loading ? "Processing real model predictions (indeterminate duration)..." : "Ready for batch upload."}
          </p>
          <FoldSendAction
            label="Run Batch"
            pendingLabel="Processing"
            successLabel="Batch Ready"
            retryLabel="Try again"
            onSend={handleRunBatch}
            width={176}
            height={48}
            radius={15}
          />
        </div>

        {error && (
          <div className="flex items-start gap-2 rounded-2xl border border-[var(--danger)]/40 bg-[var(--danger)]/10 px-4 py-3 text-xs text-[var(--danger)]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </GlassCard>

      {result && (
        <div className="space-y-5">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard label="Processed Rows" value={result.total_rows} icon={FileSpreadsheet} />
            <MetricCard
              label="Flagged for Review"
              value={result.flagged_for_review}
              icon={AlertTriangle}
              tone={result.flagged_for_review > 0 ? "warning" : "success"}
            />
            <MetricCard
              label="Categories Predicted"
              value={Object.keys(result.category_counts).length}
              icon={CheckCircle2}
            />
            <MetricCard
              label="Total Latency"
              value={`${result.inference_ms.toFixed(1)} ms`}
              sublabel={result.model_id}
              icon={Upload}
            />
          </div>

          <GlassCard className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-5 py-3.5">
              <h2 className="text-sm font-semibold text-[var(--foreground)]">Batch Predictions</h2>
              <AnimatedActionButton
                label="Export CSV"
                successLabel="Exported"
                icon={Download}
                variant="secondary"
                size="compact"
                onAction={exportResults}
              />
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] text-left text-xs">
                <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 uppercase tracking-wider text-[var(--muted-foreground)]">
                  <tr>
                    <th className="px-4 py-3">#</th>
                    <th className="px-4 py-3">Product Title</th>
                    <th className="px-4 py-3">Predicted Category</th>
                    <th className="px-4 py-3 text-right">Confidence</th>
                    <th className="px-4 py-3">Mode</th>
                    <th className="px-4 py-3">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)]">
                  {result.predictions.map((p) => {
                    const Icon = getCategoryIcon(p.predicted_category);
                    return (
                      <tr key={p.row_index} className="hover:bg-[var(--primary)]/[0.06]">
                        <td className="px-4 py-2.5 font-mono text-[var(--muted-foreground)] tabular-nums">
                          {p.row_index + 1}
                        </td>
                        <td className="max-w-sm px-4 py-2.5 font-medium text-[var(--foreground)]">
                          {p.product_title}
                        </td>
                        <td className="px-4 py-2.5">
                          <span className="inline-flex items-center gap-1.5 text-[var(--foreground)]">
                            <Icon className="h-3.5 w-3.5 text-[var(--primary)]" />
                            {p.predicted_category}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[var(--foreground)]">
                          {formatPercent(p.confidence)}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[var(--muted-foreground)]">
                          {p.input_mode_used}
                        </td>
                        <td className="px-4 py-2.5">
                          <span
                            className="rounded-full border px-2 py-0.5 text-[10px] font-medium"
                            style={{
                              borderColor: p.manual_review_recommended ? "var(--warning)" : "var(--success)",
                              color: p.manual_review_recommended ? "var(--warning)" : "var(--success)",
                            }}
                          >
                            {p.manual_review_recommended ? "Review" : "OK"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </GlassCard>
        </div>
      )}
    </div>
  );
}
