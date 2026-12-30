"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, History, RefreshCw, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type { HistoryItem } from "@/lib/types";
import { formatPercent, getCategoryIcon } from "@/lib/categories";
import { EmptyState, GlassCard, GlassDialog, PageHeader } from "@/components/GlassUI";
import { AnimatedList } from "@/components/AnimatedList";
import { AnimatedActionButton } from "@/components/FoldSendButton";

export default function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const rows = await api.history(100);
      setItems(rows);
      return rows;
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to load history.";
      setError(msg);
      throw err;
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void load().catch(() => {});
  }, []);

  const handleConfirmClear = async () => {
    await api.clearHistory();
    setConfirmOpen(false);
    await load();
  };

  const recentList = items.slice(0, 6).map((item) => {
    const Icon = getCategoryIcon(item.predicted_category);
    return {
      id: String(item.id),
      title: item.product_title,
      subtitle: `${item.predicted_category} • ${item.input_mode_used}`,
      meta: formatPercent(item.confidence),
      badge: item.manual_review_recommended ? "Review" : "OK",
      icon: <Icon className="h-4 w-4" />,
    };
  });

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="SQLite Audit Log"
        title="Prediction History"
        subtitle="Persisted single-item classifications recorded locally with UTC timestamps and review flags."
        actions={
          <>
            <AnimatedActionButton
              label="Refresh"
              loadingLabel="Refreshing..."
              successLabel="Updated"
              icon={RefreshCw}
              variant="secondary"
              size="compact"
              onAction={load}
            />
            <AnimatedActionButton
              label="Clear History"
              icon={Trash2}
              variant="danger"
              size="compact"
              disabled={items.length === 0}
              onAction={() => setConfirmOpen(true)}
            />
          </>
        }
      />

      {error && (
        <GlassCard className="border-[var(--danger)]/40 p-4 text-sm text-[var(--danger)]">
          {error}
        </GlassCard>
      )}

      {items.length > 0 && (
        <GlassCard className="p-5">
          <h2 className="mb-3 text-sm font-semibold text-[var(--foreground)]">Recent Activity</h2>
          <AnimatedList items={recentList} maxHeight={260} stagger={0.04} ariaLabel="Recent prediction history" />
        </GlassCard>
      )}

      <GlassCard className="overflow-hidden">
        <div className="border-b border-[var(--border)] px-5 py-3.5 text-xs text-[var(--muted-foreground)]">
          Complete history table (timestamps formatted in local browser timezone with UTC reference)
        </div>
        <div className="glass-table-scroll max-h-[520px]">
          <table className="w-full min-w-[760px] text-left text-xs">
            <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 uppercase tracking-wider text-[var(--muted-foreground)]">
              <tr>
                <th className="px-4 py-3">Timestamp (Local / UTC)</th>
                <th className="px-4 py-3">Product Title</th>
                <th className="px-4 py-3">Predicted Category</th>
                <th className="px-4 py-3 text-right">Confidence</th>
                <th className="px-4 py-3">Mode</th>
                <th className="px-4 py-3">Review Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {loading && (
                <tr>
                  <td colSpan={6} className="px-4 py-10 text-center text-[var(--muted-foreground)]">
                    Loading prediction history...
                  </td>
                </tr>
              )}
              {!loading && items.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-4 py-8">
                    <EmptyState
                      icon={History}
                      title="No predictions recorded yet"
                      description="Run a classification in the AI Classifier to populate your local SQLite audit trail."
                    />
                  </td>
                </tr>
              )}
              {!loading &&
                items.map((item, idx) => {
                  const Icon = getCategoryIcon(item.predicted_category);
                  const d = new Date(item.created_at);
                  return (
                    <tr
                      key={item.id}
                      className="glass-row-enter transition-colors hover:bg-[var(--primary)]/[0.05]"
                      style={{ animationDelay: `${Math.min(idx * 14, 200)}ms` }}
                    >
                      <td className="whitespace-nowrap px-4 py-3 font-mono text-[var(--muted-foreground)] tabular-nums">
                        <span className="block text-[var(--foreground)]">{d.toLocaleString()}</span>
                        <span className="text-[10px]">{d.toISOString().replace("T", " ").slice(0, 19)} UTC</span>
                      </td>
                      <td className="max-w-xs px-4 py-3 font-medium text-[var(--foreground)]">
                        {item.product_title}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <span className="inline-flex items-center gap-1.5 text-[var(--foreground)]">
                          <Icon className="h-3.5 w-3.5 text-[var(--primary)]" />
                          {item.predicted_category}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-right font-mono tabular-nums text-[var(--foreground)]">
                        {formatPercent(item.confidence)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 font-mono text-[var(--muted-foreground)]">
                        {item.input_mode_used}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        {item.manual_review_recommended ? (
                          <span className="inline-flex items-center gap-1 rounded-full border border-[var(--warning)]/40 bg-[var(--warning)]/12 px-2.5 py-0.5 font-medium text-[var(--warning)]">
                            <AlertTriangle className="h-3 w-3" /> Manual review required
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full border border-[var(--success)]/35 bg-[var(--success)]/10 px-2.5 py-0.5 font-medium text-[var(--success)]">
                            <CheckCircle2 className="h-3 w-3" /> No review flag
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </GlassCard>

      <GlassDialog
        open={confirmOpen}
        title="Clear all prediction history?"
        description="This permanently deletes all recorded predictions from the local SQLite history database. This action cannot be undone."
        onClose={() => setConfirmOpen(false)}
      >
        <div className="flex items-center justify-end gap-2.5">
          <button
            type="button"
            onClick={() => setConfirmOpen(false)}
            className="fold-btn-body fold-btn-secondary h-9 w-auto px-4 text-xs"
          >
            Cancel
          </button>
          <AnimatedActionButton
            label="Confirm Delete"
            loadingLabel="Deleting..."
            successLabel="Deleted"
            icon={Trash2}
            variant="danger"
            size="compact"
            onAction={handleConfirmClear}
          />
        </div>
      </GlassDialog>
    </div>
  );
}
