"use client";

import { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { api } from "@/lib/api";
import type { CatalogResponse } from "@/lib/types";
import { formatINR, getCategoryIcon } from "@/lib/categories";
import { GlassCard, PageHeader } from "@/components/GlassUI";

export default function CatalogPage() {
  const [data, setData] = useState<CatalogResponse | null>(null);
  const [categories, setCategories] = useState<string[]>([]);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("All");
  const [split, setSplit] = useState("All");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .categories()
      .then((res) => setCategories(res.categories.map((c) => c.category)))
      .catch(() => {});
  }, []);

  const loadCatalog = useCallback(() => {
    setLoading(true);
    setError(null);
    api
      .catalog({ page, pageSize: 20, category, search, split })
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load catalog."))
      .finally(() => setLoading(false));
  }, [page, category, search, split]);

  useEffect(() => {
    const timer = setTimeout(loadCatalog, 160);
    return () => clearTimeout(timer);
  }, [loadCatalog]);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Client Dataset"
        title="Product Catalog"
        subtitle="5,000 products across 120 families and fixed splits."
      />

      <GlassCard className="grid gap-3 p-4 sm:grid-cols-4">
        <div className="relative sm:col-span-2">
          <Search className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-[var(--muted-foreground)]" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search by product ID, title, or description..."
            className="glass-input w-full py-2.5 pl-10 pr-3.5 text-sm"
          />
        </div>

        <select
          value={category}
          onChange={(e) => {
            setCategory(e.target.value);
            setPage(1);
          }}
          aria-label="Filter by category"
          className="glass-select px-3.5 py-2.5 text-sm"
        >
          <option value="All">All Categories</option>
          {categories.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>

        <select
          value={split}
          onChange={(e) => {
            setSplit(e.target.value);
            setPage(1);
          }}
          aria-label="Filter by split"
          className="glass-select px-3.5 py-2.5 text-sm"
        >
          <option value="All">All Splits</option>
          <option value="train">Train (60%)</option>
          <option value="val">Validation (20%)</option>
          <option value="test">Test (20%)</option>
        </select>
      </GlassCard>

      {error && (
        <GlassCard className="border-[var(--danger)]/40 p-4 text-sm text-[var(--danger)]">
          {error}
        </GlassCard>
      )}

      <GlassCard className="overflow-hidden">
        <div className="glass-table-scroll max-h-[560px]">
          <table className="w-full min-w-[780px] text-left text-sm">
            <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 text-[11px] font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
              <tr>
                <th className="px-4 py-3.5">ID</th>
                <th className="px-4 py-3.5">Product Title &amp; Description</th>
                <th className="px-4 py-3.5">Category</th>
                <th className="px-4 py-3.5">Variant</th>
                <th className="px-4 py-3.5 text-right">Price</th>
                <th className="px-4 py-3.5">Split</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {loading && (
                <tr>
                  <td colSpan={6} className="px-4 py-10 text-center text-sm text-[var(--muted-foreground)]">
                    Loading products...
                  </td>
                </tr>
              )}
              {!loading && data?.items.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-4 py-10 text-center text-sm text-[var(--muted-foreground)]">
                    No products match the current filters.
                  </td>
                </tr>
              )}
              {!loading &&
                data?.items.map((item, idx) => {
                  const Icon = getCategoryIcon(item.category);
                  return (
                    <tr
                      key={`${data.page}-${item.product_id}`}
                      className="glass-row-enter transition-colors hover:bg-[var(--primary)]/[0.06]"
                      style={{ animationDelay: `${Math.min(idx * 14, 220)}ms` }}
                    >
                      <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-[var(--muted-foreground)] tabular-nums">
                        {item.product_id}
                      </td>
                      <td className="max-w-sm px-4 py-3">
                        <p className="font-medium text-[var(--foreground)]">{item.product_title}</p>
                        <p className="truncate text-xs text-[var(--muted-foreground)]" title={item.description}>
                          {item.description}
                        </p>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--foreground)]">
                          <Icon className="h-3.5 w-3.5 text-[var(--primary)]" />
                          {item.category}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-xs text-[var(--muted-foreground)]">
                        {item.variant_label}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 text-right font-mono text-xs text-[var(--foreground)] tabular-nums">
                        {formatINR(item.price_inr)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3">
                        <span
                          className="rounded-full border px-2.5 py-0.5 text-[11px] font-medium capitalize"
                          style={{
                            borderColor:
                              item.split === "val"
                                ? "var(--success)"
                                : item.split === "test"
                                ? "var(--primary)"
                                : "var(--border)",
                            color:
                              item.split === "val"
                                ? "var(--success)"
                                : item.split === "test"
                                ? "var(--primary)"
                                : "var(--muted-foreground)",
                          }}
                        >
                          {item.split}
                        </span>
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>

        {data && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border)] px-4 py-3 text-xs text-[var(--muted-foreground)]">
            <span className="tabular-nums">
              Showing {data.items.length} of {data.total.toLocaleString()} records (Page {data.page} of{" "}
              {data.total_pages})
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                disabled={page <= 1}
                className="fold-btn-body fold-btn-secondary h-8 w-auto gap-1 px-3 text-xs"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                disabled={page >= data.total_pages}
                className="fold-btn-body fold-btn-secondary h-8 w-auto gap-1 px-3 text-xs"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </GlassCard>
    </div>
  );
}
