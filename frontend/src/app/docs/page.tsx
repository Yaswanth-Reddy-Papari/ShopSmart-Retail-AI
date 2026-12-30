"use client";

import { useState } from "react";
import { BookOpen, ChevronDown, Code2, Cpu, Database, ShieldAlert } from "lucide-react";
import { GlassCard, PageHeader } from "@/components/GlassUI";
import { AnimatedList } from "@/components/AnimatedList";

const ENDPOINTS = [
  ["GET", "/health", "Service health, model status, catalog/review counts"],
  ["GET", "/categories", "All 12 retail categories with counts"],
  ["POST", "/predict", "Classify single product (title required, description optional)"],
  ["POST", "/predict/batch", "Batch classify UTF-8 CSV (max 2 MB / 500 rows)"],
  ["GET", "/catalog", "Paginated, searchable catalog browser"],
  ["GET", "/analytics/overview", "KPI summary, split sizes, leakage verification"],
  ["GET", "/analytics/categories", "Per-category price, length, and variant stats"],
  ["GET", "/analytics/reviews", "Independent reviews analytics & audit warnings"],
  ["GET", "/model/info", "Active model metadata and review threshold"],
  ["GET", "/model/metrics", "Baseline vs candidate metrics & confusion matrices"],
  ["GET / DELETE", "/history", "List or clear persisted SQLite predictions"],
];

const NAV_SECTIONS = [
  { id: "arch", title: "System Architecture", subtitle: "Data, ML, API, and Next.js layers", icon: <Cpu className="h-4 w-4" /> },
  { id: "api", title: "REST API Reference", subtitle: "FastAPI (8000) & optional Flask (5000)", icon: <Code2 className="h-4 w-4" /> },
  { id: "model", title: "Model Artifact & Reload", subtitle: "shopsmart-bge-small-hybrid-v1 offline bundle", icon: <Database className="h-4 w-4" /> },
  { id: "limits", title: "Data Limitations", subtitle: "Repetition, reviews mismatch & JSON task", icon: <ShieldAlert className="h-4 w-4" /> },
];

export default function DocsPage() {
  const [openSec, setOpenSec] = useState<string>("arch");

  const scrollTo = (id: string) => {
    setOpenSec(id);
    const el = document.getElementById(`doc-${id}`);
    el?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Technical Reference"
        title="Documentation"
        subtitle="Concise system architecture, REST API endpoints, model details, and verified dataset constraints."
      />

      <div className="grid gap-6 lg:grid-cols-4">
        <div className="lg:col-span-1">
          <GlassCard className="p-4 lg:sticky lg:top-6">
            <p className="mb-2.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--muted-foreground)]">
              <BookOpen className="h-3.5 w-3.5 text-[var(--primary)]" /> Contents
            </p>
            <AnimatedList
              items={NAV_SECTIONS}
              selectedId={openSec}
              onItemSelect={(item) => scrollTo(item.id)}
              maxHeight={340}
              frame={false}
              showGradients={false}
              ariaLabel="Documentation sections"
            />
          </GlassCard>
        </div>

        <div className="space-y-4 lg:col-span-3">
          {/* Architecture */}
          <GlassCard className="overflow-hidden">
            <button
              id="doc-arch"
              type="button"
              onClick={() => setOpenSec(openSec === "arch" ? "" : "arch")}
              className="flex w-full items-center justify-between px-5 py-4 text-left"
              aria-expanded={openSec === "arch"}
            >
              <span className="text-base font-semibold text-[var(--foreground)]">System Architecture</span>
              <ChevronDown
                className={`h-4 w-4 text-[var(--muted-foreground)] transition-transform ${
                  openSec === "arch" ? "rotate-180" : ""
                }`}
              />
            </button>
            {openSec === "arch" && (
              <div className="space-y-2.5 border-t border-[var(--border)] px-5 py-4 text-sm text-[var(--muted-foreground)]">
                <p>
                  <strong className="text-[var(--foreground)]">Data Layer:</strong> Deterministic cleaning and stratified group-aware 60/20/20 split across 120 product families (seed 42). Zero title, description, or family overlap across splits.
                </p>
                <p>
                  <strong className="text-[var(--foreground)]">ML Layer:</strong> Saved dual-mode pipeline (<code className="rounded bg-black/35 px-1.5 py-0.5 font-mono text-xs text-[var(--primary)]">models/production_pipeline.joblib</code>) supporting both title-only and title+description inference with confidence estimates and manual-review flagging.
                </p>
                <p>
                  <strong className="text-[var(--foreground)]">API Layer:</strong> FastAPI service (port 8000) loading the model once at startup with Pydantic validation and SQLite prediction history, plus an optional Flask adapter (port 5000) reusing the same service singleton.
                </p>
                <p>
                  <strong className="text-[var(--foreground)]">UI Layer:</strong> Next.js 15 App Router + React 19 + TypeScript + Tailwind CSS v4 with 5 selectable dark smoked-glass themes and same-origin <code className="rounded bg-black/35 px-1.5 py-0.5 font-mono text-xs text-[var(--primary)]">/api/*</code> proxy.
                </p>
              </div>
            )}
          </GlassCard>

          {/* API Reference */}
          <GlassCard className="overflow-hidden">
            <button
              id="doc-api"
              type="button"
              onClick={() => setOpenSec(openSec === "api" ? "" : "api")}
              className="flex w-full items-center justify-between px-5 py-4 text-left"
              aria-expanded={openSec === "api"}
            >
              <span className="text-base font-semibold text-[var(--foreground)]">FastAPI Endpoint Reference</span>
              <ChevronDown
                className={`h-4 w-4 text-[var(--muted-foreground)] transition-transform ${
                  openSec === "api" ? "rotate-180" : ""
                }`}
              />
            </button>
            {openSec === "api" && (
              <div className="border-t border-[var(--border)]">
                <div className="glass-table-scroll max-h-[460px]">
                  <table className="w-full min-w-[540px] text-left text-xs">
                    <thead className="border-b border-[var(--border)] bg-[var(--background-secondary)]/70 uppercase tracking-wider text-[var(--muted-foreground)]">
                      <tr>
                        <th className="px-4 py-2.5">Method</th>
                        <th className="px-4 py-2.5">Endpoint</th>
                        <th className="px-4 py-2.5">Purpose</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border)]">
                      {ENDPOINTS.map(([method, path, desc]) => (
                        <tr key={path} className="hover:bg-[var(--primary)]/[0.05]">
                          <td className="whitespace-nowrap px-4 py-2.5">
                            <span className="rounded-md border border-[var(--primary)]/35 bg-[var(--primary)]/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-[var(--primary)]">
                              {method}
                            </span>
                          </td>
                          <td className="whitespace-nowrap px-4 py-2.5 font-mono text-[var(--foreground)]">
                            {path}
                          </td>
                          <td className="px-4 py-2.5 text-[var(--muted-foreground)]">{desc}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </GlassCard>

          {/* Model Details */}
          <GlassCard className="overflow-hidden">
            <button
              id="doc-model"
              type="button"
              onClick={() => setOpenSec(openSec === "model" ? "" : "model")}
              className="flex w-full items-center justify-between px-5 py-4 text-left"
              aria-expanded={openSec === "model"}
            >
              <span className="text-base font-semibold text-[var(--foreground)]">Model Artifact &amp; Example Request</span>
              <ChevronDown
                className={`h-4 w-4 text-[var(--muted-foreground)] transition-transform ${
                  openSec === "model" ? "rotate-180" : ""
                }`}
              />
            </button>
            {openSec === "model" && (
              <div className="space-y-3 border-t border-[var(--border)] px-5 py-4 text-sm text-[var(--muted-foreground)]">
                <p>
                  Active artifact: <code className="rounded bg-black/35 px-1.5 py-0.5 font-mono text-xs text-[var(--primary)]">shopsmart-bge-small-hybrid-v1</code> (113.5 KB joblib wrapper + 128.18 MB offline local <code className="font-mono text-xs">BAAI/bge-small-en-v1.5</code> encoder). Fresh-process reload parity verified at <code className="font-mono text-xs text-[var(--success)]">max_abs_diff = 0.00e+00</code>.
                </p>
                <pre className="overflow-x-auto rounded-2xl border border-[var(--border)] bg-[var(--background)]/80 p-4 font-mono text-xs text-[var(--foreground)]">
{`POST /api/predict
Content-Type: application/json

{
  "product_title": "Wireless Bluetooth Headphones Pro",
  "description": "Over-ear ANC headphones with 30h battery",
  "review_threshold": 0.45
}`}
                </pre>
              </div>
            )}
          </GlassCard>

          {/* Limitations */}
          <GlassCard className="overflow-hidden">
            <button
              id="doc-limits"
              type="button"
              onClick={() => setOpenSec(openSec === "limits" ? "" : "limits")}
              className="flex w-full items-center justify-between px-5 py-4 text-left"
              aria-expanded={openSec === "limits"}
            >
              <span className="text-base font-semibold text-[var(--foreground)]">Important Data &amp; Evaluation Limitations</span>
              <ChevronDown
                className={`h-4 w-4 text-[var(--muted-foreground)] transition-transform ${
                  openSec === "limits" ? "rotate-180" : ""
                }`}
              />
            </button>
            {openSec === "limits" && (
              <div className="border-t border-[var(--border)] px-5 py-4 text-sm text-[var(--muted-foreground)]">
                <ul className="list-disc space-y-1.5 pl-5">
                  <li>
                    <strong className="text-[var(--foreground)]">Catalog repetition:</strong> 5,000 rows represent 120 unique product families × 7 variant suffixes; random row splits leak duplicates and overstate accuracy.
                  </li>
                  <li>
                    <strong className="text-[var(--foreground)]">Reviews separation:</strong> <code className="font-mono text-xs">aiml_product_reviews.csv</code> uses incompatible IDs, a different category taxonomy, and only 8 unique texts — analyzed independently and never merged.
                  </li>
                  <li>
                    <strong className="text-[var(--foreground)]">E-commerce JSON exclusion:</strong> All 50 cases in <code className="font-mono text-xs">aiml_ecommerce_tests.json</code> target <code className="font-mono text-xs">purchase_prediction</code> and cannot evaluate category classification.
                  </li>
                  <li>
                    <strong className="text-[var(--foreground)]">Confidence scores:</strong> Model probability estimates guide manual review; they are uncalibrated estimates, not accuracy guarantees.
                  </li>
                </ul>
              </div>
            )}
          </GlassCard>
        </div>
      </div>
    </div>
  );
}
