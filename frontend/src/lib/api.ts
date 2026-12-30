import type {
  AnalyticsOverview,
  BatchPredictResponse,
  CatalogResponse,
  CategoryStat,
  HealthResponse,
  HistoryItem,
  ModelInfoResponse,
  ModelMetricsResponse,
  PredictResponse,
  ReviewsAnalytics,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "/api";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") message = body.detail;
      else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        message = body.detail[0].msg;
      }
    } catch {
      // keep default message
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthResponse>("/health"),
  categories: () =>
    apiFetch<{ count: number; categories: Array<{ category: string; product_count: number; family_count: number }> }>(
      "/categories"
    ),
  predict: (payload: { product_title: string; description?: string; review_threshold?: number }) =>
    apiFetch<PredictResponse>("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  predictBatch: async (file: File, reviewThreshold?: number): Promise<BatchPredictResponse> => {
    const formData = new FormData();
    formData.append("file", file);
    const qs = reviewThreshold !== undefined ? `?review_threshold=${reviewThreshold}` : "";
    return apiFetch<BatchPredictResponse>(`/predict/batch${qs}`, {
      method: "POST",
      body: formData,
    });
  },
  catalog: (
    params: { page: number; pageSize: number; category?: string; search?: string; split?: string },
    signal?: AbortSignal
  ) => {
    const q = new URLSearchParams({
      page: String(params.page),
      page_size: String(params.pageSize),
    });
    if (params.category && params.category !== "All") q.set("category", params.category);
    if (params.search?.trim()) q.set("search", params.search.trim());
    if (params.split && params.split !== "All") q.set("split", params.split);
    return apiFetch<CatalogResponse>(`/catalog?${q.toString()}`, { signal });
  },
  analyticsOverview: () => apiFetch<AnalyticsOverview>("/analytics/overview"),
  analyticsCategories: () =>
    apiFetch<{ categories: CategoryStat[]; variant_counts: Record<string, number> }>("/analytics/categories"),
  analyticsReviews: () => apiFetch<ReviewsAnalytics>("/analytics/reviews"),
  modelInfo: () => apiFetch<ModelInfoResponse>("/model/info"),
  modelMetrics: () => apiFetch<ModelMetricsResponse>("/model/metrics"),
  history: (limit = 50) => apiFetch<HistoryItem[]>(`/history?limit=${limit}`),
  clearHistory: () => apiFetch<{ deleted: number }>("/history", { method: "DELETE" }),
};
