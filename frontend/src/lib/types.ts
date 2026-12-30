export interface CategoryScore {
  category: string;
  confidence: number;
}

export interface PredictResponse {
  predicted_category: string;
  confidence: number;
  confidence_type: string;
  top_predictions: CategoryScore[];
  model_id: string;
  model_name: string;
  input_mode_used: string;
  inference_ms: number;
  manual_review_recommended: boolean;
  manual_review_threshold: number;
  review_reason: string | null;
  cleaned_title: string;
  prediction_id: number | null;
}

export interface BatchPredictionItem {
  row_index: number;
  product_title: string;
  description: string | null;
  predicted_category: string;
  confidence: number;
  input_mode_used: string;
  manual_review_recommended: boolean;
  top_predictions: CategoryScore[];
}

export interface BatchPredictResponse {
  total_rows: number;
  flagged_for_review: number;
  model_id: string;
  inference_ms: number;
  category_counts: Record<string, number>;
  predictions: BatchPredictionItem[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_id: string | null;
  categories_count: number;
  catalog_rows: number;
  reviews_rows: number;
  uptime_seconds: number;
}

export interface CatalogItem {
  product_id: string;
  product_title: string;
  description: string;
  category: string;
  price_inr: number;
  base_title: string;
  variant_label: string;
  family_id: string;
  split: string;
}

export interface CatalogResponse {
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  items: CatalogItem[];
}

export interface AnalyticsOverview {
  catalog: {
    total_products: number;
    categories: number;
    unique_titles: number;
    unique_descriptions: number;
    unique_families: number;
    avg_price_inr: number;
    min_price_inr: number;
    max_price_inr: number;
    missing_values: number;
    exact_duplicates: number;
  };
  reviews_summary: {
    total_reviews: number;
    unique_review_texts: number;
    note: string;
  };
  splits: Record<
    string,
    {
      rows: number;
      row_share: number;
      groups: number;
      group_share: number;
      unique_titles: number;
      unique_descriptions: number;
    }
  >;
  zero_leakage_verified: boolean;
  model_summary: {
    model_id: string;
    model_name: string;
    selected_metrics: Record<string, number | string>;
    criterion_82_status: {
      threshold?: number;
      title_only_val_meets?: boolean;
      title_plus_desc_val_meets?: boolean;
      note?: string;
    };
  };
  ecommerce_tests_note: string;
}

export interface CategoryStat {
  category: string;
  product_count: number;
  family_count: number;
  avg_price_inr: number;
  min_price_inr: number;
  max_price_inr: number;
  avg_title_words: number;
  avg_desc_words: number;
}

export interface ReviewsAnalytics {
  disclaimer: string;
  total_reviews: number;
  unique_product_ids: number;
  unique_review_texts: number;
  avg_rating: number;
  verified_purchase_rate: number;
  contains_image_rate: number;
  sentiment_counts: Record<string, number>;
  rating_counts: Record<string, number>;
  category_counts: Record<string, number>;
  review_text_counts: Record<string, number>;
  rating_vs_sentiment_anomalies: {
    rating_4_or_5_not_positive?: number;
    rating_1_or_2_not_negative?: number;
  };
  id_format_comparison: {
    products_sample?: string[];
    reviews_sample?: string[];
    exact_id_overlap?: number;
    numeric_id_overlap_note?: string;
  };
  category_taxonomy_mismatch: {
    in_products_only?: string[];
    in_reviews_only?: string[];
    shared_exact?: string[];
  };
  review_length_char_mismatch_count: number;
}

export interface HistoryItem {
  id: number;
  created_at: string;
  product_title: string;
  description: string | null;
  predicted_category: string;
  confidence: number;
  input_mode_used: string;
  manual_review_recommended: boolean;
  model_id: string;
}

export interface ModelMetricsResponse {
  baseline_results: {
    majority_class_baseline?: { majority_class: string; val_accuracy: number; val_macro_f1: number };
    title_only?: { val_accuracy: number; val_macro_f1: number; val_family_level_accuracy: number };
    title_plus_description?: { val_accuracy: number; val_macro_f1: number; val_family_level_accuracy: number };
  } | null;
  results_table: Array<Record<string, string | number>>;
  selected_model_metrics: Record<string, number | string>;
  final_test_metrics: Record<string, number | string>;
  per_category_metrics: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: {
    labels?: string[];
    title_plus_desc_val?: number[][];
    title_only_val?: number[][];
    title_plus_desc_test?: number[][];
    title_only_test?: number[][];
  };
  error_analysis: Array<{
    product_title: string;
    true_category: string;
    predicted_category: string;
    confidence: number;
    mode: string;
    split: string;
  }>;
  latency_ms: Record<string, number>;
}

export interface ModelInfoResponse {
  model_loaded: boolean;
  model_id: string;
  model_name: string;
  confidence_type: string;
  manual_review_threshold: number;
  categories: string[];
  metadata: Record<string, unknown>;
}
