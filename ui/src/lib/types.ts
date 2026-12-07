// Types match the Python backend's SingleModelRecommender.recommend() response.
// See: src/ensemble.py -> recommend(query).

export type Restaurant = {
  // Required (always returned by backend)
  name: string;
  // Optional fields — backend may omit any of these
  id?: string | number;
  rating?: number | string;
  cuisine?: string;
  category?: string;
  city?: string;
  area?: string;
  location?: string;
  description?: string;
  relevance_score?: number;
  longitude?: number;
  latitude?: number;
};

export type Confidence = "high" | "medium" | "low";
export type ExplanationSource = "local_llm" | "ranker_fallback" | "none";

export type RecommendResponse = {
  query: string;
  ml_ranked: Restaurant[];
  mistral_recommendation: string | null;
  groq_recommendation: string | null;
  final_recommendation: string;
  confidence: Confidence;
  explanation_source?: ExplanationSource;
  error?: string;
};

export type ChatTurn = { role: "you" | "scout"; text: string };