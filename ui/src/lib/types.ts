// Types match the Python backend's MultiModalEnsemble.recommend() response.
// See: src/ensemble.py -> recommend(query) in the edf project.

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

export type RecommendResponse = {
  query: string;
  ml_ranked: Restaurant[];
  phi_recommendation: string | null;
  groq_recommendation: string | null;
  final_recommendation: string;
  confidence: Confidence;
  error?: string;
};

export type ChatTurn = { role: "you" | "scout"; text: string };