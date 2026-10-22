// ===========================================================================
// Backend wiring point for the Python "edf" (Egyptian Food Finder) project.
//
// CLAUDE: To connect the real backend, do ONE of the following:
//
//   Option A — call a hosted FastAPI/Flask wrapper around MultiModalEnsemble:
//     1. Set VITE_API_URL in .env (e.g. https://your-api.example.com)
//     2. Expose POST {VITE_API_URL}/recommend  body: { query: string }
//        returning the RecommendResponse shape in src/lib/types.ts.
//     3. Nothing else in this UI needs to change.
//
//   Option B — keep ensemble.recommend() local and proxy through a route:
//     Implement /api/recommend that calls Python and returns the same JSON.
//
// While the backend is offline, recommend() returns a small mock so the UI
// remains usable. Remove MOCK_FALLBACK once the API is reachable.
// ===========================================================================

import type { RecommendResponse, Restaurant } from "./types";

const API_URL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "");

export async function recommend(query: string): Promise<RecommendResponse> {
  if (API_URL) {
    const res = await fetch(`${API_URL}/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    if (!res.ok) throw new Error(`Backend error ${res.status}`);
    return (await res.json()) as RecommendResponse;
  }
  return mockRecommend(query);
}

// -------- mock fallback (sample Egyptian restaurants, same shape as backend) --
const MOCK: Restaurant[] = [
  { id: 1, name: "Abou El Sid", rating: 4.7, cuisine: "Egyptian", city: "Cairo", area: "Zamalek", location: "Zamalek, Cairo", description: "Classic Egyptian cuisine in a vintage 1940s setting — molokhia, stuffed pigeon, om ali.", relevance_score: 0.92 },
  { id: 2, name: "Koshary Abou Tarek", rating: 4.6, cuisine: "Street Food", city: "Cairo", area: "Downtown", location: "Downtown Cairo", description: "Cairo's most famous koshary house. Cheap, fast, legendary.", relevance_score: 0.88 },
  { id: 3, name: "Sequoia", rating: 4.5, cuisine: "Mediterranean", city: "Cairo", area: "Zamalek", location: "Nile-side, Zamalek", description: "Open-air dining on the tip of Zamalek island. Grilled seafood and mezze.", relevance_score: 0.81 },
  { id: 4, name: "Felfela", rating: 4.4, cuisine: "Egyptian", city: "Cairo", area: "Downtown", location: "Downtown Cairo", description: "Ful, ta'ameya and grilled meats in a kitschy palm-decked dining room since 1959.", relevance_score: 0.78 },
  { id: 5, name: "Zööba", rating: 4.5, cuisine: "Modern Egyptian", city: "Cairo", area: "Zamalek", location: "Multiple branches", description: "Street food reimagined — fresh ful, taameya wraps, hawawshi sliders.", relevance_score: 0.74 },
];

async function mockRecommend(query: string): Promise<RecommendResponse> {
  await new Promise((r) => setTimeout(r, 450));
  const q = query.toLowerCase();
  const ranked = [...MOCK]
    .map((r) => {
      let s = (r.relevance_score ?? 0) * 10;
      if (q.includes("cheap") || q.includes("budget")) s += r.cuisine === "Street Food" ? 5 : 0;
      if (q.includes("nile") || q.includes("view")) s += /nile/i.test(r.location ?? "") ? 5 : 0;
      if (q.includes(r.area?.toLowerCase() ?? "__")) s += 3;
      if (q.includes(r.cuisine?.toLowerCase() ?? "__")) s += 3;
      return { r, s };
    })
    .sort((a, b) => b.s - a.s)
    .map((x) => x.r);

  const top = ranked[0];
  const final = `${top.name} in ${top.area ?? top.city} is a strong match — ${top.description}`;
  return {
    query,
    ml_ranked: ranked.slice(0, 5),
    mistral_recommendation: `I'd send you to ${top.name}. It fits "${query}" well — ${top.cuisine?.toLowerCase()} done the local way.`,
    groq_recommendation: `Try ${top.name}. ${top.description}`,
    final_recommendation: final,
    confidence: "medium",
  };
}