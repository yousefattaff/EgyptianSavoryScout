import { useState } from "react";
import { Search, Sparkles, Star, MapPin, ArrowRight, MessageCircle, Brain, Cpu, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { recommend } from "@/lib/api";
import type { ChatTurn, RecommendResponse, Restaurant } from "@/lib/types";
import heroFood from "@/assets/hero-food.jpg";

export function AklMasr() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RecommendResponse | null>(null);
  const [showMore, setShowMore] = useState(false);
  const [showRaw, setShowRaw] = useState(false);
  const [chat, setChat] = useState<ChatTurn[]>([]);

  const top = result?.ml_ranked?.[0];
  const alternates = result?.ml_ranked?.slice(1, 4) ?? [];

  const handleSearch = async (text: string) => {
    const q = text.trim();
    if (!q || loading) return;
    setLoading(true);
    setError(null);
    setShowMore(false);
    setChat((c) => [...c, { role: "you", text: q }]);
    setQuery("");
    try {
      const res = await recommend(q);
      if (res.error) throw new Error(res.error);
      setResult(res);
      setChat((c) => [...c, { role: "scout", text: res.final_recommendation }]);
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Something went wrong.";
      setError(msg);
      setChat((c) => [...c, { role: "scout", text: `Sorry — ${msg}` }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-background">
      <header className="border-b border-border/60 bg-background/80 backdrop-blur sticky top-0 z-20">
        <div className="mx-auto max-w-5xl px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="h-9 w-9 rounded-xl grid place-items-center text-xl" style={{ background: "var(--gradient-warm)" }}>
              𓂀
            </div>
            <div>
              <h1 className="text-lg font-display font-bold leading-none">Akl Masr</h1>
              <p className="text-xs text-muted-foreground mt-1">Egyptian Food Finder</p>
            </div>
          </div>
        </div>
      </header>

      <section className="relative overflow-hidden">
        <div className="absolute inset-0 -z-10">
          <img src={heroFood} alt="Egyptian feast — koshary, ful, grilled meats" width={1920} height={1080} className="w-full h-full object-cover opacity-25" />
          <div className="absolute inset-0 bg-gradient-to-b from-background/60 via-background/85 to-background" />
        </div>

        <div aria-hidden className="pointer-events-none absolute inset-0 -z-0 overflow-hidden font-display">
          {/* Egyptian food + hieroglyph confetti */}
          <span className="absolute top-6 left-4 text-4xl opacity-30 rotate-[-12deg]">🥙</span>
          <span className="absolute top-16 right-8 text-5xl opacity-30 rotate-[8deg]">🍲</span>
          <span className="absolute bottom-6 left-14 text-4xl opacity-25 rotate-[6deg]">🫓</span>
          <span className="absolute bottom-14 right-16 text-3xl opacity-25 rotate-[-10deg]">🌶️</span>
          <span className="absolute top-1/3 left-1/4 text-3xl opacity-20 rotate-[14deg]">🧆</span>
          <span className="absolute bottom-1/4 right-1/3 text-3xl opacity-20 rotate-[-6deg]">🍵</span>
          <span className="absolute top-1/2 left-8 text-2xl opacity-25">🐪</span>
          <span className="absolute top-8 right-1/3 text-2xl opacity-25">🕌</span>
          <span className="absolute bottom-10 left-1/2 text-2xl opacity-25">🌙</span>
          <span className="absolute top-1/4 right-6 text-2xl opacity-25">⭐</span>
          {/* Hieroglyphs */}
          <span className="absolute top-12 left-1/3 text-3xl opacity-30 text-primary">𓂀</span>
          <span className="absolute bottom-12 right-1/4 text-3xl opacity-30 text-primary">𓋹</span>
          <span className="absolute top-1/2 right-2 text-2xl opacity-25 text-accent">𓆣</span>
          <span className="absolute bottom-1/3 left-4 text-2xl opacity-25 text-accent">𓊽</span>
          <span className="absolute top-1/4 left-1/2 text-xl opacity-20 text-primary">𓏏</span>
          <span className="absolute bottom-6 right-1/2 text-xl opacity-20 text-primary">𓇳</span>
          {/* Pyramid silhouettes */}
          <svg className="absolute bottom-0 left-0 w-40 h-20 opacity-20 text-primary" viewBox="0 0 160 80" fill="currentColor">
            <polygon points="40,80 80,10 120,80" />
            <polygon points="0,80 30,30 60,80" opacity="0.6" />
            <polygon points="100,80 130,25 160,80" opacity="0.6" />
          </svg>
          <svg className="absolute bottom-0 right-0 w-44 h-24 opacity-20 text-accent" viewBox="0 0 160 80" fill="currentColor">
            <polygon points="30,80 70,15 110,80" />
            <polygon points="90,80 120,35 150,80" opacity="0.6" />
          </svg>
        </div>

        <div className="mx-auto max-w-3xl px-6 pt-16 pb-12 text-center">
          <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-primary/10 border border-primary/20 mb-5">
            <span className="text-base">𓂀</span>
            <p className="text-xs uppercase tracking-[0.2em] text-primary font-semibold">
              Ahlan wa sahlan · what shall we eat?
            </p>
            <span className="text-base">𓋹</span>
          </div>
          <h2 className="font-display text-5xl sm:text-6xl font-bold leading-[1.05] mb-6">
            Find the <em className="not-italic" style={{ background: "var(--gradient-ember)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>perfect</em> Egyptian table.
          </h2>

          <form onSubmit={(e) => { e.preventDefault(); handleSearch(query); }} className="relative max-w-2xl mx-auto">
            <div className="flex items-center gap-2 rounded-2xl bg-card border border-border p-2 pl-5" style={{ boxShadow: "var(--shadow-soft)" }}>
              <Search className="h-5 w-5 text-muted-foreground shrink-0" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. spicy grilled food near the Nile"
                disabled={loading}
                className="flex-1 bg-transparent outline-none text-base py-3 placeholder:text-muted-foreground/70"
              />
              <Button type="submit" size="lg" className="rounded-xl gap-2" disabled={loading}>
                {loading ? <><Loader2 className="h-4 w-4 animate-spin" /> Thinking</> : <>Find <ArrowRight className="h-4 w-4" /></>}
              </Button>
            </div>
          </form>

        </div>
      </section>

      <main className="relative mx-auto max-w-5xl px-6 pb-24 space-y-10">
        <div aria-hidden className="pointer-events-none absolute inset-0 -z-0 overflow-hidden">
          <span className="absolute top-10 left-2 text-4xl opacity-20 rotate-[-10deg]">🧆</span>
          <span className="absolute top-32 right-4 text-5xl opacity-20 rotate-[8deg]">🥗</span>
          <span className="absolute top-1/2 left-0 text-4xl opacity-15 rotate-[-6deg]">🫖</span>
          <span className="absolute top-2/3 right-2 text-4xl opacity-20 rotate-[12deg]">🍢</span>
          <span className="absolute bottom-40 left-6 text-3xl opacity-20">🐫</span>
          <span className="absolute bottom-20 right-8 text-3xl opacity-20">🌴</span>
          <span className="absolute bottom-4 left-1/3 text-3xl opacity-20">🔱</span>
          <span className="absolute top-20 left-1/2 text-2xl opacity-25 text-primary">𓆣</span>
          <span className="absolute top-1/2 right-1/4 text-3xl opacity-25 text-accent">𓋹</span>
          <span className="absolute bottom-1/3 left-1/4 text-3xl opacity-25 text-accent">𓂀</span>
          <span className="absolute bottom-10 right-1/3 text-2xl opacity-25 text-primary">𓊽</span>
          <span className="absolute top-1/4 left-1/3 text-2xl opacity-20 text-accent">𓇳</span>
          <span className="absolute top-3/4 left-1/2 text-2xl opacity-20 text-primary">𓏏</span>
          <svg className="absolute top-1/3 right-0 w-32 h-16 opacity-15 text-accent" viewBox="0 0 160 80" fill="currentColor">
            <polygon points="40,80 80,10 120,80" />
          </svg>
          <svg className="absolute bottom-0 left-0 w-40 h-20 opacity-15 text-primary" viewBox="0 0 160 80" fill="currentColor">
            <polygon points="30,80 70,20 110,80" />
            <polygon points="90,80 120,35 150,80" opacity="0.6" />
          </svg>
        </div>
        <div className="relative z-10 space-y-10">
        {error && (
          <div className="rounded-xl border border-destructive/40 bg-destructive/10 p-4 text-sm text-destructive-foreground">{error}</div>
        )}

        {result && top && (
          <TopRecommendation
            r={top}
            result={result}
            onMore={() => setShowMore((v) => !v)}
            showingMore={showMore}
            onToggleRaw={() => setShowRaw((v) => !v)}
            showingRaw={showRaw}
          />
        )}

        {showMore && alternates.length > 0 && (
          <section>
            <h3 className="font-display text-2xl font-bold mb-4">Other strong matches</h3>
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {alternates.map((r, i) => (
                <AlternateCard key={r.id ?? i} r={r} />
              ))}
            </div>
          </section>
        )}



        {!result && !loading && (
          <div className="text-center py-12 text-muted-foreground text-sm">
            Ask above — your recommendation will land here.
          </div>
        )}
        </div>
      </main>

    </div>
  );
}

function TopRecommendation({
  r, result, onMore, showingMore, onToggleRaw, showingRaw,
}: {
  r: Restaurant;
  result: RecommendResponse;
  onMore: () => void;
  showingMore: boolean;
  onToggleRaw: () => void;
  showingRaw: boolean;
}) {
  const rating = typeof r.rating === "string" ? parseFloat(r.rating) : r.rating;
  return (
    <article className="relative overflow-hidden rounded-3xl border border-border bg-card" style={{ boxShadow: "var(--shadow-warm)" }}>
      <div className="absolute top-0 left-0 right-0 h-1" style={{ background: "var(--gradient-ember)" }} />
      <div className="p-6 sm:p-8 grid gap-6 sm:grid-cols-[auto,1fr]">
        <div className="h-24 w-24 sm:h-32 sm:w-32 rounded-2xl grid place-items-center text-5xl sm:text-6xl shrink-0" style={{ background: "var(--gradient-warm)" }}>🍽️</div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-2 flex-wrap">
            <Badge variant="secondary" className="capitalize">confidence: {result.confidence}</Badge>
            {rating != null && !Number.isNaN(rating) && <Stars rating={rating} />}
            {r.relevance_score != null && (
              <span className="text-xs text-muted-foreground">relevance {(r.relevance_score * 100).toFixed(0)}%</span>
            )}
          </div>
          <h2 className="font-display text-3xl sm:text-4xl font-bold mb-3">{r.name}</h2>
          {result.final_recommendation ? (
            <p className="text-lg text-foreground mb-6 leading-relaxed bg-primary/10 p-4 rounded-xl border border-primary/20">
              {result.final_recommendation}
            </p>
          ) : (
            r.description && <p className="text-muted-foreground mb-4 italic">"{r.description}"</p>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-5 text-sm">
            {r.cuisine && <Info icon="🍴" label="Cuisine" value={r.cuisine} />}
            {(r.area || r.city) && (
              <Info icon={<MapPin className="h-3.5 w-3.5" />} label="Area" value={[r.area, r.city].filter(Boolean).join(", ")} />
            )}
            {r.location && <Info icon="📍" label="Address" value={r.location} />}
          </div>

          <div className="flex flex-wrap gap-2">
            <Button variant="outline" onClick={onMore}>{showingMore ? "Hide alternatives" : "See more options"}</Button>
          </div>
        </div>
      </div>
    </article>
  );
}

function AlternateCard({ r }: { r: Restaurant }) {
  const rating = typeof r.rating === "string" ? parseFloat(r.rating) : r.rating;
  return (
    <article className="rounded-2xl border border-border bg-card p-5 hover:-translate-y-1 transition-transform" style={{ boxShadow: "var(--shadow-soft)" }}>
      <div className="flex items-start justify-between mb-3">
        <div className="h-12 w-12 rounded-xl grid place-items-center text-2xl bg-secondary">🍽️</div>
        {rating != null && !Number.isNaN(rating) && <Stars rating={rating} compact />}
      </div>
      <h4 className="font-display text-xl font-bold leading-tight">{r.name}</h4>
      <p className="text-xs text-muted-foreground mb-3">{[r.cuisine, r.area || r.city].filter(Boolean).join(" · ")}</p>
      {r.description && <p className="text-sm leading-snug mb-4 line-clamp-3">{r.description}</p>}
      <div className="flex items-center justify-between text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1"><MapPin className="h-3 w-3" /> {r.location ?? r.area ?? r.city ?? "—"}</span>
        {r.relevance_score != null && <span>{(r.relevance_score * 100).toFixed(0)}%</span>}
      </div>
    </article>
  );
}

function Stars({ rating, compact = false }: { rating: number; compact?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1 text-sm">
      <Star className="h-4 w-4 fill-primary text-primary" />
      <span className="font-semibold">{rating.toFixed(1)}</span>
      {!compact && <span className="text-muted-foreground">/ 5</span>}
    </span>
  );
}

function Info({ icon, label, value }: { icon: React.ReactNode; label: string; value: string }) {
  return (
    <div>
      <p className="text-[10px] uppercase tracking-wider text-muted-foreground mb-0.5 inline-flex items-center gap-1">
        <span>{icon}</span>{label}
      </p>
      <p className="font-semibold text-sm">{value}</p>
    </div>
  );
}

function ModelCard({ icon, label, text }: { icon: React.ReactNode; label: string; text: string }) {
  return (
    <div className="rounded-xl border border-border bg-background/40 p-4">
      <p className="inline-flex items-center gap-1 text-[10px] uppercase tracking-wider font-semibold text-accent mb-1">
        {icon} {label}
      </p>
      <p className="text-sm leading-relaxed text-foreground/90">{text}</p>
    </div>
  );
}