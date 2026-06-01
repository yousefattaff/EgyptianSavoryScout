import { createFileRoute } from "@tanstack/react-router";
import { AklMasr } from "@/components/AklMasr";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Akl Masr — Egyptian Food Finder" },
      { name: "description", content: "AI restaurant recommender for Egypt. ML ranker + fine-tuned local model." },
      { property: "og:title", content: "Akl Masr — Egyptian Food Finder" },
      { property: "og:description", content: "Tell Savory Scout what you're craving in Cairo, Alexandria or beyond — get one perfect Egyptian table." },
    ],
  }),
  component: Index,
});

function Index() {
  return <AklMasr />;
}
