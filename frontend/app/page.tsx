"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { startRun } from "@/lib/api";
import { BrainCircuit, Database, FileText, Globe, Loader2 } from "lucide-react";

const STAGES_PREVIEW = [
  { icon: Globe,        label: "Discovery & ranking" },
  { icon: FileText,     label: "Web · PDF · Video" },
  { icon: BrainCircuit, label: "Knowledge extraction" },
  { icon: Database,     label: "SFT dataset export" },
];

const EXAMPLE_NAMES = ["Elon Musk", "Sam Altman", "Lex Fridman", "Naval Ravikant"];

export default function HomePage() {
  const router = useRouter();
  const [personName, setPersonName] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const name = personName.trim();
    if (!name) return;
    setLoading(true);
    try {
      const { run_id } = await startRun(name);
      router.push(`/run/${run_id}?person=${encodeURIComponent(name)}`);
    } catch (err) {
      toast.error("Failed to start pipeline", {
        description: err instanceof Error ? err.message : String(err),
      });
      setLoading(false);
    }
  }

  return (
    <main className="flex flex-1 flex-col items-center justify-center px-4 py-16">
      {/* Hero */}
      <div className="mb-10 text-center">
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border bg-muted px-4 py-1.5 text-sm text-muted-foreground">
          <BrainCircuit className="size-4" />
          10-stage agentic pipeline
        </div>
        <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">
          DatasetForge
        </h1>
        <p className="mt-3 max-w-xl text-lg text-muted-foreground">
          Enter any public figure&apos;s name and generate a high-quality fine-tuning
          dataset from web, video, and document sources — automatically.
        </p>
      </div>

      {/* Stage preview */}
      <div className="mb-10 flex flex-wrap justify-center gap-3">
        {STAGES_PREVIEW.map(({ icon: Icon, label }) => (
          <div
            key={label}
            className="flex items-center gap-2 rounded-lg border bg-card px-3 py-2 text-sm"
          >
            <Icon className="size-4 text-primary" />
            {label}
          </div>
        ))}
      </div>

      {/* Form card */}
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle>Start a new run</CardTitle>
          <CardDescription>
            The pipeline will discover sources, extract knowledge, and export QA
            + SFT datasets.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="person">Person name</Label>
              <Input
                id="person"
                placeholder="e.g. Elon Musk"
                value={personName}
                onChange={(e) => setPersonName(e.target.value)}
                disabled={loading}
                autoFocus
              />
            </div>
            <Button type="submit" className="w-full" disabled={loading || !personName.trim()}>
              {loading ? (
                <>
                  <Loader2 className="mr-2 size-4 animate-spin" />
                  Starting pipeline…
                </>
              ) : (
                "Generate dataset"
              )}
            </Button>
          </form>

          <Separator className="my-4" />

          <p className="mb-2 text-xs text-muted-foreground">Try an example:</p>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_NAMES.map((name) => (
              <button
                key={name}
                type="button"
                onClick={() => setPersonName(name)}
                className="rounded-md border bg-muted px-2.5 py-1 text-xs hover:bg-accent transition-colors"
              >
                {name}
              </button>
            ))}
          </div>
        </CardContent>
      </Card>
    </main>
  );
}
