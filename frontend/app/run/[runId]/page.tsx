"use client";

import { use, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { toast } from "sonner";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { PipelineStages } from "@/components/pipeline-stages";
import { RunStatusBadge } from "@/components/run-status-badge";
import { datasetUrl, getStatus, sftDatasetUrl } from "@/lib/api";
import type { RunStatus, StatusResponse } from "@/lib/api";
import { cn } from "@/lib/utils";
import { ArrowLeft, Download } from "lucide-react";

const TOTAL_STAGES = 10;
/** Approximate seconds each stage takes — used to estimate progress */
const STAGE_DURATIONS_S = [10, 8, 30, 60, 30, 15, 15, 45, 45, 15];
const CUMULATIVE_S = STAGE_DURATIONS_S.reduce<number[]>((acc, d, i) => {
  acc.push((acc[i - 1] ?? 0) + d);
  return acc;
}, []);
const TOTAL_S = CUMULATIVE_S[TOTAL_STAGES - 1];

function estimatedStage(elapsedMs: number): number {
  const s = elapsedMs / 1000;
  const idx = CUMULATIVE_S.findIndex((c) => s < c);
  return idx === -1 ? TOTAL_STAGES - 1 : idx;
}

function progressPct(elapsedMs: number, status: RunStatus): number {
  if (status === "done") return 100;
  if (status === "queued") return 0;
  const s = Math.min(elapsedMs / 1000, TOTAL_S - 1);
  return Math.round((s / TOTAL_S) * 95); // cap at 95 until truly done
}

export default function RunPage({ params }: { params: Promise<{ runId: string }> }) {
  const { runId } = use(params);
  const searchParams = useSearchParams();
  const personName = searchParams.get("person") ?? "Unknown";

  const [result, setResult] = useState<StatusResponse | null>(null);
  const [status, setStatus] = useState<RunStatus>("queued");
  const startRef = useRef<number>(Date.now());
  const [elapsed, setElapsed] = useState(0);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Clock tick for progress estimate
  useEffect(() => {
    const tick = setInterval(() => setElapsed(Date.now() - startRef.current), 500);
    return () => clearInterval(tick);
  }, []);

  // Poll status every 3 seconds
  useEffect(() => {
    async function poll() {
      try {
        const data = await getStatus(runId);
        setResult(data);
        setStatus(data.status);
        if (data.status === "done" || data.status === "error") {
          if (intervalRef.current) clearInterval(intervalRef.current);
          if (data.status === "done") toast.success("Pipeline finished!", { description: "Your datasets are ready to download." });
          if (data.status === "error") toast.error("Pipeline failed", { description: data.error });
        }
      } catch (err) {
        toast.error("Could not reach the backend", {
          description: err instanceof Error ? err.message : String(err),
        });
      }
    }
    poll();
    intervalRef.current = setInterval(poll, 3000);
    return () => { if (intervalRef.current) clearInterval(intervalRef.current); };
  }, [runId]);

  const activeStage = estimatedStage(elapsed);
  const pct = progressPct(elapsed, status);

  async function handleDownload(url: string, filename: string) {
    try {
      const res = await fetch(url);
      if (res.status === 404) {
        toast.error("Dataset not available", {
          description:
            "The pipeline completed but generated 0 QA pairs. Check that your LLM API key is set correctly in .env and re-run.",
        });
        return;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (err) {
      toast.error("Download failed", {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  }

  return (
    <main className="mx-auto w-full max-w-2xl px-4 py-10 space-y-6">
      {/* Back */}
      <Link
        href="/"
        className="inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground transition-colors"
      >
        <ArrowLeft className="size-4" />
        New run
      </Link>

      {/* Header card */}
      <Card>
        <CardHeader className="pb-3">
          <div className="flex items-start justify-between gap-3">
            <div>
              <CardTitle className="text-xl">{personName}</CardTitle>
              <p className="mt-1 text-xs text-muted-foreground font-mono">run/{runId}</p>
            </div>
            <RunStatusBadge status={status} />
          </div>
        </CardHeader>
        <CardContent className="space-y-2">
          <Progress value={pct} className="h-2" />
          <p className="text-xs text-muted-foreground text-right">{pct}% complete</p>
        </CardContent>
      </Card>

      {/* Pipeline stages */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-base">Pipeline stages</CardTitle>
        </CardHeader>
        <CardContent>
          <PipelineStages
            status={status}
            activeStage={status === "running" ? activeStage : status === "done" ? TOTAL_STAGES : 0}
          />
        </CardContent>
      </Card>

      {/* Stats & downloads */}
      {status === "done" && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Results</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            {result?.stats && Object.keys(result.stats).length > 0 && (
              <>
                <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                  {Object.entries(result.stats)
                    .filter(([k]) => !["run_id", "person_name", "errors"].includes(k))
                    .map(([k, v]) => (
                      <div key={k} className="rounded-lg border bg-muted/40 px-3 py-2">
                        <dt className="text-xs text-muted-foreground capitalize">
                          {k.replace(/_/g, " ")}
                        </dt>
                        <dd className="mt-0.5 text-lg font-semibold">{String(v)}</dd>
                      </div>
                    ))}
                </dl>
                <Separator />
              </>
            )}
            <div className="flex flex-col gap-3 sm:flex-row">
              <button
                onClick={() => handleDownload(datasetUrl(personName), `${personName}_qa_dataset.json`)}
                className={cn(buttonVariants({ variant: "default" }), "flex-1")}
              >
                <Download className="mr-2 size-4" />
                QA Dataset (.json)
              </button>
              <button
                onClick={() => handleDownload(sftDatasetUrl(personName), `${personName}_sft_dataset.jsonl`)}
                className={cn(buttonVariants({ variant: "outline" }), "flex-1")}
              >
                <Download className="mr-2 size-4" />
                SFT Dataset (.jsonl)
              </button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Error details */}
      {status === "error" && result?.error && (
        <Card className="border-destructive">
          <CardHeader className="pb-2">
            <CardTitle className="text-base text-destructive">Error details</CardTitle>
          </CardHeader>
          <CardContent>
            <pre className="whitespace-pre-wrap rounded bg-muted p-3 text-xs text-muted-foreground">
              {result.error}
            </pre>
          </CardContent>
        </Card>
      )}
    </main>
  );
}
