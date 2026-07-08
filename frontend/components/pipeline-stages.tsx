"use client";

import { CheckCircle2, Circle, Loader2, XCircle } from "lucide-react";
import type { RunStatus } from "@/lib/api";

const STAGES = [
  { id: 1, name: "Discovery",           desc: "Finding public sources about the person" },
  { id: 2, name: "Source Ranking",      desc: "Scoring & prioritising discovered sources" },
  { id: 3, name: "Web Scraping",        desc: "Extracting text from websites" },
  { id: 4, name: "Video Transcription", desc: "Downloading & transcribing YouTube videos" },
  { id: 5, name: "PDF Extraction",      desc: "Parsing PDFs and documents" },
  { id: 6, name: "Cleaning",            desc: "Deduplicating and removing boilerplate" },
  { id: 7, name: "Semantic Chunking",   desc: "Splitting text into meaningful chunks" },
  { id: 8, name: "Knowledge Extraction",desc: "LLM-powered fact and insight extraction" },
  { id: 9, name: "QA Generation",       desc: "Generating first-person SFT Q&A pairs" },
  { id: 10, name: "Verification",       desc: "Quality gate — filtering low-signal pairs" },
];

interface Props {
  status: RunStatus;
  /** 0-based index of the active stage while running (computed externally via elapsed time) */
  activeStage?: number;
}

function stageIcon(stageIndex: number, activeStage: number, status: RunStatus) {
  if (status === "error") {
    if (stageIndex < activeStage) return <CheckCircle2 className="size-5 text-green-500 shrink-0" />;
    if (stageIndex === activeStage) return <XCircle className="size-5 text-destructive shrink-0" />;
    return <Circle className="size-5 text-muted-foreground shrink-0" />;
  }
  if (status === "done") return <CheckCircle2 className="size-5 text-green-500 shrink-0" />;
  if (status === "queued") return <Circle className="size-5 text-muted-foreground shrink-0" />;
  // running
  if (stageIndex < activeStage) return <CheckCircle2 className="size-5 text-green-500 shrink-0" />;
  if (stageIndex === activeStage)
    return <Loader2 className="size-5 text-primary shrink-0 animate-spin" />;
  return <Circle className="size-5 text-muted-foreground shrink-0" />;
}

export function PipelineStages({ status, activeStage = 0 }: Props) {
  return (
    <ol className="space-y-3">
      {STAGES.map((stage, i) => {
        const isActive = status === "running" && i === activeStage;
        const isDone =
          status === "done" || (status === "running" && i < activeStage);
        return (
          <li
            key={stage.id}
            className={`flex items-start gap-3 rounded-lg border px-4 py-3 transition-colors ${
              isActive
                ? "border-primary bg-primary/5"
                : isDone
                ? "border-green-500/30 bg-green-500/5"
                : "border-border bg-card"
            }`}
          >
            {stageIcon(i, activeStage, status)}
            <div className="min-w-0 flex-1">
              <p
                className={`text-sm font-medium leading-none ${
                  isActive ? "text-primary" : isDone ? "text-green-600 dark:text-green-400" : "text-muted-foreground"
                }`}
              >
                <span className="mr-1.5 text-xs opacity-60">{stage.id}.</span>
                {stage.name}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">{stage.desc}</p>
            </div>
          </li>
        );
      })}
    </ol>
  );
}
