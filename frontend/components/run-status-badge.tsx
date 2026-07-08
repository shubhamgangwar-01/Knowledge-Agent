import { Badge } from "@/components/ui/badge";
import type { RunStatus } from "@/lib/api";

const config: Record<RunStatus, { label: string; variant: "default" | "secondary" | "destructive" | "outline" }> = {
  queued:  { label: "Queued",  variant: "secondary" },
  running: { label: "Running", variant: "default" },
  done:    { label: "Done",    variant: "outline" },
  error:   { label: "Error",   variant: "destructive" },
};

export function RunStatusBadge({ status }: { status: RunStatus }) {
  const { label, variant } = config[status] ?? config.queued;
  return <Badge variant={variant}>{label}</Badge>;
}
