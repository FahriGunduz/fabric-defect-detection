import { GitCompareArrows, Loader2 } from "lucide-react";
import { Tip } from "@/components/ui/radix";
import { MODE_LABEL, modelsFor, type Mode, type ModelKey } from "@/lib/api";
import { useApp } from "@/lib/store";
import { cn } from "@/lib/utils";

const MODES: Mode[] = ["yolo11", "yolo26", "compare"];

const STATUS_TEXT = { ready: "Hazır", loading: "Yükleniyor…", not_loaded: "Henüz yüklenmedi", error: "Yüklenemedi" } as const;

export function StatusDot({ modelKey, className }: { modelKey: ModelKey; className?: string }) {
  const { models } = useApp();
  const st = models[modelKey]?.status ?? "not_loaded";
  if (st === "loading") return <Loader2 className={cn("size-3 animate-spin text-warning", className)} />;
  return (
    <span
      className={cn(
        "inline-block size-2 rounded-full",
        st === "ready" && "bg-success",
        st === "error" && "bg-danger",
        st === "not_loaded" && "bg-muted-foreground/50",
        className,
      )}
    />
  );
}

/**
 * Global model selection. Changing it really changes the backend inference model:
 * the store loads the model if needed and bumps `generation`, so screens drop
 * results that still belong to the previous model.
 */
export function ModelSwitcher({ className, locked }: { className?: string; locked?: Mode }) {
  const { mode, setMode, models, isLoading } = useApp();
  const active = locked ?? mode;

  return (
    <div
      role="radiogroup"
      aria-label="Model seçimi"
      className={cn("inline-flex h-9 items-center gap-0.5 rounded-lg border border-border bg-surface-2 p-0.5", className)}
    >
      {MODES.map((m) => {
        const keys = modelsFor(m);
        const selected = active === m;
        const loading = isLoading(m);
        const tip = keys.map((k) => `${models[k]?.full_name ?? MODE_LABEL[k]}: ${STATUS_TEXT[models[k]?.status ?? "not_loaded"]}`).join(" · ");
        return (
          <Tip key={m} content={locked && !selected ? "Bu ekran karşılaştırma modunda çalışır" : tip} side="bottom">
            <button
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={!!locked && !selected}
              onClick={() => !locked && m !== mode && setMode(m)}
              className={cn(
                "inline-flex h-full items-center gap-2 rounded-md px-3 text-[13px] font-medium transition-all",
                selected ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground",
                !!locked && !selected && "cursor-not-allowed opacity-40",
              )}
            >
              {m === "compare" ? (
                loading && selected ? <Loader2 className="size-3.5 animate-spin text-warning" /> : <GitCompareArrows className={cn("size-3.5", selected && "text-primary")} />
              ) : (
                <StatusDot modelKey={m} />
              )}
              <span>{MODE_LABEL[m]}</span>
            </button>
          </Tip>
        );
      })}
    </div>
  );
}
