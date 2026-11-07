import { Info } from "lucide-react";
import type { ReactNode } from "react";
import { Badge, Card, Table, Td, Th } from "@/components/ui/primitives";
import { MODEL_COLOR_VAR, MODEL_KEYS, MODEL_LABEL, type AnalyzeResponse, type ModelKey, type ModelResult } from "@/lib/api";
import { cn, fmt, fmtInt, fmtMs } from "@/lib/utils";

export function ModelDot({ modelKey, className }: { modelKey: ModelKey; className?: string }) {
  return <span className={cn("inline-block size-2.5 rounded-sm", modelKey === "yolo11" ? "bg-m11" : "bg-m26", className)} />;
}

export function ModelTag({ modelKey, children }: { modelKey: ModelKey; children?: ReactNode }) {
  return <Badge variant={modelKey === "yolo11" ? "m11" : "m26"}>{children ?? MODEL_LABEL[modelKey]}</Badge>;
}

/** FPS the model alone could reach, derived from the measured inference time. */
export function modelFps(r?: ModelResult | null): number | null {
  return r?.inference_ms ? 1000 / r.inference_ms : null;
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5 text-[13px]">
      <span className="text-muted-foreground">{label}</span>
      <span className="num min-w-0 text-right font-medium">{children}</span>
    </div>
  );
}

export function ConfidenceChips({ result, max = 8 }: { result: ModelResult; max?: number }) {
  if (!result.detections.length) return <span className="text-muted-foreground">—</span>;
  const sorted = [...result.detections].sort((a, b) => b.confidence - a.confidence);
  return (
    <span className="flex flex-wrap justify-end gap-1">
      {sorted.slice(0, max).map((d) => (
        <span key={d.id} className="num rounded border border-border bg-surface-2 px-1.5 py-px text-xs">{fmt(d.confidence, 2)}</span>
      ))}
      {sorted.length > max && <span className="text-xs text-muted-foreground">+{sorted.length - max}</span>}
    </span>
  );
}

export function ClassList({ classes }: { classes: Record<string, number> }) {
  const entries = Object.entries(classes);
  if (!entries.length) return <span className="text-muted-foreground">Hata yok</span>;
  return <>{entries.map(([name, n]) => `${name} × ${n}`).join(", ")}</>;
}

/** Per-model result summary: counts, classes, confidences and measured timings. */
export function ModelResultCard({ modelKey, result, error, className, compact }: {
  modelKey: ModelKey; result?: ModelResult; error?: string; className?: string; compact?: boolean;
}) {
  return (
    <Card className={cn("p-4", className)}>
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="flex items-center gap-2 text-sm font-semibold">
          <ModelDot modelKey={modelKey} />
          {result?.full_name ?? MODEL_LABEL[modelKey]}
        </span>
        {result && (
          <Badge variant={result.det_count ? "danger" : "success"}>{result.det_count ? `${result.det_count} hata` : "Hata yok"}</Badge>
        )}
      </div>
      {error ? (
        <p className="text-[13px] text-danger">{error}</p>
      ) : !result ? (
        <p className="text-[13px] text-muted-foreground">Henüz sonuç yok.</p>
      ) : (
        <div className="divide-y divide-border/60">
          <Row label="Hata türleri"><ClassList classes={result.classes} /></Row>
          <Row label="Güven skorları"><ConfidenceChips result={result} /></Row>
          <Row label="Ortalama güven">{result.avg_conf === null ? "—" : fmt(result.avg_conf, 2)}</Row>
          <Row label="Çıkarım süresi">{fmtMs(result.inference_ms)}</Row>
          {!compact && <Row label="Ön + son işleme">{fmtMs((result.preprocess_ms ?? 0) + (result.postprocess_ms ?? 0))}</Row>}
          <Row label="Toplam (sunucu)">{fmtMs(result.total_ms)}</Row>
          <Row label="Model FPS (yalnızca çıkarım)">{fmt(modelFps(result), 1)}</Row>
        </div>
      )}
    </Card>
  );
}

/** Side-by-side numbers for one analysed frame. Never declares a winner from confidence. */
export function CompareTable({ response, endToEndFps }: { response: AnalyzeResponse; endToEndFps?: number | null }) {
  const r = response.results;
  const cell = (fn: (m: ModelResult) => ReactNode) => MODEL_KEYS.map((k) => <Td key={k} className="num text-right">{r[k] ? fn(r[k]!) : "—"}</Td>);
  const order = response.order.map((k) => MODEL_LABEL[k]).join(" → ");
  return (
    <Card>
      <Table>
        <thead>
          <tr>
            <Th>Ölçüm (bu kare için)</Th>
            {MODEL_KEYS.map((k) => (
              <Th key={k} className="text-right"><span className="inline-flex items-center gap-2 normal-case"><ModelDot modelKey={k} />{r[k]?.full_name ?? MODEL_LABEL[k]}</span></Th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr><Td>Tespit edilen hata sayısı</Td>{cell((m) => fmtInt(m.det_count))}</tr>
          <tr><Td>Hata türleri</Td>{cell((m) => <ClassList classes={m.classes} />)}</tr>
          <tr><Td>Ortalama güven skoru</Td>{cell((m) => (m.avg_conf === null ? "—" : fmt(m.avg_conf, 3)))}</tr>
          <tr><Td>En yüksek güven skoru</Td>{cell((m) => (m.max_conf === null ? "—" : fmt(m.max_conf, 3)))}</tr>
          <tr><Td>Çıkarım (inference) süresi</Td>{cell((m) => fmtMs(m.inference_ms))}</tr>
          <tr><Td>Ön işleme + son işleme</Td>{cell((m) => fmtMs((m.preprocess_ms ?? 0) + (m.postprocess_ms ?? 0)))}</tr>
          <tr><Td>Toplam süre (sunucu)</Td>{cell((m) => fmtMs(m.total_ms))}</tr>
          <tr><Td>Model FPS (1000 / çıkarım süresi)</Td>{cell((m) => fmt(modelFps(m), 1))}</tr>
          {endToEndFps !== undefined && (
            <tr><Td>Canlı akış FPS (uçtan uca, iki model birlikte)</Td><Td colSpan={2} className="num text-right">{fmt(endToEndFps, 1)}</Td></tr>
          )}
        </tbody>
      </Table>
      <div className="flex items-start gap-2 border-t border-border px-4 py-3 text-xs text-muted-foreground">
        <Info className="mt-px size-3.5 shrink-0" />
        <p>
          <b className="font-medium text-foreground">İşlem modu: sıralı.</b> Aynı kare iki modele de verildi ({order}); sıra her karede değişir.
          Çözünürlük ({response.width}×{response.height}), model giriş boyutu ({response.params.imgsz}), güven eşiği ({fmt(response.params.conf, 2)}) ve
          IoU ({fmt(response.params.iou, 2)}) iki model için aynıdır. Cihaz: {response.device}. Güven skoru bir doğruluk ölçüsü değildir; hangi modelin
          daha doğru olduğunu görmek için İstatistikler sayfasındaki test metriklerine bakın.
        </p>
      </div>
    </Card>
  );
}

export function DetectionTable({ response }: { response: AnalyzeResponse }) {
  const rows = MODEL_KEYS.flatMap((k) => (response.results[k]?.detections ?? []).map((d) => ({ k, d })));
  if (!rows.length) return null;
  return (
    <Card>
      <Table>
        <thead>
          <tr><Th>Model</Th><Th>Hata türü</Th><Th className="text-right">Güven</Th><Th className="text-right">Konum (x, y)</Th><Th className="text-right">Boyut (px)</Th><Th className="text-right">Alan (px²)</Th></tr>
        </thead>
        <tbody>
          {rows.map(({ k, d }) => (
            <tr key={`${k}-${d.id}`}>
              <Td><span className="inline-flex items-center gap-2"><ModelDot modelKey={k} />{MODEL_LABEL[k]}</span></Td>
              <Td>{d.label}</Td>
              <Td className="num text-right">{fmt(d.confidence, 3)}</Td>
              <Td className="num text-right">{Math.round(d.box[0])}, {Math.round(d.box[1])}</Td>
              <Td className="num text-right">{Math.round(d.box[2] - d.box[0])} × {Math.round(d.box[3] - d.box[1])}</Td>
              <Td className="num text-right">{fmtInt(d.area_px)}</Td>
            </tr>
          ))}
        </tbody>
      </Table>
    </Card>
  );
}

export function layerFor(k: ModelKey, result?: ModelResult | { detections?: ModelResult["detections"] } | null) {
  return { detections: result?.detections ?? [], colorVar: MODEL_COLOR_VAR[k], modelLabel: MODEL_LABEL[k] };
}
