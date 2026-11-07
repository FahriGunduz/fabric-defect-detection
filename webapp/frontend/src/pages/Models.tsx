import { CircleCheck, Download, Info, Layers, TriangleAlert } from "lucide-react";
import { useState, type ReactNode } from "react";
import { ModelDot } from "@/components/analysis";
import { Button } from "@/components/ui/button";
import { Badge, Card, PageHeader, Skeleton } from "@/components/ui/primitives";
import { MODEL_KEYS, type ModelKey } from "@/lib/api";
import { useApp } from "@/lib/store";
import { fmt, fmtDateTime, fmtInt, fmtMs } from "@/lib/utils";

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-2 text-[13px]">
      <span className="shrink-0 text-muted-foreground">{label}</span>
      <span className="num min-w-0 break-words text-right font-medium">{children}</span>
    </div>
  );
}

const STATUS = {
  ready: { label: "Hazır", variant: "success" },
  loading: { label: "Yükleniyor", variant: "warning" },
  not_loaded: { label: "Yüklenmedi", variant: "default" },
  error: { label: "Hata", variant: "danger" },
} as const;

export default function ModelsPage() {
  const { models, modelsInfo, system, ensureLoaded, isLoading } = useApp();
  const [busy, setBusy] = useState<ModelKey | null>(null);

  const load = async (k: ModelKey) => {
    setBusy(k);
    await ensureLoaded([k]);
    setBusy(null);
  };

  return (
    <>
      <PageHeader
        title="Model Bilgileri"
        description="Platformdaki iki model de aynı veri setiyle, aynı ayarlarla eğitilmiş segmentasyon modelleridir. Ağırlık dosyaları yalnızca okunur, değiştirilmez."
      />

      {modelsInfo?.single_class && (
        <Card className="mb-4 flex items-start gap-3 border-primary/25 bg-primary/5 p-4 text-[13px] leading-relaxed">
          <Info className="mt-0.5 size-4 shrink-0 text-primary" />
          <div>
            <p className="font-medium">İki modelin hata sınıfları aynı: tek sınıf — “Hata” (defect)</p>
            <p className="mt-1 text-muted-foreground">
              Kullanılan ZJU-Leaper veri seti her hata için güvenilir bir tür etiketi (yağ lekesi, boya lekesi, yırtık vb.) içermez. Bu yüzden modeller hatanın
              <b className="font-medium text-foreground"> yerini ve şeklini</b> bulur, ama türünü ayırt etmez. Sınıflar aynı olduğu için karşılaştırmada sınıf eşlemesine gerek yoktur.
            </p>
          </div>
        </Card>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        {MODEL_KEYS.map((k) => {
          const m = models[k];
          if (!m) return <Skeleton key={k} className="h-[520px] rounded-xl" />;
          const t = m.training ?? {};
          const st = STATUS[m.status];
          const loading = busy === k || isLoading(k);
          return (
            <Card key={k} className="p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2 className="flex items-center gap-2.5 text-lg font-semibold"><ModelDot modelKey={k} className="size-3" />{m.full_name}</h2>
                  <p className="mt-1 text-[13px] text-muted-foreground">Ultralytics {m.label} · nano boyut · örnek (instance) segmentasyonu</p>
                </div>
                <Badge variant={st.variant}>{m.status === "ready" && <CircleCheck className="size-3" />}{st.label}</Badge>
              </div>

              {m.error && <p className="mt-3 flex items-start gap-2 rounded-md border border-danger/25 bg-danger/5 p-3 text-[13px] text-danger"><TriangleAlert className="mt-px size-4 shrink-0" />{m.error}</p>}

              <div className="mt-4 grid grid-cols-3 gap-3">
                {[
                  ["Parametre", m.info ? `${fmt(m.info.parameters / 1e6, 2)} M` : "—"],
                  ["GFLOPs", m.info ? fmt(m.info.gflops, 1) : "—"],
                  ["Dosya boyutu", m.weights_size_mb ? `${fmt(m.weights_size_mb, 2)} MB` : "—"],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-lg border border-border bg-surface-2 p-3">
                    <p className="text-xs text-muted-foreground">{label}</p>
                    <p className="num mt-0.5 text-base font-semibold">{value}</p>
                  </div>
                ))}
              </div>
              {!m.info && m.status !== "ready" && <p className="mt-2 text-xs text-muted-foreground">Parametre sayısı model yüklendikten sonra ölçülür.</p>}

              <div className="mt-4 divide-y divide-border/60">
                <Field label="Ağırlık dosyası">{m.weights_exists ? <span className="font-mono text-xs">{m.weights}</span> : <span className="text-danger">bulunamadı</span>}</Field>
                <Field label="Hata sınıfları">{m.classes ? Object.values(m.classes).map((c) => (c === "defect" ? "Hata (defect)" : c)).join(", ") : "model yüklenince okunur"}</Field>
                <Field label="Eğitim verisi">{t.train_count ? `${fmtInt(Number(t.train_count))} eğitim · ${fmtInt(Number(t.validation_count))} doğrulama · ${fmtInt(Number(t.test_count))} test` : "—"}</Field>
                <Field label="Epoch">{t.completed_epochs ? `${t.completed_epochs} / ${t.epochs}` : "—"}{t.best_epoch_by_val_mask_map50_95 ? ` (en iyi: ${t.best_epoch_by_val_mask_map50_95})` : ""}</Field>
                <Field label="Giriş boyutu / batch">{t.imgsz ? `${t.imgsz} px / ${t.batch}` : "—"}</Field>
                <Field label="Optimizasyon">{t.optimizer ? `${t.optimizer} · lr ${t.lr0} · weight decay ${t.weight_decay}` : "—"}</Field>
                <Field label="Seed">{t.seed ?? "—"}</Field>
                <Field label="Eğitim cihazı">{t.gpu_name ?? "—"}</Field>
                <Field label="Yüklenme / ısınma süresi">{m.load_ms ? `${fmtMs(m.load_ms)} / ${fmtMs(m.warmup_ms)}` : "—"}</Field>
                <Field label="Belleğe alınma zamanı">{fmtDateTime(m.loaded_at)}</Field>
              </div>

              {m.test_metrics && (
                <div className="mt-4 rounded-lg border border-border bg-surface-2 p-3">
                  <p className="mb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-muted-foreground"><Layers className="size-3.5" />Test seti (maske)</p>
                  <div className="grid grid-cols-5 gap-2 text-center">
                    {([["Precision", m.test_metrics.mask_precision], ["Recall", m.test_metrics.mask_recall], ["F1", m.test_metrics.mask_f1], ["mAP50", m.test_metrics.mask_map50], ["mAP50-95", m.test_metrics.mask_map50_95]] as const).map(([label, v]) => (
                      <div key={label}><p className="num text-sm font-semibold">{fmt(v, 3)}</p><p className="text-[11px] text-muted-foreground">{label}</p></div>
                    ))}
                  </div>
                </div>
              )}

              <div className="mt-4">
                <Button variant={m.status === "ready" ? "secondary" : "default"} disabled={m.status === "ready" || !m.weights_exists} loading={loading} onClick={() => load(k)}>
                  {m.status === "ready" ? <><CircleCheck />Bellekte, kullanıma hazır</> : <><Download />Modeli Yükle</>}
                </Button>
              </div>
            </Card>
          );
        })}
      </div>

      {system && (
        <Card className="mt-4 p-5">
          <h3 className="text-sm font-semibold">Çalışma ortamı</h3>
          <div className="mt-2 grid gap-x-8 sm:grid-cols-2">
            <div className="divide-y divide-border/60">
              <Field label="Çıkarım cihazı">{system.device_label}</Field>
              <Field label="Hızlandırma">{system.cuda ? `NVIDIA CUDA ${system.cuda_version ?? ""}` : "Yok (CPU)"}</Field>
              <Field label="İşletim sistemi">{system.os}</Field>
            </div>
            <div className="divide-y divide-border/60">
              <Field label="PyTorch">{system.torch}</Field>
              <Field label="Ultralytics">{system.ultralytics}</Field>
              <Field label="Python">{system.python}</Field>
            </div>
          </div>
          <p className="mt-3 text-xs text-muted-foreground">{system.acceleration_note}</p>
        </Card>
      )}
    </>
  );
}
