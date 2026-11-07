import { CircleCheck, Download, ImagePlus, Loader2, RefreshCw, Save, Shuffle, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { CompareTable, DetectionTable, layerFor, ModelDot, ModelResultCard } from "@/components/analysis";
import { DetectionCanvas, renderToBlob } from "@/components/DetectionCanvas";
import { Button } from "@/components/ui/button";
import { Badge, Card, EmptyState, Label, Skeleton } from "@/components/ui/primitives";
import { Select, Slider, Switch } from "@/components/ui/radix";
import { api, MODE_LABEL, MODEL_LABEL, modelsFor, type AnalyzeResponse, type Mode, type ModelKey, type Sample } from "@/lib/api";
import { useApp } from "@/lib/store";
import { cn, downloadBlob, fmt } from "@/lib/utils";

type Picked =
  | { kind: "file"; id: string; name: string; blob: Blob; url: string }
  | { kind: "sample"; id: string; name: string; url: string; sample: Sample };

const ACCEPT = ["image/jpeg", "image/png", "image/bmp", "image/webp"];

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Görsel açılamadı."));
    img.src = url;
  });
}

export function ImageAnalysis({ forcedMode }: { forcedMode?: Mode }) {
  const app = useApp();
  const { settings, updateSettings } = app;
  const mode = forcedMode ?? app.mode;
  const keys = modelsFor(mode);
  const ready = app.isReady(mode);

  const [picked, setPicked] = useState<Picked | null>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [response, setResponse] = useState<AnalyzeResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedId, setSavedId] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [showTruth, setShowTruth] = useState(true);
  const [confDraft, setConfDraft] = useState(settings.conf);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [samplesAvailable, setSamplesAvailable] = useState(true);
  const [sampleStatus, setSampleStatus] = useState("defective");
  const fileRef = useRef<HTMLInputElement>(null);
  const runRef = useRef(0);
  const autoSaved = useRef(new Set<string>());

  useEffect(() => setConfDraft(settings.conf), [settings.conf]);

  useEffect(() => {
    if (!forcedMode) return;
    const missing = modelsFor(forcedMode).filter((k) => app.models[k]?.status === "not_loaded" && app.models[k]?.weights_exists);
    if (missing.length) void app.ensureLoaded(missing);
  }, [forcedMode, app.models, app.ensureLoaded]); // eslint-disable-line react-hooks/exhaustive-deps

  const loadSamples = useCallback(async () => {
    try {
      const res = await api.samples({ count: 8, status: sampleStatus });
      setSamplesAvailable(res.available);
      setSamples(res.items);
    } catch {
      setSamplesAvailable(false);
    }
  }, [sampleStatus]);
  useEffect(() => void loadSamples(), [loadSamples]);

  const pickFile = (file: File | undefined | null) => {
    if (!file) return;
    if (!ACCEPT.includes(file.type)) {
      toast.error("Desteklenmeyen dosya türü", { description: "JPG, PNG, BMP veya WEBP biçiminde bir görsel yükleyin." });
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      toast.error("Dosya çok büyük", { description: "En fazla 25 MB boyutunda görsel yükleyebilirsiniz." });
      return;
    }
    setPicked((prev) => {
      if (prev?.kind === "file") URL.revokeObjectURL(prev.url);
      return { kind: "file", id: `${file.name}-${file.size}-${file.lastModified}`, name: file.name, blob: file, url: URL.createObjectURL(file) };
    });
  };

  const pickSample = (s: Sample) =>
    setPicked({ kind: "sample", id: `sample-${s.image_id}`, name: `Test örneği ${s.image_id}`, url: `/api/samples/${s.image_id}/image`, sample: s });

  // Run the analysis whenever the image, the selected model(s) or the thresholds change.
  useEffect(() => {
    if (!picked) return;
    if (!ready) {
      setResponse(null); // results of the previous model must not stay on screen
      return;
    }
    const run = ++runRef.current;
    const ctrl = new AbortController();
    setBusy(true);
    setError(null);
    setResponse(null);
    setSavedId(null);
    const saveKey = `${picked.id}|${mode}`;
    const save = settings.autoSaveImages && !autoSaved.current.has(saveKey);
    (async () => {
      try {
        const [img, resp] = await Promise.all([
          loadImage(picked.url),
          api.analyze({
            mode, conf: settings.conf, iou: settings.iou, imgsz: settings.imgsz, save, signal: ctrl.signal,
            source: picked.kind === "sample" ? "sample" : "image",
            ...(picked.kind === "file" ? { file: picked.blob, filename: picked.name } : { sampleId: picked.sample.image_id }),
          }),
        ]);
        if (run !== runRef.current) return;
        setImage(img);
        setResponse(resp);
        if (resp.analysis_id) {
          autoSaved.current.add(saveKey);
          setSavedId(resp.analysis_id);
        }
        const failed = Object.entries(resp.errors);
        if (failed.length) toast.error(`${MODEL_LABEL[failed[0][0] as ModelKey]} çalıştırılamadı`, { description: failed[0][1] });
      } catch (e) {
        if (run !== runRef.current || (e as Error).name === "AbortError") return;
        setError((e as Error).message);
      } finally {
        if (run === runRef.current) setBusy(false);
      }
    })();
    return () => ctrl.abort();
  }, [picked, mode, ready, app.generation, settings.conf, settings.iou, settings.imgsz]); // eslint-disable-line react-hooks/exhaustive-deps

  const saveResult = async () => {
    if (!response) return;
    setSaving(true);
    try {
      const { analysis_id } = await api.saveAnalysis(response.token);
      setSavedId(analysis_id);
      toast.success(`Sonuç kaydedildi (#${analysis_id})`);
    } catch (e) {
      toast.error("Kaydedilemedi", { description: (e as Error).message });
    } finally {
      setSaving(false);
    }
  };

  const overlay = { showBoxes: settings.showBoxes, showMasks: settings.showMasks, showLabels: settings.showLabels };
  const download = async (k: ModelKey) => {
    if (!response || !image) return;
    const blob = await renderToBlob({ image, width: response.width, height: response.height, layers: [layerFor(k, response.results[k])], ...overlay });
    if (blob) downloadBlob(blob, `fabric-ai-${k}-${(picked?.name ?? "gorsel").replace(/\.[^.]+$/, "")}.png`);
  };

  const truth = response?.ground_truth;
  const columns = keys.length + 1;

  return (
    <div className="grid gap-4 xl:grid-cols-[320px_minmax(0,1fr)]">
      {/* ------------------------------------------------ source panel */}
      <div className="space-y-4">
        <Card className="p-4">
          <h3 className="mb-3 text-sm font-semibold">1 · Görsel yükle</h3>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => { e.preventDefault(); setDragOver(false); pickFile(e.dataTransfer.files[0]); }}
            className={cn(
              "flex w-full flex-col items-center gap-2 rounded-lg border border-dashed px-4 py-7 text-center transition-colors",
              dragOver ? "border-primary bg-primary/5" : "border-input hover:border-muted-foreground/50 hover:bg-accent/40",
            )}
          >
            <span className="flex size-10 items-center justify-center rounded-full border border-border bg-surface-2"><Upload className="size-4 text-primary" /></span>
            <span className="text-sm font-medium">Kumaş görselini sürükleyin</span>
            <span className="text-xs text-muted-foreground">veya bilgisayarınızdan seçmek için tıklayın · JPG, PNG, BMP, WEBP</span>
          </button>
          <input ref={fileRef} type="file" accept={ACCEPT.join(",")} hidden onChange={(e) => { pickFile(e.target.files?.[0]); e.target.value = ""; }} />
        </Card>

        {samplesAvailable && (
          <Card className="p-4">
            <div className="mb-3 flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold">veya test setinden seç</h3>
              <Button variant="ghost" size="sm" onClick={loadSamples}><Shuffle />Karıştır</Button>
            </div>
            <Select
              ariaLabel="Örnek türü"
              value={sampleStatus}
              onChange={setSampleStatus}
              options={[{ value: "defective", label: "Hatalı kumaşlar" }, { value: "normal", label: "Hatasız kumaşlar" }, { value: "", label: "Hepsi" }]}
              className="mb-3"
            />
            <div className="grid grid-cols-4 gap-1.5">
              {samples.map((s) => (
                <button
                  key={s.image_id}
                  type="button"
                  title={`${s.image_id} · Grup ${s.group_id} · ${s.pattern_name}`}
                  onClick={() => pickSample(s)}
                  className={cn(
                    "relative aspect-square overflow-hidden rounded-md border-2 transition-all hover:opacity-100",
                    picked?.id === `sample-${s.image_id}` ? "border-primary" : "border-transparent opacity-85",
                  )}
                >
                  <img src={`/api/samples/${s.image_id}/image`} alt="" loading="lazy" className="h-full w-full object-cover" />
                  <span className={cn("absolute left-1 top-1 size-2 rounded-full ring-2 ring-black/40", s.defective ? "bg-danger" : "bg-success")} />
                </button>
              ))}
            </div>
            <p className="mt-2.5 text-xs leading-relaxed text-muted-foreground">
              Bu görseller eğitimde kullanılmayan test setindendir; gerçek etiketleri bilindiği için modelin doğru bulup bulmadığını görebilirsiniz.
            </p>
          </Card>
        )}

        <Card className="space-y-4 p-4">
          <h3 className="text-sm font-semibold">2 · Analiz ayarları</h3>
          <div>
            <div className="mb-2 flex items-center justify-between">
              <Label>Güven eşiği</Label>
              <span className="num text-sm font-medium">{fmt(confDraft, 2)}</span>
            </div>
            <Slider min={0.05} max={0.95} step={0.05} value={[confDraft]} onValueChange={([v]) => setConfDraft(v)} onValueCommit={([v]) => updateSettings({ conf: v })} aria-label="Güven eşiği" />
            <p className="mt-1.5 text-xs text-muted-foreground">Bu değerin altındaki tespitler gösterilmez. İki modele de aynı eşik uygulanır.</p>
          </div>
          <div className="space-y-2.5 border-t border-border pt-3">
            {([["showBoxes", "Sınırlayıcı kutular"], ["showMasks", "Hata maskeleri"], ["showLabels", "Etiketler"]] as const).map(([key, label]) => (
              <div key={key} className="flex items-center justify-between">
                <Label htmlFor={`ov-${key}`}>{label}</Label>
                <Switch id={`ov-${key}`} checked={settings[key]} onCheckedChange={(v) => updateSettings({ [key]: v })} />
              </div>
            ))}
          </div>
        </Card>
      </div>

      {/* ------------------------------------------------ results */}
      <div className="min-w-0 space-y-4">
        {!picked ? (
          <Card>
            <EmptyState
              className="py-24"
              icon={<ImagePlus />}
              title="Analiz için bir görsel seçin"
              description={`Soldan bir kumaş görseli yükleyin veya test setinden bir örnek seçin. Seçili mod: ${MODE_LABEL[mode]}.`}
              action={<Button onClick={() => fileRef.current?.click()}><Upload />Görsel Yükle</Button>}
            />
          </Card>
        ) : (
          <>
            <Card className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
              <div className="min-w-0">
                <p className="truncate text-sm font-medium">{picked.name}</p>
                <p className="text-xs text-muted-foreground">
                  {response ? `${response.width} × ${response.height} px` : "…"}
                  {picked.kind === "sample" && ` · Grup ${picked.sample.group_id} · ${picked.sample.pattern_name}`}
                  {" · "}Mod: {MODE_LABEL[mode]}
                </p>
              </div>
              {picked.kind === "sample" && (
                <Badge variant={picked.sample.defective ? "danger" : "success"}>
                  Gerçek durum: {picked.sample.defective ? `hatalı${truth ? ` (${truth.count} bölge)` : ""}` : "hatasız"}
                </Badge>
              )}
              <div className="ml-auto flex items-center gap-2">
                {busy && <span className="flex items-center gap-1.5 text-xs text-muted-foreground"><Loader2 className="size-3.5 animate-spin" />Analiz ediliyor…</span>}
                {!ready && <span className="flex items-center gap-1.5 text-xs text-warning"><Loader2 className="size-3.5 animate-spin" />Model yükleniyor…</span>}
                {savedId ? (
                  <Badge variant="success"><CircleCheck className="size-3" />Geçmişe kaydedildi #{savedId}</Badge>
                ) : (
                  <Button variant="outline" size="sm" disabled={!response} loading={saving} onClick={saveResult}><Save />Sonucu Kaydet</Button>
                )}
                <Button variant="ghost" size="icon" aria-label="Yeniden analiz et" disabled={busy || !ready} onClick={() => setPicked((p) => (p ? { ...p } : p))}><RefreshCw /></Button>
              </div>
            </Card>

            {error && <Card className="border-danger/30 bg-danger/5 p-4 text-[13px] text-danger">{error}</Card>}

            <div className={cn("grid gap-4", columns === 2 ? "md:grid-cols-2" : "md:grid-cols-3")}>
              <Card className="overflow-hidden">
                <div className="flex h-11 items-center justify-between gap-2 border-b border-border px-4">
                  <span className="text-sm font-medium">Orijinal görsel</span>
                  {truth && (
                    <label className="flex items-center gap-2 text-xs text-muted-foreground">
                      <span className="inline-block size-2.5 rounded-sm bg-truth" />Gerçek etiket
                      <Switch checked={showTruth} onCheckedChange={setShowTruth} aria-label="Gerçek etiketi göster" />
                    </label>
                  )}
                </div>
                <div className="bg-black">
                  {image && response ? (
                    <DetectionCanvas image={image} width={response.width} height={response.height} layers={[]} truth={showTruth ? truth?.polygons : null} {...overlay} />
                  ) : (
                    <img src={picked.url} alt="Yüklenen kumaş görseli" className="block h-auto w-full" />
                  )}
                </div>
              </Card>

              {keys.map((k) => {
                const r = response?.results[k];
                return (
                  <Card key={k} className="overflow-hidden">
                    <div className="flex h-11 items-center justify-between gap-2 border-b border-border pl-4 pr-2">
                      <span className="flex min-w-0 items-center gap-2 truncate text-sm font-medium"><ModelDot modelKey={k} />{r?.full_name ?? MODEL_LABEL[k]}</span>
                      <span className="flex shrink-0 items-center gap-1.5">
                        {r && <Badge variant={r.det_count ? "danger" : "success"}>{r.det_count ? `${r.det_count} hata` : "Hata yok"}</Badge>}
                        <Button variant="ghost" size="icon" className="size-7" disabled={!r} aria-label="İşaretli görseli indir" onClick={() => download(k)}><Download /></Button>
                      </span>
                    </div>
                    <div className="relative bg-black">
                      {image && response && r ? (
                        <DetectionCanvas image={image} width={response.width} height={response.height} layers={[layerFor(k, r)]} {...overlay} />
                      ) : (
                        <>
                          <img src={picked.url} alt="" className="block h-auto w-full opacity-40" />
                          <div className="absolute inset-0 flex items-center justify-center">
                            {response?.errors[k] ? <span className="px-4 text-center text-[13px] text-danger">{response.errors[k]}</span> : <Skeleton className="h-9 w-40 rounded-full" />}
                          </div>
                        </>
                      )}
                    </div>
                  </Card>
                );
              })}
            </div>

            {response && mode === "compare" && <CompareTable response={response} />}
            {response && mode !== "compare" && <ModelResultCard modelKey={keys[0]} result={response.results[keys[0]]} error={response.errors[keys[0]]} />}
            {response && <DetectionTable response={response} />}
          </>
        )}
      </div>
    </div>
  );
}
