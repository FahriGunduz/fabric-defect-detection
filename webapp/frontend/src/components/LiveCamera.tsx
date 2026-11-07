import { Camera, Loader2, Pause, Play, Save, ScanSearch, Video, VideoOff } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ClassList, CompareTable, ConfidenceChips, layerFor, ModelDot, modelFps } from "@/components/analysis";
import { DetectionCanvas, drawFrame, renderToBlob } from "@/components/DetectionCanvas";
import { ModelSwitcher } from "@/components/layout/ModelSwitcher";
import { Button } from "@/components/ui/button";
import { Badge, Card, EmptyState, Stat } from "@/components/ui/primitives";
import { Select } from "@/components/ui/radix";
import { api, MODE_LABEL, MODEL_KEYS, MODEL_LABEL, modelsFor, type AnalyzeResponse, type Mode } from "@/lib/api";
import { useApp } from "@/lib/store";
import { cn, downloadBlob, fmt, fmtInt, fmtMs, fmtTime } from "@/lib/utils";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function cameraErrorMessage(e: unknown): string {
  const name = (e as DOMException)?.name;
  if (name === "NotAllowedError" || name === "SecurityError")
    return "Kamera izni verilmedi. Adres çubuğundaki kamera simgesine tıklayıp bu site için kameraya izin verin, sonra tekrar deneyin.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "Kullanılabilir bir kamera bulunamadı. Kameranın bağlı olduğundan emin olun.";
  if (name === "NotReadableError") return "Kamera açılamadı. Başka bir uygulama (Teams, Zoom, Kamera vb.) kamerayı kullanıyor olabilir.";
  return `Kamera başlatılamadı: ${(e as Error)?.message ?? "bilinmeyen hata"}`;
}

export function LiveCamera({ forcedMode }: { forcedMode?: Mode }) {
  const app = useApp();
  const { settings } = app;
  const mode = forcedMode ?? app.mode;
  const isCompare = mode === "compare";
  const ready = app.isReady(mode);
  const loadingModel = app.isLoading(mode);

  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureRef = useRef<HTMLCanvasElement | null>(null);
  const frameRef = useRef<ImageBitmap | null>(null);
  const epochRef = useRef(0);
  const stampsRef = useRef<number[]>([]);
  const saveNextRef = useRef(false);
  const live = useRef({ mode, ready, settings });
  live.current = { mode, ready, settings };

  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [cameraOn, setCameraOn] = useState(false);
  const [starting, setStarting] = useState(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [videoSize, setVideoSize] = useState<{ w: number; h: number } | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [response, setResponse] = useState<AnalyzeResponse | null>(null);
  const [frame, setFrame] = useState<ImageBitmap | null>(null);
  const [fps, setFps] = useState<number | null>(null);
  const [frames, setFrames] = useState(0);
  const [lastDetectionAt, setLastDetectionAt] = useState<Date | null>(null);
  const [loopError, setLoopError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedToken, setSavedToken] = useState<string | null>(null);

  // A comparison screen needs both models even if the global selection is a single model.
  useEffect(() => {
    if (!forcedMode) return;
    const missing = modelsFor(forcedMode).filter((k) => app.models[k]?.status === "not_loaded" && app.models[k]?.weights_exists);
    if (missing.length) void app.ensureLoaded(missing);
  }, [forcedMode, app.models, app.ensureLoaded]); // eslint-disable-line react-hooks/exhaustive-deps

  const resetResults = useCallback(() => {
    epochRef.current += 1; // anything still in flight belongs to the old model and is dropped
    stampsRef.current = [];
    setResponse(null);
    setFps(null);
    setFrames(0);
    setLastDetectionAt(null);
    setLoopError(null);
    setSavedToken(null);
  }, []);

  // Model changed: keep the camera running, drop pending results of the previous model.
  useEffect(() => resetResults(), [mode, app.generation, resetResults]);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
    setAnalyzing(false);
  }, []);

  const startCamera = useCallback(async (id?: string) => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError("Bu tarayıcı kamera erişimini desteklemiyor. Sayfayı güncel Chrome veya Edge ile http://127.0.0.1 adresinden açın.");
      return;
    }
    setStarting(true);
    setCamError(null);
    try {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { deviceId: id ? { exact: id } : undefined, width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      streamRef.current = stream;
      const video = videoRef.current!;
      video.srcObject = stream;
      await video.play();
      setVideoSize({ w: video.videoWidth, h: video.videoHeight });
      const all = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
      setDevices(all);
      setDeviceId(stream.getVideoTracks()[0]?.getSettings().deviceId ?? id ?? "");
      setCameraOn(true);
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        setCamError("Kamera bağlantısı kesildi.");
        stopCamera();
      });
    } catch (e) {
      setCamError(cameraErrorMessage(e));
      setCameraOn(false);
    } finally {
      setStarting(false);
    }
  }, [stopCamera]);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    frameRef.current?.close();
  }, []);

  // ---------------------------------------------------------------- analysis loop
  useEffect(() => {
    if (!analyzing || !cameraOn) return;
    let cancelled = false;
    const ctrl = new AbortController();
    stampsRef.current = [];

    const run = async () => {
      while (!cancelled) {
        const started = performance.now();
        const video = videoRef.current;
        const { mode: curMode, ready: curReady, settings: s } = live.current;
        if (!video || video.readyState < 2 || !video.videoWidth || !curReady) {
          await sleep(120);
          continue;
        }
        const canvas = (captureRef.current ??= document.createElement("canvas"));
        const scale = Math.min(1, s.cameraWidth / video.videoWidth);
        const w = Math.round(video.videoWidth * scale);
        const h = Math.round(video.videoHeight * scale);
        if (canvas.width !== w) canvas.width = w;
        if (canvas.height !== h) canvas.height = h;
        canvas.getContext("2d")!.drawImage(video, 0, 0, w, h);
        const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/jpeg", 0.85));
        if (!blob) {
          await sleep(50);
          continue;
        }
        const epoch = epochRef.current;
        const save = saveNextRef.current;
        saveNextRef.current = false;
        try {
          // The very same JPEG is analysed by the model(s) and shown in the panels.
          const [resp, bitmap] = await Promise.all([
            api.analyze({ mode: curMode, conf: s.conf, iou: s.iou, imgsz: s.imgsz, source: "camera", file: blob, filename: "kamera.jpg", save, signal: ctrl.signal }),
            createImageBitmap(blob),
          ]);
          if (cancelled || epoch !== epochRef.current) {
            bitmap.close();
            continue;
          }
          frameRef.current?.close();
          frameRef.current = bitmap;
          setFrame(bitmap);
          setResponse(resp);
          setLoopError(Object.values(resp.errors)[0] ?? null);
          setFrames((n) => n + 1);
          if (Object.values(resp.results).some((r) => r && r.det_count > 0)) setLastDetectionAt(new Date());
          if (save && resp.analysis_id) {
            setSavedToken(resp.token);
            toast.success(`Sonuç kaydedildi (#${resp.analysis_id})`, { description: "Analiz Geçmişi sayfasında görebilirsiniz." });
          }
          const now = performance.now();
          const stamps = stampsRef.current;
          stamps.push(now);
          if (stamps.length > 15) stamps.shift();
          if (stamps.length >= 4) setFps(((stamps.length - 1) * 1000) / (now - stamps[0]));
        } catch (e) {
          if (cancelled || (e as Error).name === "AbortError") break;
          setLoopError((e as Error).message);
          await sleep(900);
        }
        const minInterval = 1000 / Math.max(1, s.maxFps);
        const elapsed = performance.now() - started;
        if (elapsed < minInterval) await sleep(minInterval - elapsed);
      }
    };
    void run();
    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [analyzing, cameraOn]);

  // ---------------------------------------------------------------- actions
  const overlay = { showBoxes: settings.showBoxes, showMasks: settings.showMasks, showLabels: settings.showLabels };
  const keys = modelsFor(mode);

  const screenshot = async () => {
    const video = videoRef.current;
    if (!video || !cameraOn) return;
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    if (!response || !frame) {
      const blob = await renderToBlob({ image: video, width: video.videoWidth, height: video.videoHeight, layers: [], ...overlay });
      if (blob) downloadBlob(blob, `fabric-ai-kamera-${stamp}.png`);
      return;
    }
    const { width: w, height: h } = response;
    const gap = isCompare ? Math.round(w * 0.02) : 0;
    const canvas = document.createElement("canvas");
    canvas.width = w * keys.length + gap * (keys.length - 1);
    canvas.height = h;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    keys.forEach((k, i) => {
      const part = document.createElement("canvas");
      part.width = w;
      part.height = h;
      drawFrame(part.getContext("2d")!, { image: frame, width: w, height: h, layers: [layerFor(k, response.results[k])], ...overlay });
      ctx.drawImage(part, i * (w + gap), 0);
    });
    canvas.toBlob((b) => b && downloadBlob(b, `fabric-ai-${mode}-${stamp}.png`), "image/png");
    toast.success("Ekran görüntüsü indirildi");
  };

  const saveResult = async () => {
    if (!response) return;
    if (analyzing) {
      saveNextRef.current = true; // the next analysed frame is stored together with its results
      return;
    }
    setSaving(true);
    try {
      const { analysis_id } = await api.saveAnalysis(response.token);
      setSavedToken(response.token);
      toast.success(`Sonuç kaydedildi (#${analysis_id})`, { description: "Analiz Geçmişi sayfasında görebilirsiniz." });
    } catch (e) {
      toast.error("Kaydedilemedi", { description: (e as Error).message });
    } finally {
      setSaving(false);
    }
  };

  const single = !isCompare ? response?.results[keys[0]] : undefined;
  const showSplit = isCompare && !!response && !!frame;
  const aspect = videoSize ? `${videoSize.w} / ${videoSize.h}` : "16 / 9";
  const statusBadge = !cameraOn ? <Badge>Kamera kapalı</Badge>
    : loadingModel || !ready ? <Badge variant="warning"><Loader2 className="size-3 animate-spin" />Model yükleniyor</Badge>
    : analyzing ? <Badge variant="success"><span className="size-1.5 animate-pulse-dot rounded-full bg-success" />Analiz ediliyor</Badge>
    : <Badge variant="primary">Kamera hazır</Badge>;

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <Card className="flex flex-wrap items-center gap-2 p-3">
        <div className="w-full sm:w-64">
          <Select
            ariaLabel="Kamera seç"
            value={deviceId}
            onChange={(v) => { setDeviceId(v); if (cameraOn) void startCamera(v); }}
            placeholder={devices.length ? "Kamera seçin" : "Kamera (başlatınca listelenir)"}
            options={devices.map((d, i) => ({ value: d.deviceId, label: d.label || `Kamera ${i + 1}` }))}
            disabled={!devices.length}
          />
        </div>
        {!cameraOn ? (
          <Button onClick={() => startCamera(deviceId || undefined)} loading={starting}><Video />Kamerayı Başlat</Button>
        ) : (
          <Button variant="secondary" onClick={stopCamera}><VideoOff />Kamerayı Durdur</Button>
        )}
        {!analyzing ? (
          <Button variant={cameraOn ? "default" : "secondary"} disabled={!cameraOn || !ready} onClick={() => setAnalyzing(true)}><Play />Analizi Başlat</Button>
        ) : (
          <Button variant="secondary" onClick={() => setAnalyzing(false)}><Pause />Analizi Duraklat</Button>
        )}
        <div className="mx-1 hidden h-6 w-px bg-border sm:block" />
        <ModelSwitcher locked={forcedMode} />
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <Button variant="outline" disabled={!cameraOn} onClick={screenshot}><Camera />Ekran Görüntüsü Al</Button>
          <Button variant="outline" disabled={!response || saving || (!analyzing && savedToken === response?.token)} loading={saving} onClick={saveResult}>
            <Save />{!analyzing && response && savedToken === response.token ? "Kaydedildi" : "Sonucu Kaydet"}
          </Button>
        </div>
      </Card>

      {camError && (
        <Card className="border-danger/30 bg-danger/5 p-4 text-[13px] text-danger">{camError}</Card>
      )}

      <div className={cn("grid gap-4", !isCompare && "xl:grid-cols-[minmax(0,1fr)_340px]")}>
        <div className="min-w-0 space-y-4">
          {/* Comparison: the same analysed frame in both panels */}
          {showSplit && response && (
            <div className="grid gap-4 md:grid-cols-2">
              {MODEL_KEYS.map((k) => {
                const r = response.results[k];
                return (
                  <Card key={k} className="overflow-hidden">
                    <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-2.5">
                      <span className="flex items-center gap-2 text-sm font-medium"><ModelDot modelKey={k} />{r?.full_name ?? MODEL_LABEL[k]}</span>
                      {r ? <Badge variant={r.det_count ? "danger" : "success"}>{r.det_count ? `${r.det_count} hata` : "Hata yok"}</Badge> : <Badge variant="warning">Sonuç yok</Badge>}
                    </div>
                    <div className="flex justify-center bg-black">
                      <DetectionCanvas className="max-h-[62vh] w-auto max-w-full" image={frame} width={response.width} height={response.height} layers={[layerFor(k, r)]} {...overlay} />
                    </div>
                    <div className="grid grid-cols-3 gap-3 px-4 py-3">
                      <Stat label="Çıkarım" value={fmtMs(r?.inference_ms)} valueClassName="text-base" />
                      <Stat label="Model FPS" value={fmt(modelFps(r), 1)} valueClassName="text-base" />
                      <Stat label="Ort. güven" value={r?.avg_conf == null ? "—" : fmt(r.avg_conf, 2)} valueClassName="text-base" />
                    </div>
                  </Card>
                );
              })}
            </div>
          )}

          {/* Live video (always mounted so switching models never closes the camera) */}
          <Card className={cn("overflow-hidden", showSplit && "sr-only")}>
            <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-2.5">
              <span className="flex items-center gap-2 text-sm font-medium">
                {!isCompare && <ModelDot modelKey={keys[0]} />}
                {isCompare ? "Canlı önizleme" : `Canlı görüntü · ${MODE_LABEL[mode]}`}
              </span>
              {statusBadge}
            </div>
            <div className="relative max-h-[66vh] min-h-[280px] w-full bg-black" style={{ aspectRatio: aspect }}>
              <video ref={videoRef} muted playsInline className={cn("h-full w-full object-contain", !cameraOn && "invisible")} />
              {cameraOn && !isCompare && response && (
                <DetectionCanvas
                  className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                  image={analyzing ? null : frame}
                  width={response.width}
                  height={response.height}
                  layers={[layerFor(keys[0], single)]}
                  {...overlay}
                />
              )}
              {!cameraOn && (
                <div className="grid-bg absolute inset-0 flex items-center justify-center">
                  <EmptyState
                    icon={<Video />}
                    title="Kamera kapalı"
                    description="Kumaşı kameraya gösterip gerçek zamanlı hata tespiti yapmak için kamerayı başlatın. Tarayıcı ilk seferde kamera izni isteyecektir."
                    action={<Button onClick={() => startCamera(deviceId || undefined)} loading={starting}><Video />Kamerayı Başlat</Button>}
                  />
                </div>
              )}
              {cameraOn && (loadingModel || !ready) && (
                <div className="absolute inset-0 flex items-center justify-center bg-black/55 backdrop-blur-[2px]">
                  <span className="flex items-center gap-2 rounded-full border border-border bg-surface px-4 py-2 text-sm">
                    <Loader2 className="size-4 animate-spin text-primary" />{MODE_LABEL[mode]} yükleniyor…
                  </span>
                </div>
              )}
              {cameraOn && ready && !analyzing && response && !isCompare && (
                <div className="absolute left-3 top-3">
                  <span className="rounded-full border border-border bg-surface/90 px-3 py-1.5 text-xs text-muted-foreground backdrop-blur">
                    Duraklatıldı · son analiz edilen kare
                  </span>
                </div>
              )}
              {cameraOn && ready && !analyzing && !response && (
                <div className="absolute inset-x-0 bottom-3 flex justify-center">
                  <span className="rounded-full border border-border bg-surface/90 px-3 py-1.5 text-xs text-muted-foreground backdrop-blur">
                    Hata tespiti için <b className="text-foreground">Analizi Başlat</b>'a basın
                  </span>
                </div>
              )}
            </div>
          </Card>

          {loopError && <Card className="border-warning/30 bg-warning/5 p-3 text-[13px] text-warning">{loopError}</Card>}
          {isCompare && response && <CompareTable response={response} endToEndFps={fps} />}
          {isCompare && !response && cameraOn && (
            <p className="text-[13px] text-muted-foreground">Analiz başladığında aynı kamera karesi YOLO11 ve YOLO26 ile işlenir ve sonuçlar yan yana gösterilir.</p>
          )}
        </div>

        {/* Analysis panel (single-model mode) */}
        {!isCompare && (
          <Card className="h-fit p-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold"><ScanSearch className="size-4 text-primary" />Analiz Paneli</h3>
              {statusBadge}
            </div>
            <div className="rounded-lg border border-border bg-surface-2 p-3">
              <p className="text-xs text-muted-foreground">Tespit edilen hata sayısı</p>
              <p className={cn("num text-4xl font-semibold leading-tight", single?.det_count ? "text-danger" : single ? "text-success" : "text-muted-foreground")}>
                {single ? fmtInt(single.det_count) : "—"}
              </p>
            </div>
            <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-3.5">
              <Stat label="Aktif model" value={<span className="flex items-center gap-1.5 text-base"><ModelDot modelKey={keys[0]} />{MODEL_LABEL[keys[0]]}</span>} />
              <Stat label="FPS (uçtan uca)" value={fmt(fps, 1)} hint={fps === null ? "ölçüm bekleniyor" : "kamera → model → ekran"} />
              <Stat label="Analiz süresi" value={fmtMs(single?.inference_ms)} hint="yalnızca model çıkarımı" />
              <Stat label="Toplam süre" value={fmtMs(single?.total_ms)} hint="ön + çıkarım + son işleme" />
              <Stat label="Model FPS" value={fmt(modelFps(single), 1)} hint="1000 / çıkarım süresi" />
              <Stat label="İşlenen kare" value={fmtInt(frames)} />
            </div>
            <div className="mt-4 space-y-2.5 border-t border-border pt-3 text-[13px]">
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-muted-foreground">Hata türleri</span>
                <span className="text-right font-medium">{single ? <ClassList classes={single.classes} /> : "—"}</span>
              </div>
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-muted-foreground">Güven skorları</span>
                {single ? <ConfidenceChips result={single} /> : <span>—</span>}
              </div>
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-muted-foreground">Son tespit zamanı</span>
                <span className="num font-medium">{fmtTime(lastDetectionAt)}</span>
              </div>
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-muted-foreground">Güven eşiği</span>
                <span className="num font-medium">{fmt(settings.conf, 2)}</span>
              </div>
            </div>
            <p className="mt-4 text-xs leading-relaxed text-muted-foreground">
              FPS ve süre değerleri bu oturumda gerçekten ölçülen değerlerdir; ölçüm yapılmadan gösterilmez.
            </p>
          </Card>
        )}
      </div>

    </div>
  );
}
