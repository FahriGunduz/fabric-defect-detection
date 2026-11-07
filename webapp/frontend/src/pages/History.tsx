import { ChevronLeft, ChevronRight, Eye, History as HistoryIcon, RefreshCw, Search, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { ClassList, layerFor, ModelDot, ModelTag } from "@/components/analysis";
import { DetectionCanvas } from "@/components/DetectionCanvas";
import { Button } from "@/components/ui/button";
import { Badge, Card, EmptyState, Input, Label, PageHeader, Skeleton, Table, Td, Th } from "@/components/ui/primitives";
import { Dialog, DialogContent, Select } from "@/components/ui/radix";
import { api, MODE_LABEL, MODEL_KEYS, MODEL_LABEL, SOURCE_LABEL, type HistoryDetail, type HistoryItem, type HistoryList } from "@/lib/api";
import { useApp } from "@/lib/store";
import { fmt, fmtDateTime, fmtInt, fmtMs } from "@/lib/utils";

const PAGE_SIZE = 15;
const EMPTY = { model: "", source: "", mode: "", defect: "", q: "", date_from: "", date_to: "" };

function DetailDialog({ id, onClose }: { id: number | null; onClose: () => void }) {
  const { settings } = useApp();
  const [item, setItem] = useState<HistoryDetail | null>(null);
  const [image, setImage] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    setItem(null);
    setImage(null);
    if (id === null) return;
    api.historyItem(id).then(setItem).catch((e) => toast.error("Kayıt açılamadı", { description: (e as Error).message }));
    const img = new Image();
    img.onload = () => setImage(img);
    img.src = `/api/history/${id}/image`;
  }, [id]);

  const keys = item ? MODEL_KEYS.filter((k) => item.results[k]) : [];
  // Stored images may be downscaled; detections are scaled to the stored image size.
  const scale = item && image ? image.naturalWidth / item.width : 1;
  const overlay = { showBoxes: settings.showBoxes, showMasks: settings.showMasks, showLabels: settings.showLabels };

  return (
    <Dialog open={id !== null} onOpenChange={(o) => !o && onClose()}>
      <DialogContent title={`Analiz #${id ?? ""}`} description={item ? `${fmtDateTime(item.created_at)} · ${SOURCE_LABEL[item.source]} · ${MODE_LABEL[item.mode]}` : undefined} className={keys.length > 1 ? "max-w-5xl" : "max-w-2xl"}>
        {!item ? <Skeleton className="h-80 w-full" /> : (
          <div className="space-y-4">
            <div className={keys.length > 1 ? "grid gap-3 md:grid-cols-2" : ""}>
              {keys.map((k) => {
                const r = item.results[k]!;
                const dets = (r.detections ?? []).map((d) => ({
                  ...d,
                  box: d.box.map((v) => v * scale) as [number, number, number, number],
                  polygon: d.polygon.map(([x, y]) => [x * scale, y * scale] as [number, number]),
                }));
                return (
                  <div key={k} className="overflow-hidden rounded-lg border border-border">
                    <div className="flex items-center justify-between border-b border-border px-3 py-2">
                      <span className="flex items-center gap-2 text-sm font-medium"><ModelDot modelKey={k} />{MODEL_LABEL[k]}</span>
                      <Badge variant={r.det_count ? "danger" : "success"}>{r.det_count ? `${r.det_count} hata` : "Hata yok"}</Badge>
                    </div>
                    <div className="flex justify-center bg-black">
                      {image ? <DetectionCanvas className={keys.length > 1 ? "max-h-[56vh] w-auto max-w-full" : "max-h-[52vh] w-auto max-w-full"} image={image} width={image.naturalWidth} height={image.naturalHeight} layers={[layerFor(k, { detections: dets })]} {...overlay} /> : <Skeleton className="aspect-video w-full rounded-none" />}
                    </div>
                    <div className="grid grid-cols-3 gap-2 px-3 py-2.5 text-xs">
                      <div><p className="text-muted-foreground">Ort. güven</p><p className="num text-sm font-medium">{r.avg_conf === null ? "—" : fmt(r.avg_conf, 3)}</p></div>
                      <div><p className="text-muted-foreground">Çıkarım</p><p className="num text-sm font-medium">{fmtMs(r.inference_ms)}</p></div>
                      <div><p className="text-muted-foreground">Toplam</p><p className="num text-sm font-medium">{fmtMs(r.total_ms)}</p></div>
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="grid grid-cols-2 gap-x-6 gap-y-2 rounded-lg border border-border bg-surface-2 p-3 text-[13px] sm:grid-cols-4">
              <div><p className="text-xs text-muted-foreground">Dosya</p><p className="truncate font-medium" title={item.filename ?? ""}>{item.filename ?? "—"}</p></div>
              <div><p className="text-xs text-muted-foreground">Çözünürlük</p><p className="num font-medium">{item.width} × {item.height}</p></div>
              <div><p className="text-xs text-muted-foreground">Güven eşiği / IoU</p><p className="num font-medium">{fmt(item.conf, 2)} / {fmt(item.iou, 2)}</p></div>
              <div><p className="text-xs text-muted-foreground">Cihaz</p><p className="truncate font-medium" title={item.device}>{item.device}</p></div>
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}

export default function HistoryPage() {
  const [filters, setFilters] = useState(EMPTY);
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [data, setData] = useState<HistoryList | null>(null);
  const [loading, setLoading] = useState(true);
  const [detailId, setDetailId] = useState<number | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setData(await api.history({ ...filters, page, page_size: PAGE_SIZE }));
    } catch (e) {
      toast.error("Geçmiş yüklenemedi", { description: (e as Error).message });
    } finally {
      setLoading(false);
    }
  }, [filters, page]);
  useEffect(() => void load(), [load]);

  // Debounced search box.
  useEffect(() => {
    const id = setTimeout(() => { setFilters((f) => (f.q === query ? f : { ...f, q: query })); setPage(1); }, 300);
    return () => clearTimeout(id);
  }, [query]);

  const setFilter = (patch: Partial<typeof EMPTY>) => { setFilters((f) => ({ ...f, ...patch })); setPage(1); };
  const filtered = Object.values(filters).some(Boolean);
  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE_SIZE)) : 1;

  const remove = async (item: HistoryItem) => {
    try {
      await api.deleteHistory(item.id);
      toast.success(`Analiz #${item.id} silindi`);
      void load();
    } catch (e) {
      toast.error("Silinemedi", { description: (e as Error).message });
    }
  };

  const clearAll = async () => {
    try {
      const { deleted } = await api.clearHistory();
      toast.success(`${deleted} kayıt silindi`);
      setConfirmClear(false);
      setPage(1);
      void load();
    } catch (e) {
      toast.error("Silinemedi", { description: (e as Error).message });
    }
  };

  return (
    <>
      <PageHeader
        title="Analiz Geçmişi"
        description="Kaydedilen bütün analizler. Karşılaştırmalı analizlerde iki modelin sonucu aynı kayıt altında tutulur."
        actions={
          <>
            <Button variant="secondary" onClick={load}><RefreshCw />Yenile</Button>
            <Button variant="danger" disabled={!data?.total && !filtered} onClick={() => setConfirmClear(true)}><Trash2 />Tümünü Sil</Button>
          </>
        }
      />

      <Card className="mb-4 grid gap-3 p-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
        <div className="sm:col-span-2 xl:col-span-2">
          <Label htmlFor="h-q">Ara</Label>
          <div className="relative mt-1.5">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input id="h-q" className="pl-8" placeholder="Dosya adı veya kayıt numarası" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
        </div>
        <div><Label>Model</Label><Select className="mt-1.5" ariaLabel="Model" value={filters.model} onChange={(v) => setFilter({ model: v })} options={[{ value: "", label: "Tüm modeller" }, { value: "yolo11", label: "YOLO11" }, { value: "yolo26", label: "YOLO26" }]} /></div>
        <div><Label>Kaynak</Label><Select className="mt-1.5" ariaLabel="Kaynak" value={filters.source} onChange={(v) => setFilter({ source: v })} options={[{ value: "", label: "Tüm kaynaklar" }, { value: "image", label: "Görsel" }, { value: "camera", label: "Kamera" }, { value: "sample", label: "Test örneği" }]} /></div>
        <div><Label>Sonuç</Label><Select className="mt-1.5" ariaLabel="Sonuç" value={filters.defect} onChange={(v) => setFilter({ defect: v })} options={[{ value: "", label: "Hepsi" }, { value: "yes", label: "Hata bulunan" }, { value: "no", label: "Hata bulunmayan" }]} /></div>
        <div><Label htmlFor="h-from">Başlangıç</Label><Input id="h-from" type="date" className="mt-1.5" value={filters.date_from} onChange={(e) => setFilter({ date_from: e.target.value })} /></div>
        <div><Label htmlFor="h-to">Bitiş</Label><Input id="h-to" type="date" className="mt-1.5" value={filters.date_to} onChange={(e) => setFilter({ date_to: e.target.value })} /></div>
      </Card>

      <Card>
        {loading && !data ? (
          <div className="space-y-2 p-4">{Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-10" />)}</div>
        ) : !data?.items.length ? (
          <EmptyState
            icon={<HistoryIcon />}
            title={filtered ? "Bu filtrelere uyan kayıt yok" : "Henüz kaydedilmiş analiz yok"}
            description={filtered ? "Filtreleri değiştirin veya temizleyin." : "Görsel analizleri otomatik kaydedilir; kamera analizlerini “Sonucu Kaydet” ile ekleyebilirsiniz."}
            action={filtered
              ? <Button variant="secondary" onClick={() => { setFilters(EMPTY); setQuery(""); setPage(1); }}>Filtreleri Temizle</Button>
              : <Button asChild><Link to="/gorsel">Görsel Analizine Git</Link></Button>}
          />
        ) : (
          <>
            <Table>
              <thead>
                <tr><Th>#</Th><Th>Tarih ve saat</Th><Th>Kaynak</Th><Th>Model</Th><Th>Tespit</Th><Th>Hata türü</Th><Th className="text-right">Ort. güven</Th><Th className="text-right">Analiz süresi</Th><Th /></tr>
              </thead>
              <tbody>
                {data.items.map((item) => (
                  <tr key={item.id} className="transition-colors hover:bg-accent/40">
                    <Td className="num text-muted-foreground">{item.id}</Td>
                    <Td className="num whitespace-nowrap">{fmtDateTime(item.created_at)}</Td>
                    <Td>
                      <p>{SOURCE_LABEL[item.source]}</p>
                      {item.filename && <p className="max-w-[180px] truncate text-xs text-muted-foreground" title={item.filename}>{item.filename}</p>}
                    </Td>
                    <Td>{item.mode === "compare" ? <Badge variant="primary">Karşılaştırma</Badge> : <ModelTag modelKey={item.mode} />}</Td>
                    <Td>
                      <div className="flex flex-col gap-1">
                        {item.results.map((r) => (
                          <span key={r.model} className="num flex items-center gap-2 whitespace-nowrap">
                            <ModelDot modelKey={r.model} />
                            <span className={r.det_count ? "font-medium text-danger" : "text-success"}>{r.det_count ? `${fmtInt(r.det_count)} hata` : "Hata yok"}</span>
                          </span>
                        ))}
                      </div>
                    </Td>
                    <Td className="text-muted-foreground"><ClassList classes={item.results.reduce((best, r) => (r.det_count > Object.values(best).reduce((s, n) => s + n, 0) ? r.classes : best), {} as Record<string, number>)} /></Td>
                    <Td className="num text-right">{item.results.map((r) => <div key={r.model}>{r.avg_conf === null ? "—" : fmt(r.avg_conf, 2)}</div>)}</Td>
                    <Td className="num text-right">{item.results.map((r) => <div key={r.model}>{fmtMs(r.inference_ms)}</div>)}</Td>
                    <Td className="text-right">
                      <span className="inline-flex gap-1">
                        <Button variant="ghost" size="icon" className="size-8" aria-label={`Analiz ${item.id} ayrıntısı`} onClick={() => setDetailId(item.id)}><Eye /></Button>
                        <Button variant="ghost" size="icon" className="size-8 hover:text-danger" aria-label={`Analiz ${item.id} sil`} onClick={() => remove(item)}><Trash2 /></Button>
                      </span>
                    </Td>
                  </tr>
                ))}
              </tbody>
            </Table>
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-[13px] text-muted-foreground">
              <span>Toplam <b className="num text-foreground">{fmtInt(data.total)}</b> kayıt</span>
              <span className="flex items-center gap-2">
                <Button variant="outline" size="icon" className="size-8" disabled={page <= 1} onClick={() => setPage((p) => p - 1)} aria-label="Önceki sayfa"><ChevronLeft /></Button>
                <span className="num">Sayfa {page} / {pages}</span>
                <Button variant="outline" size="icon" className="size-8" disabled={page >= pages} onClick={() => setPage((p) => p + 1)} aria-label="Sonraki sayfa"><ChevronRight /></Button>
              </span>
            </div>
          </>
        )}
      </Card>

      <DetailDialog id={detailId} onClose={() => setDetailId(null)} />

      <Dialog open={confirmClear} onOpenChange={setConfirmClear}>
        <DialogContent title="Tüm geçmiş silinsin mi?" description="Kaydedilen bütün analizler ve görselleri kalıcı olarak silinir. Bu işlem geri alınamaz.">
          <div className="flex justify-end gap-2">
            <Button variant="secondary" onClick={() => setConfirmClear(false)}>Vazgeç</Button>
            <Button variant="danger" onClick={clearAll}><Trash2 />Evet, tümünü sil</Button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
