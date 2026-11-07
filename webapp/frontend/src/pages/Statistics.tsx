import { Check, FileImage, Gauge, Info, Target } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ModelDot } from "@/components/analysis";
import { axisProps, ChartCard, ChartTooltip, COLOR, gridProps, Legend } from "@/components/charts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle, EmptyState, PageHeader, Skeleton, Stat, Table, Td, Th } from "@/components/ui/primitives";
import { Select, Tabs, TabsList, TabsTrigger } from "@/components/ui/radix";
import { api, MODEL_KEYS, type EvalModel, type Evaluation, type ModelKey, type TestMetrics } from "@/lib/api";
import { cn, fmt, fmtInt } from "@/lib/utils";

const M_COLOR: Record<ModelKey, string> = { yolo11: COLOR.m11, yolo26: COLOR.m26 };

const METRICS: { key: string; label: string }[] = [
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1-Score" },
  { key: "map50", label: "mAP50" },
  { key: "map50_95", label: "mAP50-95" },
];

const OUTCOMES = [
  { key: "success", label: "Doğru bulundu (IoU ≥ 0,5)", color: COLOR.success },
  { key: "low_iou", label: "Kısmen bulundu (IoU < 0,5)", color: COLOR.warning },
  { key: "false_negative", label: "Kaçırıldı", color: COLOR.danger },
  { key: "true_negative", label: "Hatasız, doğru geçti", color: COLOR.primary },
  { key: "false_positive", label: "Yanlış alarm", color: COLOR.m26 },
];

const CURVES = [
  { value: "mask_map50_95", label: "Doğrulama Mask mAP50-95" },
  { value: "mask_map50", label: "Doğrulama Mask mAP50" },
  { value: "box_map50", label: "Doğrulama Box mAP50" },
  { value: "val_seg_loss", label: "Doğrulama maske kaybı" },
  { value: "train_seg_loss", label: "Eğitim maske kaybı" },
];

type Row = { label: string; get: (m: EvalModel) => number | null | undefined; digits: number; better: "high" | "low" | null; unit?: string };

export default function Statistics() {
  const [ev, setEv] = useState<Evaluation | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [kind, setKind] = useState<"mask" | "box">("mask");
  const [curve, setCurve] = useState("mask_map50_95");

  useEffect(() => {
    api.evaluation().then(setEv).catch((e) => setError((e as Error).message));
  }, []);

  const models = ev?.models ?? {};
  const evaluated = MODEL_KEYS.filter((k) => models[k]?.evaluated);
  const first = evaluated.length ? models[evaluated[0]] : undefined;

  const metricData = useMemo(
    () => METRICS.map((m) => {
      const row: Record<string, string | number> = { name: m.label };
      evaluated.forEach((k) => (row[k] = models[k]!.metrics![`${kind}_${m.key}` as keyof TestMetrics]));
      return row;
    }),
    [ev, kind], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const curveData = useMemo(() => {
    const len = Math.max(0, ...MODEL_KEYS.map((k) => models[k]?.curves?.epoch?.length ?? 0));
    return Array.from({ length: len }, (_, i) => {
      const row: Record<string, number> = { epoch: i + 1 };
      MODEL_KEYS.forEach((k) => {
        const v = models[k]?.curves?.[curve]?.[i];
        if (v !== undefined) row[k] = v;
      });
      return row;
    });
  }, [ev, curve]); // eslint-disable-line react-hooks/exhaustive-deps

  const rows: Row[] = [
    ...(["mask", "box"] as const).flatMap((t) => METRICS.map<Row>((m) => ({
      label: `${t === "mask" ? "Maske" : "Kutu"} ${m.label}`, digits: 4, better: "high",
      get: (e) => e.metrics?.[`${t}_${m.key}` as keyof TestMetrics],
    }))),
    { label: "Ortalama çıkarım süresi (tek görsel)", get: (e) => e.latency?.inference_ms, digits: 2, better: "low", unit: " ms" },
    { label: "Saf çıkarım FPS", get: (e) => e.latency?.pure_inference_fps, digits: 1, better: "high" },
    { label: "Tüm işlem FPS (ön + çıkarım + son)", get: (e) => e.latency?.pipeline_fps, digits: 1, better: "high" },
    { label: "Model dosya boyutu", get: (e) => e.model_size_mb, digits: 2, better: "low", unit: " MB" },
    { label: "Epoch başına eğitim süresi (medyan)", get: (e) => e.median_epoch_s, digits: 1, better: "low", unit: " sn" },
    { label: "Tamamlanan epoch", get: (e) => e.training?.completed_epochs, digits: 0, better: null },
    { label: "Test edilen görsel sayısı", get: (e) => e.num_images, digits: 0, better: null },
  ];

  if (error) return (<><PageHeader title="İstatistikler" /><Card className="border-danger/30 bg-danger/5 p-4 text-[13px] text-danger">{error}</Card></>);
  if (!ev) return (<><PageHeader title="İstatistikler" /><div className="grid gap-4 md:grid-cols-2"><Skeleton className="h-72 rounded-xl" /><Skeleton className="h-72 rounded-xl" /></div></>);

  return (
    <>
      <PageHeader
        title="İstatistikler ve Model Performansı"
        description="Eğitimde hiç kullanılmayan test seti üzerinde, gerçek etiketlerle ölçülen sonuçlar. Buradaki değerler tahmin veya örnek değildir."
      />

      {!ev.available ? (
        <Card>
          <EmptyState
            icon={<Target />}
            title="Test değerlendirmesi bulunamadı"
            description="Gerçek ölçüm olmadığı için performans değeri gösterilmiyor. Proje klasöründe src/evaluation/evaluate_segmentation.py betiğini iki model için çalıştırın."
          />
        </Card>
      ) : (
        <div className="space-y-4">
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Card className="p-4"><Stat label="Test edilen görsel" value={fmtInt(first?.num_images)} hint={ev.dataset?.splits?.test ? `${fmtInt(ev.dataset.splits.test.defective_images)} hatalı · ${fmtInt(ev.dataset.splits.test.negative_images)} hatasız` : undefined} valueClassName="text-2xl" /></Card>
            <Card className="p-4"><Stat label="Gerçek hata bölgesi" value={fmtInt(ev.dataset?.splits?.test?.instances)} hint="test setindeki etiketli bölge sayısı" valueClassName="text-2xl" /></Card>
            <Card className="p-4"><Stat label="Değerlendirme ayarı" value={first?.eval_settings ? `${first.eval_settings.imgsz} px` : "—"} hint={first?.eval_settings ? `güven ${fmt(first.eval_settings.conf, 3)} · IoU ${fmt(first.eval_settings.iou, 2)} (iki model aynı)` : undefined} valueClassName="text-2xl" /></Card>
            <Card className="p-4"><Stat label="Ölçüm cihazı" value={<span className="text-base">{first?.environment?.gpu_name?.replace("NVIDIA GeForce ", "") ?? first?.environment?.cpu ?? "—"}</span>} hint="hız ölçümleri bu cihaza aittir" /></Card>
          </div>

          <div className="grid gap-4 xl:grid-cols-3">
            <ChartCard
              className="xl:col-span-2"
              title="Doğruluk metrikleri"
              description="1,00'e yakın olan daha iyidir"
              height={300}
              action={
                <Tabs value={kind} onValueChange={(v) => setKind(v as "mask" | "box")}>
                  <TabsList><TabsTrigger value="mask">Maske (segmentasyon)</TabsTrigger><TabsTrigger value="box">Kutu (bounding box)</TabsTrigger></TabsList>
                </Tabs>
              }
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={metricData} margin={{ top: 8, right: 8, left: -14, bottom: 0 }} barGap={4}>
                  <CartesianGrid {...gridProps} />
                  <XAxis dataKey="name" {...axisProps} />
                  <YAxis {...axisProps} axisLine={false} domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} />
                  <Tooltip cursor={{ fill: "hsl(var(--accent))" }} content={<ChartTooltip format={(v) => fmt(v, 4)} />} />
                  {evaluated.map((k) => <Bar isAnimationActive={false} key={k} dataKey={k} name={models[k]!.full_name} fill={M_COLOR[k]} radius={[4, 4, 0, 0]} maxBarSize={38} />)}
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <Card className="flex flex-col">
              <CardHeader><div><CardTitle className="flex items-center gap-2"><Gauge className="size-4 text-primary" />Hız</CardTitle><CardDescription>Tek görsel (batch 1), {first?.latency?.images ?? "—"} test görselinin ortalaması</CardDescription></div></CardHeader>
              <CardContent className="flex flex-1 flex-col gap-6">
                {evaluated.map((k) => {
                  const l = models[k]!.latency;
                  const maxMs = Math.max(...evaluated.map((e) => models[e]!.latency?.inference_ms ?? 0));
                  return (
                    <div key={k}>
                      <div className="mb-1.5 flex items-baseline justify-between">
                        <span className="flex items-center gap-2 text-sm font-medium"><ModelDot modelKey={k} />{models[k]!.full_name}</span>
                        <span className="num text-sm"><b className="text-base">{fmt(l?.inference_ms, 2)}</b> ms</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-muted"><div className="h-full rounded-full" style={{ width: `${((l?.inference_ms ?? 0) / maxMs) * 100}%`, background: M_COLOR[k] }} /></div>
                      <p className="num mt-1.5 text-xs text-muted-foreground">{fmt(l?.pure_inference_fps, 0)} FPS saf çıkarım · {fmt(l?.pipeline_fps, 0)} FPS tüm işlem</p>
                    </div>
                  );
                })}
                <p className="mt-auto text-xs leading-relaxed text-muted-foreground">Çubuk kısa olan daha hızlıdır. Gerçek zamanlı kullanım için genelde 30 FPS yeterlidir.</p>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader><div><CardTitle>Ayrıntılı karşılaştırma tablosu</CardTitle><CardDescription>Her satırda daha iyi olan değer işaretlenir. Tek bir metrik genel kazananı belirlemez.</CardDescription></div></CardHeader>
            <CardContent className="px-2 pb-2">
              <Table>
                <thead>
                  <tr>
                    <Th>Metrik</Th>
                    {evaluated.map((k) => <Th key={k} className="text-right"><span className="inline-flex items-center gap-2 normal-case"><ModelDot modelKey={k} />{models[k]!.full_name}</span></Th>)}
                    <Th className="text-right">Fark</Th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => {
                    const vals = evaluated.map((k) => row.get(models[k]!));
                    const [a, b] = vals;
                    const comparable = row.better && vals.length === 2 && a != null && b != null && a !== b;
                    const best = comparable ? ((row.better === "high") === (a! > b!) ? 0 : 1) : -1;
                    return (
                      <tr key={row.label}>
                        <Td>{row.label}</Td>
                        {vals.map((v, i) => (
                          <Td key={i} className={cn("num text-right", best === i && "font-semibold text-success")}>
                            <span className="inline-flex items-center gap-1.5">{best === i && <Check className="size-3.5" />}{row.digits ? fmt(v, row.digits) : fmtInt(v)}{v != null && row.unit}</span>
                          </Td>
                        ))}
                        <Td className="num text-right text-muted-foreground">{comparable ? `${fmt(Math.abs(a! - b!), row.digits)}${row.unit ?? ""}` : "—"}</Td>
                      </tr>
                    );
                  })}
                </tbody>
              </Table>
            </CardContent>
          </Card>

          <div className="grid gap-4 xl:grid-cols-2">
            <Card>
              <CardHeader>
                <div>
                  <CardTitle className="flex items-center gap-2"><FileImage className="size-4 text-primary" />Görsel bazında sonuçlar</CardTitle>
                  <CardDescription>{fmtInt(first?.num_images)} test görselinin her biri için (güven eşiği 0,25)</CardDescription>
                </div>
              </CardHeader>
              <CardContent className="space-y-5">
                {evaluated.map((k) => {
                  const lv = models[k]!.image_level;
                  if (!lv) return <p key={k} className="text-[13px] text-muted-foreground">{models[k]!.full_name}: görsel bazında sonuç dosyası yok.</p>;
                  const total = Object.values(lv).reduce((s, n) => s + n, 0);
                  return (
                    <div key={k}>
                      <p className="mb-2 flex items-center gap-2 text-sm font-medium"><ModelDot modelKey={k} />{models[k]!.full_name}</p>
                      <div className="flex h-7 overflow-hidden rounded-md">
                        {OUTCOMES.filter((o) => lv[o.key]).map((o) => (
                          <div key={o.key} title={`${o.label}: ${lv[o.key]}`} className="num flex items-center justify-center text-xs font-semibold text-black/80" style={{ width: `${(lv[o.key] / total) * 100}%`, background: o.color }}>
                            {lv[o.key] / total > 0.07 && lv[o.key]}
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                })}
                <Legend items={OUTCOMES.filter((o) => evaluated.some((k) => models[k]!.image_level?.[o.key])).map((o) => ({ label: o.label, color: o.color }))} />
              </CardContent>
            </Card>

            <ChartCard
              title="Eğitim süreci"
              description="Epoch'a göre doğrulama (val) seti değerleri"
              action={<div className="w-60"><Select ariaLabel="Eğri seç" value={curve} onChange={setCurve} options={CURVES} /></div>}
            >
              {!curveData.length ? <div className="flex h-full items-center justify-center text-[13px] text-muted-foreground">Eğitim kaydı bulunamadı.</div> : (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curveData} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                    <CartesianGrid {...gridProps} />
                    <XAxis dataKey="epoch" {...axisProps} type="number" domain={[1, "dataMax"]} tickCount={6} />
                    <YAxis {...axisProps} axisLine={false} domain={curve.includes("loss") ? ["auto", "auto"] : [0, "auto"]} tickFormatter={(v: number) => fmt(v, 2)} />
                    <Tooltip content={<ChartTooltip format={(v) => fmt(v, 4)} />} labelFormatter={(l) => `Epoch ${l}`} />
                    {MODEL_KEYS.filter((k) => models[k]?.curves?.[curve]).map((k) => (
                      <Line key={k} dataKey={k} name={models[k]!.full_name} stroke={M_COLOR[k]} strokeWidth={2} dot={false} isAnimationActive={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              )}
            </ChartCard>
          </div>

          <Card className="flex items-start gap-3 p-4 text-[13px] leading-relaxed text-muted-foreground">
            <Info className="mt-0.5 size-4 shrink-0 text-primary" />
            <div className="space-y-1.5">
              <p><b className="font-medium text-foreground">Bu sayılar nasıl okunmalı?</b> Precision “bulduğu hataların ne kadarı gerçekten hata”, Recall “gerçek hataların ne kadarını buldu” sorusunu yanıtlar. F1 ikisinin dengesidir; mAP ise farklı eşiklerdeki genel doğruluğu özetler.</p>
              <p>Güven skoru tek başına bir doğruluk ölçüsü değildir: bir model yüksek güvenle yanlış tespit de yapabilir. Doğruluk yalnızca gerçek etiketlerle karşılaştırılarak ölçülür.</p>
              <p>İki model aynı veriyle, aynı ayarlarla ve birer kez (seed 42) eğitildi. Aradaki küçük farkların bir kısmı tesadüfi olabilir.</p>
            </div>
          </Card>
        </div>
      )}
    </>
  );
}

