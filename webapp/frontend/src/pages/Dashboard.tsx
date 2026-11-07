import { ArrowRight, BarChart3, CircleCheck, Cpu, Image, Loader2, ScanSearch, TriangleAlert, Video } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ModelDot } from "@/components/analysis";
import { axisProps, ChartCard, ChartTooltip, COLOR, gridProps, Legend } from "@/components/charts";
import { Button } from "@/components/ui/button";
import { Badge, Card, EmptyState, PageHeader, Skeleton } from "@/components/ui/primitives";
import { api, MODE_LABEL, MODEL_KEYS, MODEL_LABEL, type Stats } from "@/lib/api";
import { useApp } from "@/lib/store";
import { cn, fmt, fmtDateTime, fmtDay, fmtInt } from "@/lib/utils";

const DAYS = 14;

function Kpi({ label, value, hint, icon, tone }: { label: string; value: React.ReactNode; hint?: React.ReactNode; icon: React.ReactNode; tone?: string }) {
  return (
    <Card className="p-4">
      <div className="flex items-start justify-between gap-3">
        <p className="text-[13px] text-muted-foreground">{label}</p>
        <span className={cn("flex size-8 items-center justify-center rounded-lg border border-border bg-surface-2 text-muted-foreground [&_svg]:size-4", tone)}>{icon}</span>
      </div>
      <p className="num mt-1 text-[28px] font-semibold leading-tight tracking-tight">{value}</p>
      {hint && <p className="mt-1 text-xs text-muted-foreground">{hint}</p>}
    </Card>
  );
}

function NoData({ text = "Henüz analiz kaydı yok." }: { text?: string }) {
  return <div className="flex h-full items-center justify-center text-[13px] text-muted-foreground">{text}</div>;
}

export default function Dashboard() {
  const { mode, models, isReady, isLoading } = useApp();
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.stats(DAYS).then(setStats).catch((e) => setError((e as Error).message));
  }, []);

  const daily = useMemo(() => {
    const byDay = new Map((stats?.daily ?? []).map((d) => [d.day, d]));
    return Array.from({ length: DAYS }, (_, i) => {
      const d = new Date();
      d.setDate(d.getDate() - (DAYS - 1 - i));
      const key = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
      const row = byDay.get(key);
      return { day: fmtDay(key), defects: row?.defects ?? 0, analyses: row?.analyses ?? 0 };
    });
  }, [stats]);

  const perModel = useMemo(
    () => MODEL_KEYS.map((k) => {
      const m = stats?.per_model.find((p) => p.model === k);
      return { key: k, name: MODEL_LABEL[k], analyses: m?.analyses ?? 0, inference: m?.avg_inference_ms ?? 0, total: m?.avg_total_ms ?? 0, has: !!m };
    }),
    [stats],
  );
  const classData = Object.entries(stats?.classes ?? {}).map(([name, value]) => ({ name, value }));
  const empty = !!stats && stats.total_analyses === 0;
  const anyTiming = perModel.some((m) => m.has);

  return (
    <>
      <PageHeader
        title="Genel Bakış"
        description="Yapılan analizlerin özeti. Buradaki bütün sayılar ve grafikler kaydedilmiş gerçek analizlerden hesaplanır."
        actions={
          <>
            <Button asChild variant="secondary"><Link to="/gorsel"><Image />Görsel Analizi</Link></Button>
            <Button asChild><Link to="/kamera"><Video />Canlı Kamera</Link></Button>
          </>
        }
      />

      {error && <Card className="mb-4 border-danger/30 bg-danger/5 p-4 text-[13px] text-danger">{error}</Card>}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {!stats ? (
          Array.from({ length: 4 }, (_, i) => <Skeleton key={i} className="h-[112px] rounded-xl" />)
        ) : (
          <>
            <Kpi label="Toplam Analiz" value={fmtInt(stats.total_analyses)} icon={<ScanSearch />} hint={stats.last_analysis_at ? `Son analiz: ${fmtDateTime(stats.last_analysis_at)}` : "Henüz analiz yapılmadı"} />
            <Kpi label="Tespit Edilen Hata" value={fmtInt(stats.total_defects)} icon={<TriangleAlert />} tone="text-danger" hint={`${fmtInt(stats.analyses_with_defect)} analizde hata bulundu`} />
            <Kpi label="Hata Tespit Edilmeyen Analiz" value={fmtInt(stats.analyses_clean)} icon={<CircleCheck />} tone="text-success"
                 hint={stats.total_analyses ? `Analizlerin %${fmt((stats.analyses_clean / stats.total_analyses) * 100, 0)}'i` : "—"} />
            <Kpi
              label="Aktif Model"
              value={<span className="text-2xl">{MODE_LABEL[mode]}</span>}
              icon={isLoading(mode) ? <Loader2 className="animate-spin" /> : <Cpu />}
              tone="text-primary"
              hint={isReady(mode) ? "Hazır — analiz yapılabilir" : isLoading(mode) ? "Model yükleniyor…" : "Model henüz yüklenmedi"}
            />
          </>
        )}
      </div>

      {empty && (
        <Card className="mt-4">
          <EmptyState
            icon={<BarChart3 />}
            title="Henüz kaydedilmiş analiz yok"
            description="Bir kumaş görseli yükleyin veya canlı kamerayı başlatın. Kaydedilen her analiz burada istatistiklere eklenir."
            action={
              <div className="flex flex-wrap justify-center gap-2">
                <Button asChild><Link to="/gorsel"><Image />Görsel Analizine Başla</Link></Button>
                <Button asChild variant="secondary"><Link to="/karsilastirma">Modelleri Karşılaştır<ArrowRight /></Link></Button>
              </div>
            }
          />
        </Card>
      )}

      {!empty && (
      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <ChartCard className="xl:col-span-2" title="Günlük hata tespit sayıları" description={`Son ${DAYS} gün · kaydedilen analizlerde bulunan hata sayısı`}>
          {empty ? <NoData /> : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={daily} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid {...gridProps} />
                <XAxis dataKey="day" {...axisProps} interval="preserveStartEnd" />
                <YAxis {...axisProps} allowDecimals={false} axisLine={false} />
                <Tooltip cursor={{ fill: "hsl(var(--accent))" }} content={<ChartTooltip />} />
                <Bar isAnimationActive={false} dataKey="defects" name="Tespit edilen hata" fill={COLOR.danger} radius={[4, 4, 0, 0]} maxBarSize={28} />
                <Bar isAnimationActive={false} dataKey="analyses" name="Analiz sayısı" fill={COLOR.primary} radius={[4, 4, 0, 0]} maxBarSize={28} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>

        <ChartCard title="Hata türlerinin dağılımı" description="Modellerin tanıdığı sınıflara göre">
          {!classData.length ? <NoData text={empty ? "Henüz analiz kaydı yok." : "Kayıtlı analizlerde hata bulunmadı."} /> : (
            <div className="flex h-full flex-col">
              <div className="min-h-0 flex-1">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie isAnimationActive={false} data={classData} dataKey="value" nameKey="name" innerRadius="58%" outerRadius="86%" paddingAngle={classData.length > 1 ? 3 : 0} stroke="none">
                      {classData.map((_, i) => <Cell key={i} fill={[COLOR.danger, COLOR.warning, COLOR.primary, COLOR.m26][i % 4]} />)}
                    </Pie>
                    <Tooltip content={<ChartTooltip />} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <Legend items={classData.map((c, i) => ({ label: `${c.name} (${fmtInt(c.value)})`, color: [COLOR.danger, COLOR.warning, COLOR.primary, COLOR.m26][i % 4] }))} />
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">Modeller tek sınıfla (“Hata”) eğitildiği için leke, yırtık gibi alt türler ayrıştırılmaz.</p>
            </div>
          )}
        </ChartCard>

        <ChartCard className="xl:col-span-2" title="YOLO11 / YOLO26 işlem süreleri" description="Kaydedilen analizlerdeki ortalama süreler (ms) — düşük olan daha hızlı"
                   action={<Legend items={[{ label: "Çıkarım", color: COLOR.primary }, { label: "Toplam (sunucu)", color: COLOR.muted }]} />}>
          {!anyTiming ? <NoData /> : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perModel} margin={{ top: 8, right: 8, left: -10, bottom: 0 }} barGap={6}>
                <CartesianGrid {...gridProps} />
                <XAxis dataKey="name" {...axisProps} />
                <YAxis {...axisProps} axisLine={false} unit=" ms" width={64} />
                <Tooltip cursor={{ fill: "hsl(var(--accent))" }} content={<ChartTooltip format={(v) => `${fmt(v, 2)} ms`} />} />
                <Bar isAnimationActive={false} dataKey="inference" name="Çıkarım süresi" radius={[4, 4, 0, 0]} maxBarSize={56}>
                  {perModel.map((m) => <Cell key={m.key} fill={m.key === "yolo11" ? COLOR.m11 : COLOR.m26} />)}
                </Bar>
                <Bar isAnimationActive={false} dataKey="total" name="Toplam süre" fill={COLOR.muted} fillOpacity={0.45} radius={[4, 4, 0, 0]} maxBarSize={56} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>

        <ChartCard title="Model bazlı analiz sayıları" description="Her modelin kaç analizde çalıştığı">
          {!anyTiming ? <NoData /> : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perModel} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 0 }}>
                <CartesianGrid {...gridProps} horizontal={false} vertical />
                <XAxis type="number" {...axisProps} allowDecimals={false} />
                <YAxis type="category" dataKey="name" {...axisProps} axisLine={false} width={64} />
                <Tooltip cursor={{ fill: "hsl(var(--accent))" }} content={<ChartTooltip />} />
                <Bar isAnimationActive={false} dataKey="analyses" name="Analiz sayısı" radius={[0, 4, 4, 0]} maxBarSize={34}>
                  {perModel.map((m) => <Cell key={m.key} fill={m.key === "yolo11" ? COLOR.m11 : COLOR.m26} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </ChartCard>
      </div>
      )}

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        {MODEL_KEYS.map((k) => {
          const m = models[k];
          return (
            <Card key={k} className="flex flex-wrap items-center gap-4 p-4">
              <div className="min-w-0 flex-1">
                <p className="flex items-center gap-2 text-sm font-semibold"><ModelDot modelKey={k} />{m?.full_name ?? MODEL_LABEL[k]}</p>
                <p className="mt-1 text-xs text-muted-foreground">
                  {m?.test_metrics
                    ? <>Test seti: Mask mAP50 <b className="num text-foreground">{fmt(m.test_metrics.mask_map50, 3)}</b> · F1 <b className="num text-foreground">{fmt(m.test_metrics.mask_f1, 3)}</b></>
                    : "Test sonucu bulunamadı"}
                </p>
              </div>
              <Badge variant={m?.status === "ready" ? "success" : m?.status === "error" ? "danger" : m?.status === "loading" ? "warning" : "default"}>
                {m?.status === "ready" ? "Hazır" : m?.status === "loading" ? "Yükleniyor" : m?.status === "error" ? "Hata" : "Yüklenmedi"}
              </Badge>
              <Button asChild variant="ghost" size="sm"><Link to="/istatistikler">Performans<ArrowRight /></Link></Button>
            </Card>
          );
        })}
      </div>
    </>
  );
}
