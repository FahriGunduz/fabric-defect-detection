import { Moon, RotateCcw, Sun } from "lucide-react";
import type { ReactNode } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Card, PageHeader } from "@/components/ui/primitives";
import { Select, Slider, Switch } from "@/components/ui/radix";
import { DEFAULT_SETTINGS, useApp, type Settings } from "@/lib/store";
import { cn, fmt } from "@/lib/utils";

function Section({ title, description, children }: { title: string; description: string; children: ReactNode }) {
  return (
    <Card className="grid gap-x-8 gap-y-4 p-5 lg:grid-cols-[260px_minmax(0,1fr)]">
      <div>
        <h2 className="text-sm font-semibold">{title}</h2>
        <p className="mt-1 text-[13px] leading-relaxed text-muted-foreground">{description}</p>
      </div>
      <div className="divide-y divide-border/60">{children}</div>
    </Card>
  );
}

function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 py-3 first:pt-0 last:pb-0">
      <div className="min-w-0 max-w-md">
        <p className="text-sm font-medium">{label}</p>
        {hint && <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{hint}</p>}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

function SliderRow({ label, hint, value, min, max, step, digits, onCommit }: {
  label: string; hint: string; value: number; min: number; max: number; step: number; digits: number; onCommit: (v: number) => void;
}) {
  return (
    <Row label={label} hint={hint}>
      <div className="flex w-64 items-center gap-3">
        <Slider min={min} max={max} step={step} value={[value]} onValueChange={([v]) => onCommit(v)} aria-label={label} />
        <span className="num w-10 text-right text-sm font-medium">{fmt(value, digits)}</span>
      </div>
    </Row>
  );
}

export default function SettingsPage() {
  const { settings, updateSettings } = useApp();
  const set = <K extends keyof Settings>(key: K) => (value: Settings[K]) => updateSettings({ [key]: value } as Partial<Settings>);

  return (
    <>
      <PageHeader
        title="Ayarlar"
        description="Ayarlar bu tarayıcıda saklanır ve bütün ekranlarda geçerlidir. Analiz ayarları iki modele de aynı şekilde uygulanır."
        actions={
          <Button variant="secondary" onClick={() => { updateSettings({ ...DEFAULT_SETTINGS, sidebarCollapsed: settings.sidebarCollapsed }); toast.success("Ayarlar varsayılana döndürüldü"); }}>
            <RotateCcw />Varsayılana Dön
          </Button>
        }
      />

      <div className="space-y-4">
        <Section title="Görünüm" description="Koyu tema varsayılandır; aydınlık ortamlarda açık temayı kullanabilirsiniz.">
          <Row label="Tema">
            <div className="inline-flex h-9 items-center gap-0.5 rounded-lg border border-border bg-surface-2 p-0.5">
              {([["dark", "Koyu", Moon], ["light", "Açık", Sun]] as const).map(([value, label, Icon]) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => updateSettings({ theme: value })}
                  aria-pressed={settings.theme === value}
                  className={cn("inline-flex h-full items-center gap-2 rounded-md px-3 text-[13px] font-medium transition-colors", settings.theme === value ? "bg-background text-foreground shadow-sm" : "text-muted-foreground hover:text-foreground")}
                >
                  <Icon className="size-3.5" />{label}
                </button>
              ))}
            </div>
          </Row>
        </Section>

        <Section title="Analiz" description="Modelin hangi tespitleri göstereceğini belirler. Karşılaştırmanın adil olması için iki modelde hep aynı değerler kullanılır.">
          <SliderRow label="Güven eşiği" hint="Bu değerin altındaki tespitler gösterilmez. Düşürürseniz daha çok hata yakalanır ama yanlış alarm artabilir. Varsayılan: 0,25." value={settings.conf} min={0.05} max={0.95} step={0.05} digits={2} onCommit={set("conf")} />
          <SliderRow label="IoU eşiği (NMS)" hint="Üst üste binen tespitlerin ne kadar örtüşünce tek sayılacağını belirler. Varsayılan: 0,70." value={settings.iou} min={0.3} max={0.9} step={0.05} digits={2} onCommit={set("iou")} />
          <Row label="Model giriş boyutu" hint="Görüntü modele verilmeden önce bu boyuta getirilir. Modeller 640 px ile eğitildi; farklı değerler doğruluğu ve hızı değiştirir.">
            <div className="w-40">
              <Select ariaLabel="Model giriş boyutu" value={String(settings.imgsz)} onChange={(v) => updateSettings({ imgsz: Number(v) })}
                      options={[{ value: "480", label: "480 px (hızlı)" }, { value: "640", label: "640 px (eğitim)" }, { value: "960", label: "960 px" }, { value: "1280", label: "1280 px (yavaş)" }]} />
            </div>
          </Row>
        </Section>

        <Section title="Görüntü üzerindeki işaretler" description="Tespit edilen hataların ekranda nasıl gösterileceği.">
          <Row label="Sınırlayıcı kutular" hint="Her hatanın etrafına dikdörtgen çizer."><Switch checked={settings.showBoxes} onCheckedChange={set("showBoxes")} aria-label="Sınırlayıcı kutular" /></Row>
          <Row label="Hata maskeleri" hint="Hatanın tam şeklini yarı saydam olarak boyar."><Switch checked={settings.showMasks} onCheckedChange={set("showMasks")} aria-label="Hata maskeleri" /></Row>
          <Row label="Etiketler" hint="Hata türü, güven skoru ve model adını yazar."><Switch checked={settings.showLabels} onCheckedChange={set("showLabels")} aria-label="Etiketler" /></Row>
        </Section>

        <Section title="Canlı kamera" description="Kameradan modele gönderilen karelerin boyutu ve sıklığı.">
          <Row label="Gönderilen kare genişliği" hint="Daha küçük kareler daha hızlı işlenir. Model girişi zaten yukarıdaki boyuta indirildiği için 960 px çoğu durumda yeterlidir.">
            <div className="w-40">
              <Select ariaLabel="Kare genişliği" value={String(settings.cameraWidth)} onChange={(v) => updateSettings({ cameraWidth: Number(v) })}
                      options={[{ value: "640", label: "640 px" }, { value: "960", label: "960 px" }, { value: "1280", label: "1280 px" }]} />
            </div>
          </Row>
          <Row label="En yüksek analiz hızı" hint="Saniyede en fazla kaç kare analiz edileceği. Gerçek hız donanıma bağlıdır ve ekranda ölçülerek gösterilir.">
            <div className="w-40">
              <Select ariaLabel="En yüksek analiz hızı" value={String(settings.maxFps)} onChange={(v) => updateSettings({ maxFps: Number(v) })}
                      options={[{ value: "5", label: "5 kare/sn" }, { value: "10", label: "10 kare/sn" }, { value: "15", label: "15 kare/sn" }, { value: "30", label: "30 kare/sn" }, { value: "60", label: "Sınırsız (60)" }]} />
            </div>
          </Row>
        </Section>

        <Section title="Kayıt" description="Analiz Geçmişi ve Genel Bakış ekranları kaydedilen analizlerden beslenir.">
          <Row label="Görsel analizlerini otomatik kaydet" hint="Açıkken her yeni görsel analizi geçmişe eklenir. Kamera analizleri yalnızca “Sonucu Kaydet”e basınca kaydedilir.">
            <Switch checked={settings.autoSaveImages} onCheckedChange={set("autoSaveImages")} aria-label="Otomatik kaydet" />
          </Row>
        </Section>
      </div>
    </>
  );
}
