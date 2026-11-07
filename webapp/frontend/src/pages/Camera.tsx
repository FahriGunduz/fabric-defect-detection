import { LiveCamera } from "@/components/LiveCamera";
import { PageHeader } from "@/components/ui/primitives";

export default function CameraPage() {
  return (
    <>
      <PageHeader
        title="Canlı Kamera Analizi"
        description="Kumaşı kameraya gösterin; seçili model her kareyi analiz edip hataları görüntü üzerinde işaretler. Model değiştirirken kamera kapanmaz."
      />
      <LiveCamera />
    </>
  );
}
