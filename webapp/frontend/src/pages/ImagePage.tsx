import { ImageAnalysis } from "@/components/ImageAnalysis";
import { PageHeader } from "@/components/ui/primitives";

export default function ImagePage() {
  return (
    <>
      <PageHeader
        title="Görsel Analizi"
        description="Bir kumaş görseli yükleyin. Üst çubuktan YOLO11, YOLO26 veya Karşılaştırma Modu seçildiğinde analiz gerçekten o modelle yeniden yapılır."
      />
      <ImageAnalysis />
    </>
  );
}
