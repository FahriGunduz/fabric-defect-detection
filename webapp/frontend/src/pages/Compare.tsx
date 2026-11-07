import { BarChart3, Image, Video } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { ImageAnalysis } from "@/components/ImageAnalysis";
import { LiveCamera } from "@/components/LiveCamera";
import { Button } from "@/components/ui/button";
import { PageHeader } from "@/components/ui/primitives";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/radix";

export default function ComparePage() {
  const [tab, setTab] = useState("image");
  return (
    <>
      <PageHeader
        title="YOLO11 / YOLO26 Karşılaştırma"
        description="Aynı görüntü iki modele de verilir ve sonuçlar yan yana gösterilir. Çözünürlük, ön işleme, güven eşiği ve IoU iki model için birebir aynıdır."
        actions={
          <>
            <Tabs value={tab} onValueChange={setTab}>
              <TabsList>
                <TabsTrigger value="image"><Image />Görsel üzerinde</TabsTrigger>
                <TabsTrigger value="camera"><Video />Canlı kamera</TabsTrigger>
              </TabsList>
            </Tabs>
            <Button asChild variant="secondary"><Link to="/istatistikler"><BarChart3 />Test Performansı</Link></Button>
          </>
        }
      />
      {/* Only one is mounted at a time so the camera is released when leaving the live tab. */}
      {tab === "image" ? <ImageAnalysis forcedMode="compare" /> : <LiveCamera forcedMode="compare" />}
    </>
  );
}
