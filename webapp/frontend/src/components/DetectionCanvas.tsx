import { useEffect, useRef, useState } from "react";
import type { Detection } from "@/lib/api";
import { cn, cssColor } from "@/lib/utils";

export interface OverlayLayer {
  detections: Detection[];
  /** CSS variable name of the layer colour (e.g. "m11"). */
  colorVar: string;
  modelLabel?: string;
}

export interface DrawOptions {
  image?: CanvasImageSource | null;
  width: number;
  height: number;
  layers: OverlayLayer[];
  truth?: [number, number][][] | null;
  showBoxes: boolean;
  showMasks: boolean;
  showLabels: boolean;
  /** CSS pixels per frame pixel, so labels keep a constant on-screen size. Omit for exports. */
  displayScale?: number;
}

function tracePolygon(ctx: CanvasRenderingContext2D, poly: [number, number][]) {
  ctx.beginPath();
  poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}

/** Draw an analysed frame with its detections. Coordinates are in frame pixels. */
export function drawFrame(ctx: CanvasRenderingContext2D, o: DrawOptions) {
  const { width: w, height: h } = o;
  ctx.clearRect(0, 0, w, h);
  if (o.image) ctx.drawImage(o.image, 0, 0, w, h);
  const unit = Math.max(w, h);
  // On screen: 2 px lines and 12.5 px labels regardless of the frame resolution. Exports: relative to the image.
  const lw = o.displayScale ? 2 / o.displayScale : Math.max(1.5, unit / 360);
  const fontSize = o.displayScale ? 12.5 / o.displayScale : Math.max(12, Math.round(unit / 40));
  ctx.lineJoin = "round";

  if (o.truth?.length) {
    const stroke = cssColor("truth");
    ctx.setLineDash([lw * 3, lw * 2]);
    for (const poly of o.truth) {
      if (poly.length < 3) continue;
      tracePolygon(ctx, poly);
      ctx.fillStyle = cssColor("truth", 0.16);
      ctx.fill("evenodd");
      ctx.lineWidth = lw;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  for (const layer of o.layers) {
    const solid = cssColor(layer.colorVar);
    for (const d of layer.detections) {
      if (o.showMasks && d.polygon.length >= 3) {
        tracePolygon(ctx, d.polygon);
        ctx.fillStyle = cssColor(layer.colorVar, 0.3);
        ctx.fill();
        ctx.lineWidth = lw * 0.8;
        ctx.strokeStyle = solid;
        ctx.stroke();
      }
      const [x1, y1, x2, y2] = d.box;
      if (o.showBoxes) {
        ctx.lineWidth = lw;
        ctx.strokeStyle = solid;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
      if (o.showLabels) {
        const text = `${d.label} ${d.confidence.toFixed(2).replace(".", ",")}${layer.modelLabel ? ` · ${layer.modelLabel}` : ""}`;
        ctx.font = `600 ${fontSize}px "Inter Variable", "Segoe UI", sans-serif`;
        const padX = fontSize * 0.45;
        const boxH = fontSize * 1.5;
        const boxW = Math.min(ctx.measureText(text).width + padX * 2, w);
        const tx = Math.max(0, Math.min(x1 - lw / 2, w - boxW));
        const ty = y1 - boxH >= 0 ? y1 - boxH : Math.min(y1, h - boxH);
        ctx.fillStyle = solid;
        ctx.fillRect(tx, ty, boxW, boxH);
        ctx.fillStyle = "#06101c";
        ctx.textBaseline = "middle";
        ctx.fillText(text, tx + padX, ty + boxH / 2 + 0.5);
      }
    }
  }
}

/** Render a frame + detections to a PNG blob (used for screenshots). */
export function renderToBlob(o: DrawOptions): Promise<Blob | null> {
  const canvas = document.createElement("canvas");
  canvas.width = o.width;
  canvas.height = o.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return Promise.resolve(null);
  drawFrame(ctx, o);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
}

export function DetectionCanvas({ className, ...o }: DrawOptions & { className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [, setTick] = useState(0);

  // Redraw when the element is resized so label size stays constant on screen.
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => setTick((t) => t + 1));
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !o.width || !o.height) return;
    if (canvas.width !== o.width) canvas.width = o.width;
    if (canvas.height !== o.height) canvas.height = o.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    // The canvas may be letterboxed (object-fit: contain), so use the smaller axis ratio.
    const scale = Math.min(canvas.clientWidth / o.width, canvas.clientHeight / o.height);
    drawFrame(ctx, { ...o, displayScale: scale > 0 ? scale : undefined });
  });

  return <canvas ref={ref} className={cn("block h-auto w-full", className)} />;
}
