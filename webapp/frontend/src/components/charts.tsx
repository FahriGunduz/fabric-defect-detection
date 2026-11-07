import type { ReactNode } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/primitives";
import { cn } from "@/lib/utils";

export const COLOR = {
  m11: "hsl(var(--m11))",
  m26: "hsl(var(--m26))",
  primary: "hsl(var(--primary))",
  danger: "hsl(var(--danger))",
  success: "hsl(var(--success))",
  warning: "hsl(var(--warning))",
  muted: "hsl(var(--muted-foreground))",
  grid: "hsl(var(--border))",
};

export const axisProps = {
  tick: { fill: "hsl(var(--muted-foreground))", fontSize: 12 },
  tickLine: false,
  axisLine: { stroke: "hsl(var(--border))" },
} as const;

export const gridProps = { stroke: "hsl(var(--border))", strokeDasharray: "3 4", vertical: false } as const;

interface TipEntry { name?: string | number; value?: number | string; color?: string; dataKey?: string | number }

/** Recharts tooltip in the app's visual language. */
export function ChartTooltip({ active, payload, label, format }: {
  active?: boolean; payload?: TipEntry[]; label?: string | number; format?: (v: number, key: string) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-surface-2 px-3 py-2 text-xs shadow-xl">
      {label !== undefined && <p className="mb-1 font-medium text-foreground">{label}</p>}
      {payload.map((p) => (
        <p key={String(p.dataKey)} className="flex items-center justify-between gap-4 text-muted-foreground">
          <span className="flex items-center gap-1.5"><span className="size-2 rounded-sm" style={{ background: p.color }} />{p.name}</span>
          <span className="num font-medium text-foreground">{typeof p.value === "number" && format ? format(p.value, String(p.dataKey)) : p.value}</span>
        </p>
      ))}
    </div>
  );
}

export function ChartCard({ title, description, children, className, action, height = 260 }: {
  title: string; description?: string; children: ReactNode; className?: string; action?: ReactNode; height?: number;
}) {
  return (
    <Card className={cn("flex flex-col", className)}>
      <CardHeader>
        <div className="min-w-0">
          <CardTitle>{title}</CardTitle>
          {description && <CardDescription>{description}</CardDescription>}
        </div>
        {action}
      </CardHeader>
      <CardContent className="flex-1">
        <div style={{ height }}>{children}</div>
      </CardContent>
    </Card>
  );
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
      {items.map((i) => (
        <span key={i.label} className="flex items-center gap-1.5"><span className="size-2.5 rounded-sm" style={{ background: i.color }} />{i.label}</span>
      ))}
    </div>
  );
}
