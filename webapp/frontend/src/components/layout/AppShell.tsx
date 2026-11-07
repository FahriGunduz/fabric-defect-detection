import {
  BarChart3, Cpu, GitCompareArrows, History, Image, LayoutDashboard, Menu, Moon, PanelLeftClose, PanelLeftOpen,
  Settings, Sun, TriangleAlert, Video, X,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Tip } from "@/components/ui/radix";
import { useApp } from "@/lib/store";
import { cn } from "@/lib/utils";
import { ModelSwitcher } from "./ModelSwitcher";

const NAV = [
  { to: "/", label: "Genel Bakış", icon: LayoutDashboard, end: true },
  { to: "/kamera", label: "Canlı Kamera Analizi", icon: Video },
  { to: "/gorsel", label: "Görsel Analizi", icon: Image },
  { to: "/karsilastirma", label: "YOLO11 / YOLO26 Karşılaştırma", icon: GitCompareArrows },
  { to: "/gecmis", label: "Analiz Geçmişi", icon: History },
  { to: "/istatistikler", label: "İstatistikler", icon: BarChart3 },
  { to: "/modeller", label: "Model Bilgileri", icon: Cpu },
  { to: "/ayarlar", label: "Ayarlar", icon: Settings },
];

function Logo({ collapsed }: { collapsed: boolean }) {
  return (
    <div className="flex h-14 items-center gap-2.5 px-4">
      <div className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-primary/30 bg-primary/10">
        <svg viewBox="0 0 24 24" className="size-[18px] text-primary" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
          <path d="M4 8h16M4 12h16M4 16h16M8 4v16M12 4v16M16 4v16" />
        </svg>
      </div>
      {!collapsed && (
        <div className="min-w-0 leading-tight">
          <p className="text-[15px] font-semibold tracking-tight">FABRIC AI</p>
          <p className="truncate text-[11px] text-muted-foreground">Kumaş kalite kontrol</p>
        </div>
      )}
    </div>
  );
}

function NavItems({ collapsed, onNavigate }: { collapsed: boolean; onNavigate?: () => void }) {
  return (
    <nav className="flex flex-1 flex-col gap-0.5 px-2.5 py-2" aria-label="Ana menü">
      {NAV.map((item) => {
        const link = (
          <NavLink
            key={item.to}
            to={item.to}
            end={item.end}
            onClick={onNavigate}
            className={({ isActive }) =>
              cn(
                "group relative flex h-9 items-center gap-3 rounded-md px-2.5 text-[13px] font-medium transition-colors",
                isActive ? "bg-accent text-foreground" : "text-muted-foreground hover:bg-accent/60 hover:text-foreground",
                collapsed && "justify-center px-0",
              )
            }
          >
            {({ isActive }) => (
              <>
                {isActive && <span className="absolute -left-2.5 h-5 w-[3px] rounded-r-full bg-primary" />}
                <item.icon className={cn("size-[17px] shrink-0", isActive && "text-primary")} />
                {!collapsed && <span className="truncate">{item.label}</span>}
              </>
            )}
          </NavLink>
        );
        return collapsed ? <Tip key={item.to} content={item.label} side="right">{link}</Tip> : link;
      })}
    </nav>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const { settings, updateSettings, system, backendDown } = useApp();
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const collapsed = settings.sidebarCollapsed;
  const comparePage = location.pathname.startsWith("/karsilastirma");

  useEffect(() => setMobileOpen(false), [location.pathname]);

  return (
    <div className="flex min-h-screen">
      {/* Desktop sidebar */}
      <aside
        className={cn(
          "sticky top-0 hidden h-screen shrink-0 flex-col border-r border-border bg-surface/60 transition-[width] duration-200 lg:flex",
          collapsed ? "w-[60px]" : "w-[276px]",
        )}
      >
        <Logo collapsed={collapsed} />
        <NavItems collapsed={collapsed} />
        <div className="border-t border-border p-2.5">
          {!collapsed && system && (
            <div className="mb-2 rounded-md border border-border bg-surface-2 px-2.5 py-2">
              <p className="text-[11px] uppercase tracking-wide text-muted-foreground">Çalışma cihazı</p>
              <p className="mt-0.5 truncate text-xs font-medium" title={system.device_label}>{system.device_label}</p>
            </div>
          )}
          <Tip content={collapsed ? "Menüyü genişlet" : "Menüyü daralt"} side="right">
            <Button variant="ghost" size="sm" className={cn("w-full", !collapsed && "justify-start")} onClick={() => updateSettings({ sidebarCollapsed: !collapsed })}>
              {collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
              {!collapsed && "Menüyü daralt"}
            </Button>
          </Tip>
        </div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
          <aside className="absolute left-0 top-0 flex h-full w-[264px] flex-col border-r border-border bg-surface animate-in slide-in-from-left">
            <div className="flex items-center justify-between pr-2">
              <Logo collapsed={false} />
              <Button variant="ghost" size="icon" onClick={() => setMobileOpen(false)} aria-label="Menüyü kapat"><X /></Button>
            </div>
            <NavItems collapsed={false} onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex min-h-14 flex-wrap items-center gap-3 border-b border-border bg-background/85 px-4 py-2 backdrop-blur-md sm:px-6">
          <Button variant="ghost" size="icon" className="lg:hidden" onClick={() => setMobileOpen(true)} aria-label="Menüyü aç"><Menu /></Button>
          <div className="order-last flex w-full items-center gap-2.5 overflow-x-auto sm:order-none sm:w-auto">
            <span className="hidden text-xs font-medium uppercase tracking-wide text-muted-foreground sm:inline">Model</span>
            <ModelSwitcher locked={comparePage ? "compare" : undefined} />
          </div>
          <div className="ml-auto flex items-center gap-2">
            {system && (
              <span className="hidden items-center gap-1.5 rounded-full border border-border bg-surface-2 px-2.5 py-1 text-xs text-muted-foreground md:inline-flex">
                <span className={cn("size-1.5 rounded-full", system.cuda ? "bg-success" : "bg-warning")} />
                {system.cuda ? "GPU" : "CPU"} · {system.device_label.replace("NVIDIA GeForce ", "")}
              </span>
            )}
            <Tip content={settings.theme === "dark" ? "Açık temaya geç" : "Koyu temaya geç"} side="bottom">
              <Button variant="ghost" size="icon" aria-label="Temayı değiştir" onClick={() => updateSettings({ theme: settings.theme === "dark" ? "light" : "dark" })}>
                {settings.theme === "dark" ? <Sun /> : <Moon />}
              </Button>
            </Tip>
          </div>
        </header>

        {backendDown && (
          <div className="flex items-center gap-2 border-b border-danger/30 bg-danger/10 px-6 py-2 text-[13px] text-danger">
            <TriangleAlert className="size-4 shrink-0" />
            Sunucuya ulaşılamıyor. <b>fabric_ai_baslat.bat</b> dosyasını çalıştırın; bağlantı kurulunca bu uyarı kendiliğinden kaybolur.
          </div>
        )}

        <main key={location.pathname} className="mx-auto w-full max-w-[1500px] flex-1 animate-fade-up px-4 py-6 sm:px-6">
          {children}
        </main>
      </div>
    </div>
  );
}
