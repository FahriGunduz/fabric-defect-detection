import { HashRouter, Navigate, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { AppShell } from "@/components/layout/AppShell";
import { TooltipProvider } from "@/components/ui/radix";
import { AppProvider, useApp } from "@/lib/store";
import CameraPage from "@/pages/Camera";
import ComparePage from "@/pages/Compare";
import Dashboard from "@/pages/Dashboard";
import HistoryPage from "@/pages/History";
import ImagePage from "@/pages/ImagePage";
import ModelsPage from "@/pages/Models";
import SettingsPage from "@/pages/Settings";
import Statistics from "@/pages/Statistics";

function Shell() {
  const { settings } = useApp();
  return (
    <TooltipProvider delayDuration={250}>
      <AppShell>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/kamera" element={<CameraPage />} />
          <Route path="/gorsel" element={<ImagePage />} />
          <Route path="/karsilastirma" element={<ComparePage />} />
          <Route path="/gecmis" element={<HistoryPage />} />
          <Route path="/istatistikler" element={<Statistics />} />
          <Route path="/modeller" element={<ModelsPage />} />
          <Route path="/ayarlar" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
      <Toaster theme={settings.theme} position="bottom-right" richColors closeButton toastOptions={{ style: { fontFamily: "inherit" } }} />
    </TooltipProvider>
  );
}

export default function App() {
  return (
    <AppProvider>
      <HashRouter>
        <Shell />
      </HashRouter>
    </AppProvider>
  );
}
