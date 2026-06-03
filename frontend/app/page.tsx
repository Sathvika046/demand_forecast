"use client";

import { useState, useRef, useEffect } from "react";
import {
  Upload, TrendingUp, BarChart3, Brain, Zap,
  AlertCircle, CheckCircle, Activity, RefreshCw, ChefHat,
  Sun, Database, Cpu, Target, RotateCcw, ArrowUpRight,
  AlertTriangle, Trophy, GitCompare, FlaskConical,
} from "lucide-react";
import {
  AreaChart, Area, LineChart, Line, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, ReferenceLine, ScatterChart, Scatter,
} from "recharts";

if (!process.env.NEXT_PUBLIC_API_URL) {
  console.warn("NEXT_PUBLIC_API_URL is not set. Falling back to http://localhost:8000");
}
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// ── Types ────────────────────────────────────────────────────────────────────
interface ForecastPoint { ds: string; yhat: number; yhat_lower: number; yhat_upper: number; day_name: string; is_weekend: boolean; }
interface Metrics { MAE: number; RMSE: number; MAPE: number; R2: number; }
interface TrainingInfo { days_trained: number; date_range: string; avg_daily_orders: number; max_daily_orders: number; weekend_lift_pct: number; peak_day: string; peak_month: string; }
interface EDAPoint { ds?: string; orders?: number; day?: string; month_name?: string; avg_orders?: number; }
interface ForecastInsights { total_predicted_orders: number; avg_daily_orders: number; peak_day: { date: string; orders: number }; lowest_day: { date: string; orders: number }; forecast_growth_pct: number; confidence_interval: string; }
interface ModelComparison { [model: string]: { MAE: number | null; RMSE: number | null; MAPE: number | null; R2: number | null; error?: string; }; }
interface CVFold { fold: number; cutoff: string; MAE: number; RMSE: number; MAPE: number; R2: number; }
interface CVResults { folds: CVFold[]; avg_MAE: number | null; avg_RMSE: number | null; avg_MAPE: number | null; error?: string; }
interface Components { trend?: number; weekly_strength?: number; yearly_strength?: number; monthly_strength?: number; }
interface MLReport { metrics: Metrics; model_comparison: ModelComparison; best_model: string; cv_results: CVResults; residuals: { ds: string; residual: number }[]; components: Components; training_info: TrainingInfo; }

// ── Sub-components ───────────────────────────────────────────────────────────
function MetricRow({ label, value, unit, color }: { label: string; value: string | number; unit?: string; color: string; }) {
  const c: Record<string, string> = { cyan: "text-cyan-400", yellow: "text-yellow-400", orange: "text-orange-400", green: "text-emerald-400", blue: "text-blue-400", purple: "text-purple-400", red: "text-red-400" };
  return (
    <div className="flex items-center justify-between px-4 py-3.5 bg-[#0f1923] rounded-xl border border-white/5 hover:border-white/10 transition">
      <span className={`text-sm font-bold tracking-wide ${c[color]}`}>{label}</span>
      <span className="text-xl font-black text-white tabular-nums">{value}{unit && <span className="text-sm text-gray-500 ml-1">{unit}</span>}</span>
    </div>
  );
}

type TooltipProps = { active?: boolean; payload?: unknown[]; label?: string };
function ChartTip({ active, payload, label }: TooltipProps) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-[#0d1b2a] border border-white/10 rounded-xl p-3 shadow-2xl text-sm">
      <p className="text-gray-400 mb-1.5 font-medium">{label}</p>
      {(payload as any[]).map((p: any) => (
        <div key={p.name} className="flex justify-between gap-6">
          <span style={{ color: p.color }} className="text-xs">{p.name}</span>
          <span className="font-bold text-white text-xs">{typeof p.value === "number" ? p.value.toFixed(1) : p.value}</span>
        </div>
      ))}
    </div>
  );
}

function SectionHeader({ icon, title, subtitle, iconColor = "text-emerald-400", iconBg = "bg-emerald-400/15" }: { icon: React.ReactNode; title: string; subtitle?: string; iconColor?: string; iconBg?: string; }) {
  return (
    <div className="flex items-center gap-3 mb-5">
      <div className={`p-2 rounded-xl ${iconBg} ${iconColor}`}>{icon}</div>
      <div>
        <h2 className="text-base font-bold text-white">{title}</h2>
        {subtitle && <p className="text-xs text-gray-500 mt-0.5">{subtitle}</p>}
      </div>
    </div>
  );
}

// ── Main Page ────────────────────────────────────────────────────────────────
export default function Page() {
  const [sessionStarted, setSessionStarted] = useState(false);
  const [status, setStatus]           = useState<"idle"|"loading"|"ready"|"error">("idle");
  const [toast, setToast]             = useState<{ msg: string; type: "ok"|"err" } | null>(null);
  const [metrics, setMetrics]         = useState<Metrics | null>(null);
  const [trainInfo, setTrainInfo]     = useState<TrainingInfo | null>(null);
  const [forecast, setForecast]       = useState<ForecastPoint[]>([]);
  const [insights, setInsights]       = useState<ForecastInsights | null>(null);
  const [edaDaily, setEdaDaily]       = useState<EDAPoint[]>([]);
  const [edaDow, setEdaDow]           = useState<EDAPoint[]>([]);
  const [edaMonthly, setEdaMonthly]   = useState<EDAPoint[]>([]);
  const [mlReport, setMlReport]       = useState<MLReport | null>(null);
  const [forecastDays, setForecastDays] = useState(30);
  const [activeTab, setActiveTab]     = useState<"overview"|"models"|"cv"|"residuals"|"forecast"|"eda">("overview");
  const [dragOver, setDragOver]       = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const showToast = (msg: string, type: "ok"|"err") => { setToast({ msg, type }); setTimeout(() => setToast(null), 4000); };

  const loadForecast = async (days: number) => {
    const r = await fetch(`${API}/api/forecast?days=${days}`); const d = await r.json();
    if (d.success) { setForecast(d.forecast); setInsights(d.insights); }
  };
  const loadEDA = async () => {
    const r = await fetch(`${API}/api/eda`); const d = await r.json();
    if (d.success) { setEdaDaily(d.daily_trend); setEdaDow(d.by_day_of_week); setEdaMonthly(d.by_month); }
  };
  const loadMLReport = async () => {
    try { const r = await fetch(`${API}/api/ml-report`); const d = await r.json(); if (d.success) setMlReport(d); }
    catch {}
  };

  const finishLoad = (m: Metrics, ti: TrainingInfo) => {
    setMetrics(m); setTrainInfo(ti); setStatus("ready"); setSessionStarted(true);
    loadForecast(forecastDays); loadEDA(); loadMLReport();
  };

  const processUploadResponse = (d: any) => {
    const info: TrainingInfo = {
      days_trained:     d.data.days_loaded,
      date_range:       d.data.date_range,
      avg_daily_orders: d.data.demand_summary?.avg_daily_orders ?? 0,
      max_daily_orders: d.data.demand_summary?.max_daily_orders ?? 0,
      weekend_lift_pct: d.data.demand_summary?.weekend_lift_pct ?? 0,
      peak_day:         d.data.demand_summary?.peak_day ?? "—",
      peak_month:       d.data.demand_summary?.peak_month ?? "—",
    };
    finishLoad(d.data.metrics, info);
  };

  const handleFile = async (file: File) => {
    setStatus("loading");
    const form = new FormData(); form.append("file", file);
    try {
      const r = await fetch(`${API}/api/upload`, { method: "POST", body: form });
      const d = await r.json();
      if (d.success) { processUploadResponse(d); showToast("CSV uploaded & model trained! ✅", "ok"); }
      else { setStatus("error"); showToast(d.detail || "Upload failed", "err"); }
    } catch { setStatus("error"); showToast("Connection error – is backend running?", "err"); }
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => { const file = e.target.files?.[0]; if (file) handleFile(file); e.target.value = ""; };
  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file?.name.endsWith(".csv")) handleFile(file); else showToast("Please drop a .csv file", "err");
  };
  const handleSimulate = async () => {
    setStatus("loading");
    try {
      const r = await fetch(`${API}/api/simulate`, { method: "POST" }); const d = await r.json();
      if (d.success) { processUploadResponse(d); showToast("Simulated data loaded & model trained! 🎉", "ok"); }
      else { setStatus("error"); showToast(d.detail || "Simulation failed", "err"); }
    } catch { setStatus("error"); showToast("Connection error – is backend running?", "err"); }
  };
  const handleReset = () => {
    setSessionStarted(false); setStatus("idle"); setMetrics(null); setTrainInfo(null);
    setForecast([]); setInsights(null); setEdaDaily([]); setEdaDow([]); setEdaMonthly([]);
    setMlReport(null); setActiveTab("overview");
  };
  const handleForecastDaysChange = (days: number) => { setForecastDays(days); if (status === "ready") loadForecast(days); };

  const demandDips = forecast.length > 0 ? (() => {
    const dips: { date: string; drop: number }[] = [];
    for (let i = 1; i < forecast.length; i++) {
      const prev = forecast[i - 1].yhat, curr = forecast[i].yhat;
      const drop = ((prev - curr) / prev) * 100;
      if (drop > 8) dips.push({ date: forecast[i].ds, drop: Math.round(drop * 10) / 10 });
    }
    return dips.slice(0, 3);
  })() : [];

  const fcChartData = forecast.map(p => ({ date: p.ds.slice(5), orders: p.yhat, lower: p.yhat_lower, upper: p.yhat_upper }));

  // Model comparison table data
  const modelRows = mlReport?.model_comparison
    ? Object.entries(mlReport.model_comparison).map(([name, m]) => ({
        name, ...m,
        isBest: name === mlReport.best_model,
      }))
    : [];

  const statusColor = status === "ready" ? "#14b8a6" : status === "loading" ? "#f59e0b" : status === "error" ? "#f87171" : "#64748b";
  const statusLabel = status === "ready" ? "Model Ready" : status === "loading" ? "Training…" : status === "error" ? "Error" : "No Model";

  const tabs = [
    { id: "overview",  label: "Overview",        icon: <Activity size={14}/> },
    { id: "models",    label: "Model Comparison", icon: <GitCompare size={14}/> },
    { id: "cv",        label: "Cross-Validation", icon: <FlaskConical size={14}/> },
    { id: "residuals", label: "Residuals",        icon: <BarChart3 size={14}/> },
    { id: "forecast",  label: "Forecast",         icon: <TrendingUp size={14}/> },
    { id: "eda",       label: "Analysis",         icon: <Brain size={14}/> },
  ];

  return (
    <div className="min-h-screen flex flex-col" style={{ background: "#0a1628", fontFamily: "'DM Sans', sans-serif" }}>
      <style suppressHydrationWarning>{`
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800;900&family=DM+Mono:wght@400;500&display=swap');
        * { box-sizing: border-box; }
        .teal-glow { box-shadow: 0 0 30px rgba(20,184,166,0.15); }
        .card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07); border-radius: 16px; }
        .gen-btn { background: linear-gradient(135deg,#14b8a6,#3b82f6); }
        .gen-btn:hover { background: linear-gradient(135deg,#0d9488,#2563eb); }
        .drop-zone-dark { border: 2px dashed rgba(255,255,255,0.12); border-radius: 16px; transition: all 0.2s; }
        .drop-zone-dark:hover, .drop-zone-dark.over { border-color:#14b8a6; background:rgba(20,184,166,0.05); }
        input[type=file] { display:none; }
        @keyframes spin   { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }
        @keyframes fadein { from{opacity:0;transform:translateY(6px)} to{opacity:1;transform:translateY(0)} }
        .best-row { background: rgba(20,184,166,0.08) !important; border: 1px solid rgba(20,184,166,0.25) !important; }
      `}</style>

      {/* HEADER */}
      <header style={{ borderBottom: "1px solid rgba(255,255,255,0.06)", background: "rgba(10,22,40,0.95)" }} className="sticky top-0 z-30 backdrop-blur">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl flex items-center justify-center" style={{ background: "linear-gradient(135deg,#14b8a6,#3b82f6)" }}>
              <ChefHat size={20} className="text-white" />
            </div>
            <div>
              <h1 className="font-black text-white text-lg tracking-tight">DemandPulse</h1>
              <p className="text-xs" style={{ color: "#14b8a6" }}>AI-Powered Food Demand Intelligence</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            {sessionStarted && (
              <button onClick={handleReset} className="flex items-center gap-1.5 text-xs text-gray-400 hover:text-white px-3 py-2 rounded-lg transition" style={{ background: "rgba(255,255,255,0.05)" }}>
                <RotateCcw size={12}/> Reset
              </button>
            )}
            <div className="flex items-center gap-2 px-4 py-2 rounded-full text-sm font-semibold" style={{ background: "rgba(255,255,255,0.05)", color: statusColor }}>
              <span style={{ width: 8, height: 8, borderRadius: "50%", background: statusColor, display: "inline-block", animation: status === "loading" ? "spin 1s linear infinite" : "none" }}/>
              {statusLabel}
            </div>
          </div>
        </div>
      </header>

      {/* TOAST */}
      {toast && (
        <div className={`fixed top-20 right-5 z-50 flex items-center gap-2 px-4 py-3 rounded-xl shadow-2xl text-sm font-semibold ${toast.type === "ok" ? "bg-emerald-600 text-white" : "bg-red-600 text-white"}`}
          style={{ animation: "fadein 0.2s ease" }}>
          {toast.type === "ok" ? <CheckCircle size={15}/> : <AlertCircle size={15}/>} {toast.msg}
        </div>
      )}
      <input ref={fileRef} type="file" accept=".csv" onChange={handleUpload}/>

      <main className="flex-1 w-full">

        {/* ═══ LANDING ═══ */}
        {!sessionStarted && (
          <div style={{ display: "flex", alignItems: "center", justifyContent: "center", minHeight: "calc(100vh - 72px)", padding: "24px", overflowY: "auto" }}>
            <div style={{ width: "100%", maxWidth: 700, background: "#0c1220", border: "0.5px solid #1a2235", borderRadius: 18, overflow: "hidden", boxShadow: "0 24px 60px rgba(0,0,0,0.4)" }}>
              <div style={{ padding: "40px 40px 32px", textAlign: "center", borderBottom: "0.5px solid #1a2235" }}>
                <div style={{ width: 76, height: 76, borderRadius: 20, background: "linear-gradient(135deg,#14b8a6,#3b82f6)", display: "flex", alignItems: "center", justifyContent: "center", margin: "0 auto 18px" }} className="teal-glow">
                  <Brain size={34} className="text-white"/>
                </div>
                <h1 style={{ fontSize: 28, fontWeight: 700, color: "#e2e8f0", marginBottom: 10, lineHeight: 1.25 }}>AI Food Demand Forecasting</h1>
                <p style={{ fontSize: 13, color: "#64748b", lineHeight: 1.7, maxWidth: 480, margin: "0 auto 24px" }}>
                  Upload your restaurant order history. We'll train and compare Prophet, XGBoost, and Linear Regression — then forecast demand with the best model.
                </p>
                <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
                  {[
                    { icon: <GitCompare size={15}/>, label: "Model Comparison",      color: "#14b8a6", bg: "rgba(20,184,166,0.1)" },
                    { icon: <FlaskConical size={15}/>, label: "Cross-Validation",    color: "#3b82f6", bg: "rgba(59,130,246,0.1)" },
                    { icon: <Target size={15}/>,       label: "Accuracy Metrics",    color: "#f59e0b", bg: "rgba(245,158,11,0.1)" },
                  ].map(f => (
                    <div key={f.label} style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 7, padding: "14px 18px", borderRadius: 12, background: f.bg, border: `0.5px solid ${f.color}33`, minWidth: 120 }}>
                      <span style={{ color: f.color }}>{f.icon}</span>
                      <span style={{ fontSize: 11, color: f.color, fontWeight: 500, textAlign: "center", lineHeight: 1.4 }}>{f.label}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div style={{ padding: "24px 32px 0" }}>
                <button className="gen-btn w-full py-4 rounded-2xl font-black text-white text-base flex items-center justify-center gap-2 transition disabled:opacity-50" onClick={handleSimulate} disabled={status === "loading"}>
                  {status === "loading" ? <><RefreshCw size={16} style={{ animation: "spin 1s linear infinite" }}/> Training models…</> : <><Zap size={16}/> Run ML Pipeline on Sample Data</>}
                </button>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 14, padding: "20px 32px" }}>
                <div style={{ flex: 1, height: "0.5px", background: "#1a2235" }}/>
                <span style={{ fontSize: 11, color: "#2a3550", whiteSpace: "nowrap" }}>or upload your own data</span>
                <div style={{ flex: 1, height: "0.5px", background: "#1a2235" }}/>
              </div>
              <div style={{ display: "flex", gap: 14, padding: "0 32px 32px", alignItems: "stretch" }}>
                <div className={`drop-zone-dark${dragOver ? " over" : ""}`}
                  onDragOver={e => { e.preventDefault(); setDragOver(true); }}
                  onDragLeave={() => setDragOver(false)} onDrop={handleDrop}
                  onClick={() => fileRef.current?.click()}
                  style={{ flex: 1, padding: "28px 16px", textAlign: "center", cursor: "pointer", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 8 }}>
                  <div style={{ width: 40, height: 40, borderRadius: 10, background: "rgba(20,184,166,0.15)", display: "flex", alignItems: "center", justifyContent: "center" }}>
                    <Upload size={18} style={{ color: "#14b8a6" }}/>
                  </div>
                  <p style={{ fontSize: 13, fontWeight: 600, color: "#e2e8f0" }}>Drop <span style={{ color: "#14b8a6" }}>restaurant_orders.csv</span> here</p>
                  <p style={{ fontSize: 11, color: "#64748b" }}>date + orders columns required</p>
                  <button className="gen-btn px-5 py-2 rounded-xl font-bold text-white text-sm mt-2">Browse Files</button>
                </div>
                <div style={{ flex: 1, background: "#0a0f1e", border: "0.5px solid #1a2235", borderRadius: 10, padding: "18px 20px", display: "flex", flexDirection: "column", justifyContent: "center" }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 7, marginBottom: 12 }}>
                    <Database size={13} style={{ color: "#14b8a6" }}/>
                    <span style={{ fontSize: 10, fontWeight: 600, color: "#64748b", textTransform: "uppercase", letterSpacing: "0.06em" }}>CSV Format</span>
                  </div>
                  <pre style={{ fontSize: 12, fontFamily: "'DM Mono', monospace", color: "#14b8a6", lineHeight: 2, marginBottom: 14 }}>{`date,orders\n2023-01-01,95\n2023-01-02,112\n2023-01-03,88`}</pre>
                  <p style={{ fontSize: 11, color: "#64748b", lineHeight: 1.8 }}>
                    Accepted: <span style={{ color: "#94a3b8" }}>date, order_date, ds</span><br/>
                    Orders: <span style={{ color: "#94a3b8" }}>orders, demand, sales, y</span>
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* ═══ DASHBOARD ═══ */}
        {sessionStarted && status === "ready" && (
          <div className="max-w-7xl mx-auto px-6 py-8">

            {/* Info bar */}
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3 px-5 py-3 rounded-xl" style={{ background: "rgba(20,184,166,0.08)", border: "1px solid rgba(20,184,166,0.2)" }}>
              <div className="flex items-center gap-3 text-sm flex-wrap">
                <div className="flex items-center gap-2"><CheckCircle size={14} className="text-emerald-400"/><span className="text-white font-medium">Models trained</span></div>
                <span className="text-gray-500">·</span>
                <span className="text-gray-400">{trainInfo?.date_range} · {trainInfo?.days_trained} days</span>
                {mlReport?.best_model && (
                  <><span className="text-gray-500">·</span>
                  <span className="flex items-center gap-1" style={{ color: "#14b8a6" }}>
                    <Trophy size={13}/> Best: <strong>{mlReport.best_model}</strong>
                  </span></>
                )}
              </div>
              <div className="flex gap-2">
                <button onClick={() => fileRef.current?.click()} className="flex items-center gap-1.5 text-xs text-gray-300 px-3 py-2 rounded-lg transition" style={{ background: "rgba(255,255,255,0.07)" }}>
                  <Upload size={12}/> Upload New CSV
                </button>
                <button onClick={handleSimulate} className="flex items-center gap-1.5 text-xs px-3 py-2 rounded-lg font-semibold transition" style={{ background: "rgba(20,184,166,0.2)", color: "#14b8a6" }}>
                  <RefreshCw size={12}/> Re-run
                </button>
              </div>
            </div>

            {/* Tabs */}
            <div className="flex flex-wrap gap-1 p-1 rounded-xl mb-6 w-fit" style={{ background: "rgba(255,255,255,0.04)" }}>
              {tabs.map(t => (
                <button key={t.id} onClick={() => setActiveTab(t.id as any)}
                  className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold transition-all"
                  style={activeTab === t.id ? { background: "linear-gradient(135deg,#14b8a6,#3b82f6)", color: "white" } : { color: "#6b7280" }}>
                  {t.icon}{t.label}
                </button>
              ))}
            </div>

            {/* ══ OVERVIEW ══ */}
            {activeTab === "overview" && (
              <div className="grid lg:grid-cols-2 gap-6">
                {/* Best model highlight */}
                {mlReport?.best_model && (
                  <div className="lg:col-span-2 rounded-2xl p-5 flex flex-wrap items-center gap-6" style={{ background: "linear-gradient(135deg,rgba(20,184,166,0.12),rgba(59,130,246,0.08))", border: "1px solid rgba(20,184,166,0.3)" }}>
                    <div className="flex items-center gap-3">
                      <div className="w-12 h-12 rounded-2xl flex items-center justify-center" style={{ background: "rgba(20,184,166,0.2)" }}>
                        <Trophy size={22} style={{ color: "#14b8a6" }}/>
                      </div>
                      <div>
                        <p className="text-xs text-gray-400 uppercase tracking-wide">Best performing model</p>
                        <p className="text-2xl font-black text-white">{mlReport.best_model}</p>
                      </div>
                    </div>
                    {mlReport.model_comparison[mlReport.best_model] && (
                      <div className="flex gap-6 flex-wrap">
                        {[
                          { label: "MAE",  value: mlReport.model_comparison[mlReport.best_model].MAE,  color: "#14b8a6" },
                          { label: "RMSE", value: mlReport.model_comparison[mlReport.best_model].RMSE, color: "#3b82f6" },
                          { label: "MAPE", value: mlReport.model_comparison[mlReport.best_model].MAPE !== null ? `${mlReport.model_comparison[mlReport.best_model].MAPE}%` : "—", color: "#f59e0b" },
                          { label: "R²",   value: mlReport.model_comparison[mlReport.best_model].R2,   color: "#a78bfa" },
                        ].map(m => (
                          <div key={m.label}>
                            <p className="text-xs text-gray-500">{m.label}</p>
                            <p className="text-xl font-black" style={{ color: m.color, fontFamily: "'DM Mono', monospace" }}>{m.value ?? "—"}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Prophet full-data metrics */}
                <div className="card p-6">
                  <SectionHeader icon={<Target size={16}/>} title="Prophet (Full Data) Metrics" subtitle="Trained on 100% of data for forecasting"/>
                  <div className="flex flex-col gap-2.5">
                    <MetricRow label="MAE"  value={metrics?.MAE  ?? "—"} color="cyan"   unit="orders"/>
                    <MetricRow label="RMSE" value={metrics?.RMSE ?? "—"} color="yellow" unit="orders"/>
                    <MetricRow label="MAPE" value={metrics?.MAPE ?? "—"} color="orange" unit="%"/>
                    <MetricRow label="R²"   value={metrics?.R2   ?? "—"} color="green"/>
                    <div className={`flex items-center gap-3 px-4 py-3.5 rounded-xl border mt-1 ${(metrics?.R2 ?? 0) >= 0.8 ? "border-emerald-500/25" : "border-yellow-500/25"}`} style={{ background: "rgba(20,184,166,0.08)" }}>
                      <CheckCircle size={16} className="text-emerald-400 shrink-0"/>
                      <div>
                        <p className="text-sm font-bold text-emerald-400">Model Quality</p>
                        <p className="text-xs text-gray-500">Accuracy: {metrics?.R2 ? `${(metrics.R2 * 100).toFixed(1)}%` : "—"}{(metrics?.R2 ?? 0) >= 0.8 ? " · Excellent fit" : (metrics?.R2 ?? 0) >= 0.6 ? " · Good fit" : " · Needs more data"}</p>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Seasonality components */}
                <div className="card p-6">
                  <SectionHeader icon={<Activity size={16}/>} title="Extracted Seasonality Components" subtitle="Strength of each pattern Prophet learned"/>
                  {mlReport?.components ? (
                    <div className="flex flex-col gap-3">
                      {[
                        { label: "Average Trend",     value: mlReport.components.trend ?? 0,            unit: "orders/day", color: "#14b8a6", max: mlReport.components.trend ?? 100 },
                        { label: "Weekly Seasonality", value: mlReport.components.weekly_strength ?? 0, unit: "σ",          color: "#3b82f6", max: 50 },
                        { label: "Monthly Seasonality",value: mlReport.components.monthly_strength ?? 0,unit: "σ",          color: "#8b5cf6", max: 50 },
                        { label: "Yearly Seasonality", value: mlReport.components.yearly_strength ?? 0, unit: "σ",          color: "#f59e0b", max: 50 },
                      ].map(c => (
                        <div key={c.label}>
                          <div className="flex justify-between mb-1">
                            <span className="text-xs text-gray-400">{c.label}</span>
                            <span className="text-xs font-bold" style={{ color: c.color, fontFamily: "'DM Mono', monospace" }}>{c.value.toFixed(1)} {c.unit}</span>
                          </div>
                          <div className="h-2 rounded-full" style={{ background: "rgba(255,255,255,0.06)" }}>
                            <div className="h-2 rounded-full transition-all" style={{ background: c.color, width: `${Math.min(100, (Math.abs(c.value) / Math.max(Math.abs(c.max), 1)) * 100)}%` }}/>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : <p className="text-gray-500 text-sm">Loading components…</p>}
                </div>

                {/* 30-day snapshot */}
                {forecast.length > 0 && (
                  <div className="lg:col-span-2 card p-6">
                    <SectionHeader icon={<TrendingUp size={16}/>} title="30-Day Demand Snapshot" subtitle="Predicted orders with 95% confidence band"/>
                    <ResponsiveContainer width="100%" height={220}>
                      <AreaChart data={fcChartData.slice(0, 30)}>
                        <defs>
                          <linearGradient id="sg" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#14b8a6" stopOpacity={0.3}/>
                            <stop offset="95%" stopColor="#14b8a6" stopOpacity={0}/>
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                        <XAxis dataKey="date" tick={{ fill: "#4b5563", fontSize: 10 }} interval={4} axisLine={false} tickLine={false}/>
                        <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                        <Tooltip content={<ChartTip/>}/>
                        <Area type="monotone" dataKey="upper"  stroke="transparent" fill="#14b8a6" fillOpacity={0.08}/>
                        <Area type="monotone" dataKey="orders" name="Predicted Orders" stroke="#14b8a6" strokeWidth={2.5} fill="url(#sg)" dot={false}/>
                        <Area type="monotone" dataKey="lower"  stroke="transparent" fill="#0a1628" fillOpacity={1}/>
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            )}

            {/* ══ MODEL COMPARISON ══ */}
            {activeTab === "models" && (
              <div className="space-y-6">
                <SectionHeader icon={<GitCompare size={16}/>} title="Model Comparison" subtitle="80/20 train-test split · lower MAE/RMSE = better · higher R² = better" iconColor="text-blue-400" iconBg="bg-blue-400/15"/>

                {modelRows.length === 0 ? (
                  <p className="text-gray-500 text-sm">Model comparison data not available.</p>
                ) : (
                  <>
                    {/* Table */}
                    <div className="card overflow-hidden">
                      <table className="w-full text-sm">
                        <thead>
                          <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.07)" }}>
                            {["Model", "MAE ↓", "RMSE ↓", "MAPE ↓", "R² ↑", "Status"].map(h => (
                              <th key={h} className="px-5 py-3.5 text-left text-xs font-bold text-gray-500 uppercase tracking-wide">{h}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {modelRows.map((row, i) => (
                            <tr key={row.name} className={row.isBest ? "best-row" : ""} style={{ borderBottom: i < modelRows.length - 1 ? "1px solid rgba(255,255,255,0.05)" : "none" }}>
                              <td className="px-5 py-4">
                                <div className="flex items-center gap-2">
                                  {row.isBest && <Trophy size={13} style={{ color: "#14b8a6" }}/>}
                                  <span className={`font-bold ${row.isBest ? "text-white" : "text-gray-300"}`}>{row.name}</span>
                                  {row.isBest && <span className="text-xs px-2 py-0.5 rounded-full font-semibold" style={{ background: "rgba(20,184,166,0.2)", color: "#14b8a6" }}>Best</span>}
                                </div>
                              </td>
                              {["MAE", "RMSE", "MAPE", "R2"].map(k => (
                                <td key={k} className="px-5 py-4 font-mono text-sm">
                                  {row.error && (row as any)[k] === null
                                    ? <span className="text-red-400 text-xs">Error</span>
                                    : <span style={{ color: row.isBest ? "#14b8a6" : "#94a3b8" }}>{(row as any)[k] ?? "—"}{k === "MAPE" && (row as any)[k] !== null ? "%" : ""}</span>}
                                </td>
                              ))}
                              <td className="px-5 py-4">
                                {row.error ? <span className="text-xs text-red-400">{row.error}</span> : <span className="text-xs text-emerald-400">✓ OK</span>}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {/* Bar chart — RMSE */}
                    <div className="card p-6">
                      <SectionHeader icon={<BarChart3 size={16}/>} title="RMSE Comparison" subtitle="Lower is better"/>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={modelRows.filter(r => r.RMSE !== null).map(r => ({ name: r.name, RMSE: r.RMSE, fill: r.isBest ? "#14b8a6" : "#334155" }))}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                          <XAxis dataKey="name" tick={{ fill: "#4b5563", fontSize: 12 }} axisLine={false} tickLine={false}/>
                          <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                          <Tooltip content={<ChartTip/>}/>
                          <Bar dataKey="RMSE" name="RMSE" radius={[6, 6, 0, 0]} fill="#334155"
                            label={{ position: "top", fill: "#6b7280", fontSize: 11, fontFamily: "'DM Mono', monospace" }}/>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>

                    {/* R² comparison */}
                    <div className="card p-6">
                      <SectionHeader icon={<Activity size={16}/>} title="R² Score Comparison" subtitle="Higher is better (1.0 = perfect)"/>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={modelRows.filter(r => r.R2 !== null).map(r => ({ name: r.name, R2: r.R2 }))}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                          <XAxis dataKey="name" tick={{ fill: "#4b5563", fontSize: 12 }} axisLine={false} tickLine={false}/>
                          <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} domain={[0, 1]} axisLine={false} tickLine={false}/>
                          <Tooltip content={<ChartTip/>}/>
                          <ReferenceLine y={1} stroke="#14b8a6" strokeDasharray="4 4" label={{ value: "Perfect", fill: "#14b8a6", fontSize: 10 }}/>
                          <Bar dataKey="R2" name="R²" radius={[6, 6, 0, 0]} fill="#8b5cf6"
                            label={{ position: "top", fill: "#6b7280", fontSize: 11, fontFamily: "'DM Mono', monospace" }}/>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}
              </div>
            )}

            {/* ══ CROSS-VALIDATION ══ */}
            {activeTab === "cv" && (
              <div className="space-y-6">
                <SectionHeader icon={<FlaskConical size={16}/>} title="Prophet Time-Series Cross-Validation" subtitle="Multiple expanding-window folds — tests generalisation" iconColor="text-purple-400" iconBg="bg-purple-400/15"/>

                {mlReport?.cv_results?.error ? (
                  <div className="card p-6"><p className="text-red-400 text-sm">{mlReport.cv_results.error}</p></div>
                ) : (
                  <>
                    {/* CV summary KPIs */}
                    {mlReport?.cv_results && (
                      <div className="grid grid-cols-3 gap-4">
                        {[
                          { label: "Avg CV MAE",  value: mlReport.cv_results.avg_MAE,  color: "#14b8a6", unit: "orders" },
                          { label: "Avg CV RMSE", value: mlReport.cv_results.avg_RMSE, color: "#3b82f6", unit: "orders" },
                          { label: "Avg CV MAPE", value: mlReport.cv_results.avg_MAPE, color: "#f59e0b", unit: "%" },
                        ].map(m => (
                          <div key={m.label} className="card p-5">
                            <p className="text-xs text-gray-500 mb-2">{m.label}</p>
                            <p className="text-3xl font-black" style={{ color: m.color, fontFamily: "'DM Mono', monospace" }}>{m.value ?? "—"}</p>
                            <p className="text-xs text-gray-600 mt-1">{m.unit}</p>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Fold table */}
                    {mlReport?.cv_results?.folds && mlReport.cv_results.folds.length > 0 && (
                      <div className="card overflow-hidden">
                        <div className="px-5 py-4 border-b border-white/5">
                          <p className="text-sm font-bold text-white">Per-Fold Results</p>
                          <p className="text-xs text-gray-500 mt-0.5">{mlReport.cv_results.folds.length} folds</p>
                        </div>
                        <table className="w-full text-sm">
                          <thead>
                            <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.07)" }}>
                              {["Fold", "Cutoff Date", "MAE", "RMSE", "MAPE", "R²"].map(h => (
                                <th key={h} className="px-5 py-3 text-left text-xs font-bold text-gray-500 uppercase tracking-wide">{h}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {mlReport.cv_results.folds.map((fold, i) => (
                              <tr key={fold.fold} style={{ borderBottom: i < mlReport.cv_results.folds.length - 1 ? "1px solid rgba(255,255,255,0.05)" : "none" }}>
                                <td className="px-5 py-3.5 font-bold text-white">#{fold.fold}</td>
                                <td className="px-5 py-3.5 text-gray-400 font-mono text-xs">{fold.cutoff}</td>
                                <td className="px-5 py-3.5 font-mono text-cyan-400">{fold.MAE}</td>
                                <td className="px-5 py-3.5 font-mono text-yellow-400">{fold.RMSE}</td>
                                <td className="px-5 py-3.5 font-mono text-orange-400">{fold.MAPE}%</td>
                                <td className="px-5 py-3.5 font-mono text-emerald-400">{fold.R2}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    {/* CV RMSE per fold chart */}
                    {mlReport?.cv_results?.folds && mlReport.cv_results.folds.length > 0 && (
                      <div className="card p-6">
                        <SectionHeader icon={<BarChart3 size={16}/>} title="RMSE per CV Fold" subtitle="Consistent low RMSE across folds = reliable model"/>
                        <ResponsiveContainer width="100%" height={220}>
                          <BarChart data={mlReport.cv_results.folds.map(f => ({ fold: `Fold ${f.fold}`, RMSE: f.RMSE, MAPE: f.MAPE }))}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                            <XAxis dataKey="fold" tick={{ fill: "#4b5563", fontSize: 11 }} axisLine={false} tickLine={false}/>
                            <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                            <Tooltip content={<ChartTip/>}/>
                            <Legend wrapperStyle={{ color: "#6b7280", fontSize: 11 }}/>
                            <Bar dataKey="RMSE" name="RMSE" fill="#3b82f6" radius={[4, 4, 0, 0]}/>
                            <Bar dataKey="MAPE" name="MAPE%" fill="#8b5cf6" radius={[4, 4, 0, 0]}/>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {/* ══ RESIDUALS ══ */}
            {activeTab === "residuals" && (
              <div className="space-y-6">
                <SectionHeader icon={<BarChart3 size={16}/>} title="Residual Analysis" subtitle="Prediction error over time — ideally centered around zero" iconColor="text-orange-400" iconBg="bg-orange-400/15"/>

                {mlReport?.residuals && mlReport.residuals.length > 0 ? (
                  <>
                    {/* Residual stats */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                      {(() => {
                        const vals = mlReport.residuals.map(r => r.residual);
                        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
                        const std  = Math.sqrt(vals.map(v => (v - mean) ** 2).reduce((a, b) => a + b, 0) / vals.length);
                        const pos  = vals.filter(v => v > 0).length;
                        const neg  = vals.filter(v => v < 0).length;
                        return [
                          { label: "Mean Error",    value: mean.toFixed(2),  color: Math.abs(mean) < 5 ? "#14b8a6" : "#f87171" },
                          { label: "Std Deviation", value: std.toFixed(2),   color: "#3b82f6" },
                          { label: "Over-predicted",value: `${neg} days`,    color: "#f59e0b" },
                          { label: "Under-predicted",value:`${pos} days`,    color: "#8b5cf6" },
                        ];
                      })().map(s => (
                        <div key={s.label} className="card p-5">
                          <p className="text-xs text-gray-500 mb-2">{s.label}</p>
                          <p className="text-2xl font-black" style={{ color: s.color, fontFamily: "'DM Mono', monospace" }}>{s.value}</p>
                        </div>
                      ))}
                    </div>

                    {/* Residuals over time */}
                    <div className="card p-6">
                      <SectionHeader icon={<Activity size={16}/>} title="Residuals Over Time" subtitle="Error = actual − predicted · close to 0 is good"/>
                      <ResponsiveContainer width="100%" height={260}>
                        <AreaChart data={mlReport.residuals}>
                          <defs>
                            <linearGradient id="rg" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%"  stopColor="#f59e0b" stopOpacity={0.2}/>
                              <stop offset="95%" stopColor="#f59e0b" stopOpacity={0}/>
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                          <XAxis dataKey="ds" tick={{ fill: "#4b5563", fontSize: 9 }} interval={Math.floor(mlReport.residuals.length / 10)} axisLine={false} tickLine={false}/>
                          <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                          <Tooltip content={<ChartTip/>}/>
                          <ReferenceLine y={0} stroke="#14b8a6" strokeDasharray="4 4"/>
                          <Area type="monotone" dataKey="residual" name="Residual" stroke="#f59e0b" strokeWidth={1.5} fill="url(#rg)" dot={false}/>
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>

                    {/* Residual distribution histogram */}
                    <div className="card p-6">
                      <SectionHeader icon={<BarChart3 size={16}/>} title="Residual Distribution" subtitle="Should look like a bell curve centered at 0"/>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={(() => {
                          const vals = mlReport.residuals.map(r => r.residual);
                          const min = Math.floor(Math.min(...vals) / 10) * 10;
                          const max = Math.ceil(Math.max(...vals) / 10) * 10;
                          const buckets = 20;
                          const step = (max - min) / buckets;
                          return Array.from({ length: buckets }, (_, i) => {
                            const lo = min + i * step, hi = lo + step;
                            return { range: `${Math.round(lo)}`, count: vals.filter(v => v >= lo && v < hi).length };
                          });
                        })()}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                          <XAxis dataKey="range" tick={{ fill: "#4b5563", fontSize: 9 }} axisLine={false} tickLine={false}/>
                          <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                          <Tooltip content={<ChartTip/>}/>
                          <Bar dataKey="count" name="Frequency" fill="#8b5cf6" radius={[3, 3, 0, 0]}/>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                ) : <p className="text-gray-500 text-sm">Residual data not available.</p>}
              </div>
            )}

            {/* ══ FORECAST ══ */}
            {activeTab === "forecast" && (
              <div className="space-y-5">
                <div className="flex flex-wrap items-center gap-2 px-4 py-3 rounded-xl" style={{ background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)" }}>
                  <span className="text-xs text-gray-500 font-semibold uppercase tracking-wide mr-1">Horizon:</span>
                  {[7, 14, 30, 60, 90].map(d => (
                    <button key={d} onClick={() => handleForecastDaysChange(d)}
                      className="px-4 py-1.5 rounded-lg text-sm font-bold transition"
                      style={forecastDays === d ? { background: "linear-gradient(135deg,#14b8a6,#3b82f6)", color: "white" } : { background: "rgba(255,255,255,0.05)", color: "#6b7280" }}>
                      {d}d
                    </button>
                  ))}
                </div>

                {insights && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {[
                      { label: "Total Predicted", val: insights.total_predicted_orders, sub: `over ${forecastDays} days`, border: "#14b8a6", bg: "rgba(20,184,166,0.08)" },
                      { label: "Avg Daily",        val: insights.avg_daily_orders,        sub: "orders/day",              border: "#3b82f6", bg: "rgba(59,130,246,0.08)" },
                      { label: "Peak Demand",      val: insights.peak_day.orders,         sub: insights.peak_day.date,    border: "#8b5cf6", bg: "rgba(139,92,246,0.08)" },
                      { label: "Trend",            val: `${insights.forecast_growth_pct > 0 ? "+" : ""}${insights.forecast_growth_pct}%`, sub: "week-over-week",
                        border: insights.forecast_growth_pct >= 0 ? "#14b8a6" : "#ef4444",
                        bg:     insights.forecast_growth_pct >= 0 ? "rgba(20,184,166,0.08)" : "rgba(239,68,68,0.08)" },
                    ].map(c => (
                      <div key={c.label} className="rounded-2xl p-5" style={{ background: c.bg, border: `1px solid ${c.border}33` }}>
                        <p className="text-xs text-gray-500 mb-1">{c.label}</p>
                        <p className="text-2xl font-black text-white">{c.val}</p>
                        <p className="text-xs text-gray-500 mt-0.5">{c.sub}</p>
                      </div>
                    ))}
                  </div>
                )}

                <div className="card p-6">
                  <SectionHeader icon={<TrendingUp size={16}/>} title={`${forecastDays}-Day Demand Forecast`} subtitle="Prophet model · 95% confidence interval"/>
                  <ResponsiveContainer width="100%" height={300}>
                    <AreaChart data={fcChartData}>
                      <defs>
                        <linearGradient id="fg" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%"  stopColor="#14b8a6" stopOpacity={0.3}/>
                          <stop offset="95%" stopColor="#14b8a6" stopOpacity={0}/>
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                      <XAxis dataKey="date" tick={{ fill: "#4b5563", fontSize: 10 }} interval={Math.floor(forecast.length / 8)} axisLine={false} tickLine={false}/>
                      <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                      <Tooltip content={<ChartTip/>}/>
                      <Legend wrapperStyle={{ color: "#6b7280", fontSize: 11 }}/>
                      <Area type="monotone" dataKey="upper"  name="Upper CI"         stroke="#3b82f6" strokeWidth={0} fill="#3b82f6" fillOpacity={0.07}/>
                      <Area type="monotone" dataKey="orders" name="Predicted Orders"  stroke="#14b8a6" strokeWidth={2.5} fill="url(#fg)" dot={false} activeDot={{ r: 5, fill: "#14b8a6" }}/>
                      <Area type="monotone" dataKey="lower"  name="Lower CI"         stroke="#3b82f6" strokeWidth={0} fill="#0a1628" fillOpacity={1}/>
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {/* ══ EDA ══ */}
            {activeTab === "eda" && (
              <div className="space-y-5">
                {edaDaily.length > 0 && (
                  <div className="card p-6">
                    <SectionHeader icon={<Activity size={16}/>} title="Historical Daily Order Trend"/>
                    <ResponsiveContainer width="100%" height={240}>
                      <LineChart data={edaDaily}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                        <XAxis dataKey="ds" tick={{ fill: "#4b5563", fontSize: 9 }} interval={Math.floor(edaDaily.length / 8)} axisLine={false} tickLine={false}/>
                        <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                        <Tooltip content={<ChartTip/>}/>
                        <Line type="monotone" dataKey="orders" name="Orders" stroke="#14b8a6" strokeWidth={1.5} dot={false}/>
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
                <div className="grid sm:grid-cols-2 gap-5">
                  {edaDow.length > 0 && (
                    <div className="card p-6">
                      <SectionHeader icon={<BarChart3 size={15}/>} title="Orders by Day of Week"/>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={edaDow}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                          <XAxis dataKey="day" tick={{ fill: "#4b5563", fontSize: 10 }} tickFormatter={(v: string) => v.slice(0, 3)} axisLine={false} tickLine={false}/>
                          <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                          <Tooltip content={<ChartTip/>}/>
                          <Bar dataKey="avg_orders" name="Avg Orders" fill="#14b8a6" radius={[4, 4, 0, 0]}/>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                  {edaMonthly.length > 0 && (
                    <div className="card p-6">
                      <SectionHeader icon={<Sun size={15}/>} title="Seasonal Monthly Trend"/>
                      <ResponsiveContainer width="100%" height={220}>
                        <BarChart data={edaMonthly}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1a2940"/>
                          <XAxis dataKey="month_name" tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                          <YAxis tick={{ fill: "#4b5563", fontSize: 10 }} axisLine={false} tickLine={false}/>
                          <Tooltip content={<ChartTip/>}/>
                          <Bar dataKey="avg_orders" name="Avg Orders" fill="#3b82f6" radius={[4, 4, 0, 0]}/>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Loading overlay */}
        {status === "loading" && sessionStarted && (
          <div className="fixed inset-0 flex items-center justify-center z-40 backdrop-blur-sm" style={{ background: "rgba(10,22,40,0.85)" }}>
            <div className="card p-10 text-center">
              <RefreshCw size={36} className="mx-auto mb-5" style={{ color: "#14b8a6", animation: "spin 1s linear infinite" }}/>
              <p className="text-white font-black text-lg mb-1">Training ML Pipeline…</p>
              <p className="text-gray-500 text-sm">Prophet · XGBoost · Linear Regression</p>
              <p className="text-gray-600 text-xs mt-2">Running cross-validation · ~30–60s</p>
            </div>
          </div>
        )}
      </main>

      {/* FOOTER */}
      <footer style={{ borderTop: "1px solid rgba(255,255,255,0.06)" }}>
        <div className="max-w-7xl mx-auto px-6 py-5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded-lg flex items-center justify-center" style={{ background: "linear-gradient(135deg,#14b8a6,#3b82f6)" }}>
              <ChefHat size={14} className="text-white"/>
            </div>
            <div>
              <p className="text-xs font-bold text-white">DemandPulse</p>
              <p className="text-xs text-gray-600">Restaurant Food Demand Forecasting</p>
            </div>
          </div>
          <p className="text-xs text-gray-600">Prophet · XGBoost · Linear Regression &nbsp;•&nbsp; Cross-Validation &nbsp;•&nbsp; Residual Analysis</p>
        </div>
      </footer>
    </div>
  );
}
