import * as React from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  BarChart as BarChartIcon,
  PieChart as PieChartIcon,
  TrendingUp,
  Wallet,
  ShieldAlert,
  Scale,
  Gauge,
  Compass,
  Brain,
  Sparkles,
  ChevronDown,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
  AreaChart,
  Area,
  Legend,
} from "recharts";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useAnalysis } from "@/context/analysis-context";
import { formatINR, formatINRCompact, formatPercent, formatNumber } from "@/lib/utils";

const PIE_COLORS = ["#15803D", "#22C55E", "#10B981", "#E2E8F0"];

export function AnalyticsPage() {
  const { result } = useAnalysis();
  const [expanded, setExpanded] = React.useState<string>("explainability");

  if (!result) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-20 text-center">
        <h2 className="text-2xl font-bold tracking-tight">No assessment yet</h2>
        <p className="mt-3 text-muted">Run a business assessment to view detailed analytics.</p>
        <Link
          to="/assessment"
          className="mt-6 inline-block rounded-xl bg-primary px-6 py-3 text-sm font-semibold text-white shadow-soft hover:bg-primary-hover"
        >
          Start Assessment
        </Link>
      </div>
    );
  }

  const sections = [
    { id: "explainability", label: "Explainability", icon: Sparkles },
    { id: "simulation", label: "Simulation", icon: BarChartIcon },
    { id: "financial", label: "Financial", icon: Wallet },
    { id: "risk", label: "Risk", icon: ShieldAlert },
    { id: "decision", label: "Decision", icon: Scale },
    { id: "ramda", label: "RAMDA", icon: Gauge },
    { id: "strategy", label: "Strategy", icon: Compass },
  ];

  return (
    <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold tracking-tight text-foreground">Analytics</h1>
        <p className="mt-2 text-muted">
          Detailed breakdowns from every agent, visualized transparently.
        </p>
      </div>

      <div className="space-y-6">
        {sections.map((section, idx) => (
          <motion.div
            key={section.id}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: idx * 0.05 }}
          >
            <ExpandableSection
              id={section.id}
              label={section.label}
              icon={section.icon}
              open={expanded === section.id}
              onToggle={() => setExpanded(expanded === section.id ? "" : section.id)}
            >
              {section.id === "explainability" && <ExplainabilitySection />}
              {section.id === "simulation" && <SimulationSection />}
              {section.id === "financial" && <FinancialSection />}
              {section.id === "risk" && <RiskSection />}
              {section.id === "decision" && <DecisionSection />}
              {section.id === "ramda" && <RAMDASection />}
              {section.id === "strategy" && <StrategySection />}
            </ExpandableSection>
          </motion.div>
        ))}
      </div>
    </div>
  );
}

function ExpandableSection({
  id,
  label,
  icon: Icon,
  open,
  onToggle,
  children,
}: {
  id: string;
  label: string;
  icon: React.ElementType;
  open: boolean;
  onToggle: () => void;
  children: React.ReactNode;
}) {
  return (
    <Card className="overflow-hidden">
      <button
        type="button"
        onClick={onToggle}
        className="flex w-full items-center gap-4 p-5 text-left hover:bg-slate-50"
        aria-expanded={open}
      >
        <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-green-50 text-primary">
          <Icon className="h-5 w-5" />
        </span>
        <span className="flex-1 text-base font-semibold text-foreground">{label}</span>
        <ChevronDown
          className={`h-5 w-5 text-muted transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && <div className="border-t border-border p-5 sm:p-6">{children}</div>}
    </Card>
  );
}

function ExplainabilitySection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { explainability } = result;

  const revenueData = explainability.revenue.top_features.map((f) => ({
    name: f.feature.slice(0, 20),
    value: f.shap_value,
    fill: f.impact === "Positive" ? "#15803D" : "#DC2626",
  }));
  const successData = explainability.success.top_features.map((f) => ({
    name: f.feature.slice(0, 20),
    value: f.shap_value,
    fill: f.impact === "Positive" ? "#15803D" : "#DC2626",
  }));

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <h4 className="mb-3 text-sm font-semibold text-foreground">Revenue Drivers (SHAP)</h4>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={revenueData} layout="vertical" margin={{ left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis type="number" tick={{ fontSize: 11 }} />
              <YAxis type="category" dataKey="name" width={90} tick={{ fontSize: 10 }} />
              <Tooltip
                formatter={(value: number) => [`${value.toFixed(4)}`, "SHAP value"]}
                contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
              />
              <Bar dataKey="value" radius={[0, 6, 6, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-2 flex gap-4 text-xs text-muted">
            <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-primary" /> Positive</span>
            <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-danger" /> Negative</span>
          </div>
        </div>
        <div>
          <h4 className="mb-3 text-sm font-semibold text-foreground">Success Drivers (SHAP)</h4>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={successData} layout="vertical" margin={{ left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis type="number" tick={{ fontSize: 11 }} />
              <YAxis type="category" dataKey="name" width={90} tick={{ fontSize: 10 }} />
              <Tooltip
                formatter={(value: number) => [`${value.toFixed(4)}`, "SHAP value"]}
                contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
              />
              <Bar dataKey="value" radius={[0, 6, 6, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <div className="mt-2 flex gap-4 text-xs text-muted">
            <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-primary" /> Positive</span>
            <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-danger" /> Negative</span>
          </div>
        </div>
      </div>

      <div className="rounded-xl bg-slate-50 p-5">
        <h4 className="flex items-center gap-2 text-sm font-semibold text-foreground">
          <Brain className="h-4 w-4" />
          Natural Language Explanation
        </h4>
        <pre className="mt-3 whitespace-pre-wrap font-sans text-sm leading-relaxed text-muted">
          {explainability.text_explanation}
        </pre>
      </div>
    </div>
  );
}

function SimulationSection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { simulation } = result;

  const histData = simulation.histogram_bins.map((bin, i) => ({
    name: formatINRCompact(bin),
    profit: simulation.histogram_counts[i],
  }));

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-4">
        <MiniStat label="Expected Profit" value={formatINR(simulation.expected_profit)} />
        <MiniStat label="Variance" value={formatINRCompact(simulation.variance)} />
        <MiniStat label="Std Dev" value={formatINRCompact(simulation.std_dev)} />
        <MiniStat label="Profit Probability" value={formatPercent(simulation.profit_probability)} />
      </div>
      <div>
        <h4 className="mb-3 text-sm font-semibold text-foreground">Profit Distribution ({simulation.num_simulations} runs)</h4>
        <ResponsiveContainer width="100%" height={320}>
          <BarChart data={histData} margin={{ top: 10, right: 10, left: 0, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis dataKey="name" tick={{ fontSize: 9 }} interval={Math.ceil(histData.length / 10)} />
            <YAxis tick={{ fontSize: 11 }} />
            <Tooltip
              formatter={(value, name) => [value, name === "profit" ? "Frequency" : name]}
              contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
            />
            <Bar dataKey="profit" fill="#10B981" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function FinancialSection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { financial, prediction, executive } = result;

  const pieData = [
    { name: "Fixed Cost (40%)", value: financial.fixed_cost },
    { name: "Variable Cost (60%)", value: financial.variable_cost },
  ];

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-3 lg:grid-cols-5">
        <MiniStat label="Revenue" value={formatINRCompact(executive.predicted_revenue)} />
        <MiniStat label="Total Cost" value={formatINRCompact(financial.total_cost)} />
        <MiniStat label="Profit" value={formatINRCompact(executive.expected_profit)} />
        <MiniStat label="ROI" value={`${formatNumber(financial.roi, 2)}%`} />
        <MiniStat label="Payback" value={`${formatNumber(financial.payback_period, 1)} yrs`} />
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <h4 className="mb-3 text-sm font-semibold text-foreground">Cost Breakdown</h4>
          <ResponsiveContainer width="100%" height={280}>
            <PieChart>
              <Pie data={pieData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={100} label>
                {pieData.map((_, i) => (
                  <Cell key={i} fill={PIE_COLORS[i]} />
                ))}
              </Pie>
              <Tooltip
                formatter={(value: number) => formatINR(value)}
                contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
              />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div>
          <h4 className="mb-3 text-sm font-semibold text-foreground">Monthly Revenue & Cost Trend</h4>
          <RevenueCostTrend />
        </div>
      </div>
    </div>
  );
}

function RevenueCostTrend() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { executive, financial } = result;

  const data = Array.from({ length: 12 }, (_, i) => {
    const month = i + 1;
    return {
      month: `M${month}`,
      Revenue: Math.round(executive.predicted_revenue * (1 + 0.018 * i)),
      Cost: Math.round(financial.total_cost * (1 + 0.012 * i)),
    };
  });

  return (
    <ResponsiveContainer width="100%" height={280}>
      <AreaChart data={data}>
        <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
        <XAxis dataKey="month" tick={{ fontSize: 10 }} />
        <YAxis tick={{ fontSize: 10 }} tickFormatter={(v) => formatINRCompact(v)} />
        <Tooltip
          formatter={(value: number) => formatINR(value)}
          contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
        />
        <Legend />
        <Area type="monotone" dataKey="Revenue" stroke="#15803D" fill="#15803D" fillOpacity={0.15} />
        <Area type="monotone" dataKey="Cost" stroke="#F59E0B" fill="#F59E0B" fillOpacity={0.15} />
      </AreaChart>
    </ResponsiveContainer>
  );
}

function RiskSection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { risk } = result;

  const data = [
    { name: "Financial", value: risk.financial_risk },
    { name: "Market", value: risk.market_risk },
    { name: "Operational", value: risk.operational_risk },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-4">
        <div className="rounded-2xl bg-slate-50 p-6">
          <p className="text-xs font-semibold uppercase tracking-wide text-muted">Risk Score</p>
          <p className="mt-2 text-4xl font-extrabold text-foreground">{formatNumber(risk.risk_score, 3)}</p>
          <Badge className="mt-2" variant={risk.risk_score > 0.6 ? "danger" : risk.risk_score > 0.4 ? "warning" : "success"}>
            {risk.risk_level}
          </Badge>
        </div>
        <div className="flex-1">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={data}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
              <Tooltip
                formatter={(value: number) => [value.toFixed(3), "Risk"]}
                contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
              />
              <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                <Cell fill="#DC2626" />
                <Cell fill="#F59E0B" />
                <Cell fill="#3B82F6" />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="grid gap-3 sm:grid-cols-3">
        <RiskExplain label="Financial Risk" value={risk.financial_risk} text="Uncertainty in profit from std-dev / profit. High variance = high instability." />
        <RiskExplain label="Market Risk" value={risk.market_risk} text="Based on competition level: Low=0.3, Medium=0.6, High=1.0." />
        <RiskExplain label="Operational Risk" value={risk.operational_risk} text="Based on utilization (footfall/capacity): <0.5→0.8, 0.5-0.8→0.5, >0.8→0.3." />
      </div>
    </div>
  );
}

function RiskExplain({ label, value, text }: { label: string; value: number; text: string }) {
  return (
    <div className="rounded-xl border border-border p-4">
      <div className="flex items-center justify-between">
        <span className="text-sm font-semibold text-foreground">{label}</span>
        <span className="text-sm font-bold text-foreground">{formatNumber(value, 2)}</span>
      </div>
      <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className={`h-full rounded-full ${value > 0.6 ? "bg-danger" : value > 0.4 ? "bg-warning" : "bg-success"}`}
          style={{ width: `${Math.min(value * 100, 100)}%` }}
        />
      </div>
      <p className="mt-3 text-xs leading-relaxed text-muted">{text}</p>
    </div>
  );
}

function DecisionSection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { decision } = result;

  const criteria = [
    { name: "Profit", value: decision.profit_norm, weight: decision.weights[0] },
    { name: "Demand", value: decision.demand_norm, weight: decision.weights[1] },
    { name: "Competition", value: decision.competition_norm, weight: decision.weights[2] },
    { name: "Risk", value: decision.risk_norm, weight: decision.weights[3] },
  ];

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-5">
        <MiniStat label="Decision Score" value={formatNumber(decision.decision_score, 2)} />
        <MiniStat label="D⁺" value={formatNumber(decision.D_plus, 3)} />
        <MiniStat label="D⁻" value={formatNumber(decision.D_minus, 3)} />
        <MiniStat label="AHP Weights" value={decision.weights.map((w) => (w * 100).toFixed(0) + "%").join(" ")} />
        <MiniStat label="Verdict" value={decision.decision} />
      </div>
      <div>
        <h4 className="mb-3 text-sm font-semibold text-foreground">TOPSIS Criteria (normalized values)</h4>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={criteria}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis dataKey="name" tick={{ fontSize: 11 }} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
            <Tooltip
              formatter={(value: number) => value.toFixed(3)}
              contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
            />
            <Bar dataKey="value" fill="#15803D" radius={[6, 6, 0, 0]} />
            <Bar dataKey="weight" fill="#E2E8F0" radius={[6, 6, 0, 0]} />
            <Legend />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-2 text-xs text-muted">
          Decision Score = D⁻ / (D⁺ + D⁻), where D⁺ is distance to ideal and D⁻ is distance to worst.
        </p>
      </div>
    </div>
  );
}

function RAMDASection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { ramda } = result;

  const components = [
    { name: "E_norm", value: ramda.profit_norm },
    { name: "P_success", value: ramda.success_probability },
    { name: "Decision C", value: ramda.decision_score },
    { name: "Var_norm", value: ramda.normalized_variance },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-6">
        <div className="rounded-2xl bg-gradient-to-br from-primary to-primary-hover p-6 text-white shadow-premium">
          <p className="text-xs font-semibold uppercase tracking-wide text-white/70">RAMDA Score</p>
          <p className="mt-2 text-5xl font-extrabold">{formatNumber(ramda.ramda_score, 3)}</p>
          <Badge variant="outline" className="mt-3 bg-white/20 text-white">{ramda.decision}</Badge>
          <p className="mt-2 text-xs text-white/70">Confidence: {ramda.confidence}</p>
        </div>
        <div className="min-w-[220px] flex-1">
          <h4 className="mb-3 text-sm font-semibold text-foreground">RAMDA Components</h4>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={components}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
              <Tooltip
                formatter={(value: number) => value.toFixed(3)}
                contentStyle={{ borderRadius: 12, border: "1px solid #E2E8F0" }}
              />
              <Bar dataKey="value" fill="#10B981" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="rounded-xl bg-slate-50 p-4">
        <p className="text-sm font-medium text-foreground">
          RAMDA = (E_norm × P_success × C) / (1 + λ × Var_norm)
        </p>
        <p className="mt-2 text-xs text-muted">
          E_norm = {formatNumber(ramda.profit_norm, 3)} · P_success = {formatNumber(ramda.success_probability, 3)} · C ={" "}
          {formatNumber(ramda.decision_score, 3)} · Var_norm = {formatNumber(ramda.normalized_variance, 3)} · λ ={" "}
          {formatNumber(ramda.lambda_used, 3)}
        </p>
      </div>
    </div>
  );
}

function StrategySection() {
  const { result } = useAnalysis();
  if (!result) return null;
  const { strategy } = result;

  const cards = [
    { title: "Pricing", text: strategy.pricing_strategy, reason: strategy.pricing_reason },
    { title: "Branding", text: strategy.branding_strategy, reason: strategy.branding_reason },
    { title: "Promotion", text: strategy.promotional_strategy, reason: strategy.promotional_reason },
    { title: "Differentiation", text: strategy.differentiation_strategy, reason: strategy.differentiation_reason },
    { title: "Expansion", text: strategy.expansion_strategy, reason: strategy.expansion_reason },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <Badge variant="success" className="px-4 py-2 text-sm">{strategy.action_priority}</Badge>
        <Badge variant="neutral" className="px-3 py-1.5">Confidence: {strategy.strategy_confidence}</Badge>
      </div>
      <div className="rounded-xl bg-slate-50 p-5">
        <h4 className="text-sm font-semibold text-foreground">Strategic Summary</h4>
        <p className="mt-2 text-sm leading-relaxed text-muted">{strategy.strategic_summary}</p>
      </div>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {cards.map((card) => (
          <div key={card.title} className="rounded-xl border border-border p-4">
            <h5 className="text-sm font-semibold text-foreground">{card.title} Strategy</h5>
            <p className="mt-2 text-sm leading-relaxed text-muted">{card.text}</p>
          </div>
        ))}
        <div className="rounded-xl border border-border p-4">
          <h5 className="text-sm font-semibold text-foreground">Operational Insight</h5>
          <p className="mt-2 text-sm leading-relaxed text-muted">{strategy.operational_insight}</p>
        </div>
      </div>
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-border p-4">
      <p className="text-xs font-semibold uppercase tracking-wide text-muted">{label}</p>
      <p className="mt-1.5 text-lg font-bold text-foreground">{value}</p>
    </div>
  );
}