import * as React from "react";
import { Link, useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  ChevronDown,
  Brain,
  Sparkles,
  LineChart,
  Wallet,
  ShieldAlert,
  Scale,
  Gauge,
  Compass,
  ArrowLeft,
  ArrowRight,
  Info,
} from "lucide-react";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useAnalysis } from "@/context/analysis-context";
import { formatINRCompact, formatINR, formatPercent, formatNumber } from "@/lib/utils";

const agentMeta = {
  prediction: {
    label: "Prediction Agent",
    icon: Brain,
    color: "bg-blue-50 text-blue-600",
    purpose: "Forecast monthly revenue and business success probability using trained ML models.",
    why: "Everything downstream depends on accurate, model-driven baseline estimates of revenue and success.",
  },
  explainability: {
    label: "Explainability Agent",
    icon: Sparkles,
    color: "bg-violet-50 text-violet-600",
    purpose: "Uses SHAP to reveal which features drive the revenue and success predictions.",
    why: "Transparency builds trust — entrepreneurs need to know why the model recommends what it does.",
  },
  simulation: {
    label: "Simulation Agent",
    icon: LineChart,
    color: "bg-emerald-50 text-emerald-600",
    purpose: "Runs 1,000 Monte Carlo scenarios to quantify revenue, cost, and profit uncertainty.",
    why: "Point estimates hide risk. Simulation reveals the full distribution of likely outcomes.",
  },
  financial: {
    label: "Financial Agent",
    icon: Wallet,
    color: "bg-amber-50 text-amber-600",
    purpose: "Computes total cost, fixed/variable split, ROI, and payback period.",
    why: "Determines whether the investment makes financial sense and how quickly it pays back.",
  },
  risk: {
    label: "Risk Agent",
    icon: ShieldAlert,
    color: "bg-red-50 text-red-600",
    purpose: "Decomposes risk into financial, market, and operational components.",
    why: "Risk must be quantified, not guessed — this identifies which risk factor dominates.",
  },
  decision: {
    label: "Decision Agent",
    icon: Scale,
    color: "bg-cyan-50 text-cyan-600",
    purpose: "Synthesizes criteria using AHP weights and TOPSIS distance into a decision score.",
    why: "Combines multiple weighted criteria into a single, explainable score.",
  },
  ramda: {
    label: "RAMDA Agent",
    icon: Gauge,
    color: "bg-green-50 text-green-600",
    purpose: "Final investment score combining normalized profit, success, decision, and variance.",
    why: "The RAMDA equation is the final arbiter: it produces the INVEST / DO NOT INVEST signal.",
  },
  strategy: {
    label: "Strategy Agent",
    icon: Compass,
    color: "bg-slate-50 text-slate-600",
    purpose: "Generates actionable business strategies: pricing, branding, promotion, expansion.",
    why: "Moving from analysis to action — concrete recommendations an entrepreneur can execute.",
  },
};

const journeyOrder = [
  "prediction",
  "explainability",
  "simulation",
  "financial",
  "risk",
  "decision",
  "ramda",
  "strategy",
] as const;

export function DecisionJourneyPage() {
  const { result } = useAnalysis();
  const navigate = useNavigate();
  const [expanded, setExpanded] = React.useState<string>("prediction");

  if (!result) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-20 text-center">
        <h2 className="text-2xl font-bold tracking-tight">No assessment yet</h2>
        <p className="mt-3 text-muted">
          Run an assessment to explore the full AI decision journey.
        </p>
        <Link
          to="/assessment"
          className="mt-6 inline-block rounded-xl bg-primary px-6 py-3 text-sm font-semibold text-white shadow-soft hover:bg-primary-hover"
        >
          Start Assessment
        </Link>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
      <div className="mb-10 text-center">
        <h1 className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
          The AI Decision Journey
        </h1>
        <p className="mt-3 text-muted">
          How eight AI agents convert your inputs into a final{" "}
          <strong className="text-foreground">{result.executive.decision}</strong> decision.
        </p>
      </div>

      {/* Input Box */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4 }}
        className="mb-4 rounded-2xl border-2 border-dashed border-border bg-card p-5 text-center"
      >
        <span className="text-xs font-semibold uppercase tracking-wide text-muted">Your Inputs</span>
        <p className="mt-1 text-sm text-foreground">
          {result.input.capacity} seats · {result.input.footfall} footfall/day · ₹
          {result.input.avg_spend.toLocaleString("en-IN")} avg spend · {result.input.competition} competition ·{" "}
          {result.input.city} · {result.input.cuisine}
        </p>
        <ChevronDown className="mx-auto mt-2 h-4 w-4 text-muted" />
      </motion.div>

      <div className="space-y-3">
        {journeyOrder.map((key, index) => {
          const meta = agentMeta[key];
          const Icon = meta.icon;
          const isOpen = expanded === key;
          const agent = getAgentData(key, result);

          return (
            <motion.div
              key={key}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.4, delay: index * 0.06 }}
            >
              <Card className="overflow-hidden">
                <button
                  type="button"
                  onClick={() => setExpanded(isOpen ? "" : key)}
                  className="flex w-full items-center gap-4 p-5 text-left transition-colors hover:bg-slate-50"
                  aria-expanded={isOpen}
                >
                  <span className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${meta.color}`}>
                    <Icon className="h-5 w-5" />
                  </span>
                  <div className="flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-foreground">{meta.label}</span>
                      <Badge variant="neutral">{agent.summary}</Badge>
                    </div>
                    <p className="mt-0.5 text-xs text-muted">{meta.purpose}</p>
                  </div>
                  <ChevronDown
                    className={`h-5 w-5 shrink-0 text-muted transition-transform duration-300 ${
                      isOpen ? "rotate-180" : ""
                    }`}
                  />
                </button>

                <AnimatePresence>
                  {isOpen && (
                    <motion.div
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: "auto", opacity: 1 }}
                      exit={{ height: 0, opacity: 0 }}
                      transition={{ duration: 0.3 }}
                    >
                      <div className="border-t border-border p-5 sm:p-6">
                        <div className="grid gap-4 sm:grid-cols-2">
                          <div>
                            <h4 className="text-xs font-bold uppercase tracking-wide text-muted">Input</h4>
                            <p className="mt-2 text-sm text-foreground">{agent.input}</p>
                          </div>
                          <div>
                            <h4 className="text-xs font-bold uppercase tracking-wide text-muted">Output</h4>
                            <p className="mt-2 text-sm text-foreground">{agent.output}</p>
                          </div>
                        </div>

                        {agent.formula && (
                          <div className="mt-4 rounded-xl bg-slate-50 p-4">
                            <h4 className="text-xs font-bold uppercase tracking-wide text-muted">Formula</h4>
                            <p className="mt-2 text-sm font-medium text-foreground">{agent.formula}</p>
                          </div>
                        )}

                        <div className="mt-4">
                          <h4 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-muted">
                            <Info className="h-3.5 w-3.5" />
                            Why this step matters
                          </h4>
                          <p className="mt-2 text-sm text-muted">{meta.why}</p>
                        </div>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </Card>
            </motion.div>
          );
        })}
      </div>

      {/* Final Decision */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true }}
        transition={{ duration: 0.5 }}
        className={`mt-6 rounded-2xl p-6 text-center text-white shadow-premium ${
          result.executive.decision === "INVEST"
            ? "bg-gradient-to-br from-primary to-primary-hover"
            : "bg-gradient-to-br from-danger to-red-800"
        }`}
      >
        <p className="text-sm font-medium text-white/70">Final Decision</p>
        <h2 className="mt-1 text-3xl font-extrabold">{result.executive.decision}</h2>
        <p className="mt-2 text-sm text-white/80">
          RAMDA Score: {formatNumber(result.executive.ramda_score, 3)} · Confidence: {result.executive.confidence}
        </p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            onClick={() => navigate("/summary")}
            className="inline-flex items-center gap-2 rounded-xl bg-white/20 px-5 py-2.5 text-sm font-semibold transition-colors hover:bg-white/30"
          >
            <ArrowLeft className="h-4 w-4" />
            Executive Summary
          </button>
          <button
            type="button"
            onClick={() => navigate("/reports")}
            className="inline-flex items-center gap-2 rounded-xl bg-white px-5 py-2.5 text-sm font-semibold text-primary transition-colors hover:bg-white/90"
          >
            View Full Report
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </motion.div>
    </div>
  );
}

function getAgentData(key: string, result: NonNullable<ReturnType<typeof useAnalysis>["result"]>) {
  const { prediction, simulation, financial, risk, decision, ramda, strategy } = result;

  switch (key) {
    case "prediction":
      return {
        summary: `₹${formatINRCompact(prediction.predicted_revenue_in_inr)}/mo`,
        input: `Capacity, Avg Spend, Footfall, Competition, City, Cuisine`,
        output: `Revenue: ${formatINR(prediction.predicted_revenue_in_inr)}/mo · Success: ${formatPercent(prediction.success_probability)}`,
        formula: "Revenue_pred = f_regression(X),  P_success = f_classification(X)",
      };
    case "explainability":
      return {
        summary: "SHAP drivers",
        input: "Transformed model features",
        output: `Top drivers: ${prediction ? getTopShapNames(prediction, result.explainability) : ""}`,
        formula: "SHAP values quantify each feature's contribution to the prediction",
      };
    case "simulation":
      return {
        summary: formatINRCompact(simulation.expected_profit),
        input: `Revenue: ${formatINR(prediction.predicted_revenue_in_inr)}, competition=${result.input.competition}`,
        output: `Expected Profit: ${formatINR(simulation.expected_profit)} · Profitable: ${formatPercent(simulation.profit_probability)}`,
        formula: "Profit_i = Revenue_i - Cost_i,  E(Profit) = mean(Profit_i)",
      };
    case "financial":
      return {
        summary: `${formatNumber(financial.roi, 1)}% ROI`,
        input: `Revenue, Expected Profit, Investment (${formatINR(result.input.investment)})`,
        output: `Total Cost: ${formatINR(financial.total_cost)} · ROI: ${formatNumber(financial.roi, 2)}% · Payback: ${formatNumber(financial.payback_period, 1)} yrs`,
        formula: "TotalCost = Revenue - Profit,  ROI = Profit / Investment × 100",
      };
    case "risk":
      return {
        summary: formatNumber(risk.risk_score, 2),
        input: `Std Dev, Expected Profit, ROI, Competition, Capacity, Footfall`,
        output: `Risk Score: ${formatNumber(risk.risk_score, 3)} · Level: ${risk.risk_level}`,
        formula: "Risk = 0.40×Financial + 0.35×Market + 0.25×Operational",
      };
    case "decision":
      return {
        summary: formatNumber(decision.decision_score, 2),
        input: `Expected Profit, Success Prob, Competition, Risk Score`,
        output: `Decision Score: ${formatNumber(decision.decision_score, 3)} · ${decision.decision}`,
        formula: "D⁺ = √(Σwᵢ(Vᵢ - 1)²),  D⁻ = √(ΣwᵢVᵢ²),  C = D⁻/(D⁺+D⁻)",
      };
    case "ramda":
      return {
        summary: formatNumber(ramda.ramda_score, 3),
        input: `Expected Profit, Success Prob, Decision Score, Variance, Risk, ROI`,
        output: `RAMDA: ${formatNumber(ramda.ramda_score, 3)} · ${ramda.decision} · Confidence: ${ramda.confidence}`,
        formula: "RAMDA = (E_norm × P_success × C) / (1 + λ × Var_norm)",
      };
    case "strategy":
      return {
        summary: strategy.action_priority,
        input: `ROI, Risk, Success, Competition, Decision, Avg Spend`,
        output: `Action: ${strategy.action_priority} · ${strategy.strategic_summary.slice(0, 80)}…`,
        formula: "Strategy = g(ROI, Risk, Success, Competition, Decision)",
      };
    default:
      return { summary: "", input: "", output: "", formula: "" };
  }
}

function getTopShapNames(prediction: unknown, explainability: any) {
  const rev = explainability?.revenue?.top_features?.[0]?.feature;
  const succ = explainability?.success?.top_features?.[0]?.feature;
  return [rev, succ].filter(Boolean).join(", ") || "Revenue & success";
}