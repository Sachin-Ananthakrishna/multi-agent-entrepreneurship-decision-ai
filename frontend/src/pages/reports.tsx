import * as React from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { FileText, Printer, Download } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { useAnalysis } from "@/context/analysis-context";
import { formatINR, formatINRCompact, formatPercent, formatNumber } from "@/lib/utils";

export function ReportsPage() {
  const { result } = useAnalysis();
  const reportRef = React.useRef<HTMLDivElement>(null);

  if (!result) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-20 text-center">
        <h2 className="text-2xl font-bold tracking-tight">No report available</h2>
        <p className="mt-3 text-muted">Run a business assessment to generate a professional report.</p>
        <Link
          to="/assessment"
          className="mt-6 inline-block rounded-xl bg-primary px-6 py-3 text-sm font-semibold text-white shadow-soft hover:bg-primary-hover"
        >
          Start Assessment
        </Link>
      </div>
    );
  }

  const handlePrint = () => {
    window.print();
  };

  const handleDownload = () => {
    // Create a standalone HTML document for download (company-style formatting)
    const html = buildStandaloneReport(result);
    const blob = new Blob([html], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `RAMDA-Report-${result.input.city}-${result.input.cuisine}.html`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const { executive, input, prediction, simulation, financial, risk, decision, ramda, strategy, explainability } = result;

  return (
    <div className="mx-auto max-w-5xl px-4 py-10 sm:px-6 lg:px-8">
      <div className="mb-8 flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center print:hidden">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">Assessment Report</h1>
          <p className="mt-2 text-muted">Professional, company-style report of your AI decision assessment.</p>
        </div>
        <div className="flex gap-3">
          <Button variant="secondary" onClick={handlePrint}>
            <Printer className="h-4 w-4" />
            Print
          </Button>
          <Button onClick={handleDownload}>
            <Download className="h-4 w-4" />
            Download
          </Button>
        </div>
      </div>

      {/* Printable Report */}
      <div ref={reportRef} className="rounded-3xl border border-border bg-card shadow-softer">
        {/* Report Header */}
        <div className="rounded-t-3xl border-b border-border bg-gradient-to-br from-primary to-primary-hover p-8 text-white sm:p-10">
          <div className="flex items-center justify-between gap-4">
            <div>
              <p className="text-xs font-semibold uppercase tracking-widest text-white/60">RAMDA Decision Intelligence</p>
              <h2 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">AI Business Assessment Report</h2>
            </div>
            <div className="hidden text-right sm:block">
              <p className="text-xs text-white/70">Date</p>
              <p className="mt-1 text-sm font-semibold">{new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "long", year: "numeric" })}</p>
            </div>
          </div>
          <div className="mt-6 flex flex-wrap gap-6 text-sm">
            <div>
              <p className="text-xs text-white/60">Final Recommendation</p>
              <p className="mt-1 text-lg font-bold">{executive.decision}</p>
            </div>
            <div>
              <p className="text-xs text-white/60">RAMDA Score</p>
              <p className="mt-1 text-lg font-bold">{formatNumber(executive.ramda_score, 3)}</p>
            </div>
            <div>
              <p className="text-xs text-white/60">Confidence</p>
              <p className="mt-1 text-lg font-bold">{executive.confidence}</p>
            </div>
            <div>
              <p className="text-xs text-white/60">Risk Level</p>
              <p className="mt-1 text-lg font-bold">{executive.risk_level}</p>
            </div>
          </div>
        </div>

        {/* Report Body */}
        <div className="space-y-10 p-8 sm:p-10">
          {/* 1. Business Inputs */}
          <Section title="1 · Business Inputs">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Field label="City" value={input.city} />
              <Field label="Cuisine" value={input.cuisine} />
              <Field label="Seating Capacity" value={`${input.capacity} seats`} />
              <Field label="Footfall / Day" value={`${input.footfall}`} />
              <Field label="Avg Spend" value={`₹${input.avg_spend.toLocaleString("en-IN")}`} />
              <Field label="Competition" value={input.competition} />
              <Field label="Investment" value={formatINR(input.investment)} />
              <Field label="Utilization" value={formatPercent(executive.utilization)} />
            </div>
          </Section>

          {/* 2. Prediction */}
          <Section title="2 · Prediction Agent">
            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="Predicted Revenue" value={formatINR(prediction.predicted_revenue_in_inr)} />
              <Field label="Success Probability" value={formatPercent(prediction.success_probability)} />
              <Field label="Raw Revenue" value={`${formatNumber(prediction.raw_predicted_revenue, 2)} Lakh`} />
              <Field label="Vote Probability" value={formatPercent(prediction.raw_success_vote_probability)} />
            </div>
          </Section>

          {/* 3. Simulation */}
          <Section title="3 · Simulation Agent (Monte Carlo)">
            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="Expected Profit" value={formatINR(simulation.expected_profit)} />
              <Field label="Profit Probability" value={formatPercent(simulation.profit_probability)} />
              <Field label="Std Dev" value={formatINRCompact(simulation.std_dev)} />
              <Field label="Variance" value={formatINRCompact(simulation.variance)} />
            </div>
          </Section>

          {/* 4. Financial */}
          <Section title="4 · Financial Agent">
            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="Total Cost" value={formatINR(financial.total_cost)} />
              <Field label="Fixed Cost" value={formatINR(financial.fixed_cost)} />
              <Field label="Variable Cost" value={formatINR(financial.variable_cost)} />
              <Field label="ROI" value={`${formatNumber(financial.roi, 2)}%`} />
              <Field label="Payback Period" value={`${formatNumber(financial.payback_period, 1)} years`} />
              <Field label="Annual Profit" value={formatINR(financial.annual_profit)} />
            </div>
          </Section>

          {/* 5. Risk */}
          <Section title="5 · Risk Agent">
            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="Risk Score" value={formatNumber(risk.risk_score, 3)} />
              <Field label="Risk Level" value={risk.risk_level} />
              <Field label="Financial Risk" value={formatNumber(risk.financial_risk, 3)} />
              <Field label="Market Risk" value={formatNumber(risk.market_risk, 3)} />
              <Field label="Operational Risk" value={formatNumber(risk.operational_risk, 3)} />
            </div>
          </Section>

          {/* 6. Decision */}
          <Section title="6 · Decision Agent (AHP + TOPSIS)">
            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="Decision Score" value={formatNumber(decision.decision_score, 3)} />
              <Field label="D⁺" value={formatNumber(decision.D_plus, 3)} />
              <Field label="D⁻" value={formatNumber(decision.D_minus, 3)} />
              <Field label="Verdict" value={decision.decision} />
            </div>
            <div className="mt-3 rounded-xl bg-slate-50 p-4">
              <p className="text-xs font-semibold uppercase tracking-wide text-muted">Normalized Criteria</p>
              <div className="mt-2 grid gap-2 sm:grid-cols-4">
                <Field label="Profit_norm" value={formatNumber(decision.profit_norm, 3)} />
                <Field label="Demand_norm" value={formatNumber(decision.demand_norm, 3)} />
                <Field label="Competition_norm" value={formatNumber(decision.competition_norm, 3)} />
                <Field label="Risk_norm" value={formatNumber(decision.risk_norm, 3)} />
              </div>
            </div>
          </Section>

          {/* 7. RAMDA */}
          <Section title="7 · RAMDA Algorithm">
            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="RAMDA Score" value={formatNumber(ramda.ramda_score, 3)} />
              <Field label="Decision" value={ramda.decision} />
              <Field label="Confidence" value={ramda.confidence} />
              <Field label="E_norm" value={formatNumber(ramda.profit_norm, 3)} />
              <Field label="P_success" value={formatNumber(ramda.success_probability, 3)} />
              <Field label="Var_norm" value={formatNumber(ramda.normalized_variance, 3)} />
              <Field label="Lambda λ" value={formatNumber(ramda.lambda_used, 3)} />
            </div>
          </Section>

          {/* 8. Strategy */}
          <Section title="8 · Strategy Recommendations">
            <div className="grid gap-4 sm:grid-cols-2">
              <StrategyBlock title="Action Priority" text={strategy.action_priority} />
              <StrategyBlock title="Strategic Summary" text={strategy.strategic_summary} />
              <StrategyBlock title="Pricing" text={strategy.pricing_strategy} />
              <StrategyBlock title="Branding" text={strategy.branding_strategy} />
              <StrategyBlock title="Promotion" text={strategy.promotional_strategy} />
              <StrategyBlock title="Differentiation" text={strategy.differentiation_strategy} />
              <StrategyBlock title="Expansion" text={strategy.expansion_strategy} />
              <StrategyBlock title="Operational Insight" text={strategy.operational_insight} />
            </div>
          </Section>

          {/* 9. Explainability */}
          <Section title="9 · Explainability (SHAP)">
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-xl border border-border p-4">
                <h4 className="text-sm font-semibold text-foreground">Revenue Drivers</h4>
                <table className="mt-3 w-full text-sm">
                  <thead>
                    <tr className="border-b border-border text-left text-xs text-muted">
                      <th className="pb-2 pr-2 font-medium">Feature</th>
                      <th className="pb-2 pr-2 font-medium">SHAP Value</th>
                      <th className="pb-2 font-medium">Impact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {explainability.revenue.top_features.slice(0, 5).map((f) => (
                      <tr key={f.feature} className="border-b border-border/50 last:border-0">
                        <td className="py-2 pr-2 text-foreground">{f.feature}</td>
                        <td className="py-2 pr-2 font-medium">{formatNumber(f.shap_value, 4)}</td>
                        <td className="py-2">
                          <Badge variant={f.impact === "Positive" ? "success" : "danger"}>{f.impact}</Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="rounded-xl border border-border p-4">
                <h4 className="text-sm font-semibold text-foreground">Success Drivers</h4>
                <table className="mt-3 w-full text-sm">
                  <thead>
                    <tr className="border-b border-border text-left text-xs text-muted">
                      <th className="pb-2 pr-2 font-medium">Feature</th>
                      <th className="pb-2 pr-2 font-medium">SHAP Value</th>
                      <th className="pb-2 font-medium">Impact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {explainability.success.top_features.slice(0, 5).map((f) => (
                      <tr key={f.feature} className="border-b border-border/50 last:border-0">
                        <td className="py-2 pr-2 text-foreground">{f.feature}</td>
                        <td className="py-2 pr-2 font-medium">{formatNumber(f.shap_value, 4)}</td>
                        <td className="py-2">
                          <Badge variant={f.impact === "Positive" ? "success" : "danger"}>{f.impact}</Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Section>
        </div>
      </div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section>
      <h3 className="mb-4 text-base font-bold tracking-tight text-foreground">{title}</h3>
      {children}
    </section>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-border p-3">
      <p className="text-xs font-semibold uppercase tracking-wide text-muted">{label}</p>
      <p className="mt-1 text-sm font-bold text-foreground">{value}</p>
    </div>
  );
}

function StrategyBlock({ title, text }: { title: string; text: string }) {
  return (
    <div className="rounded-xl border border-border p-4">
      <h4 className="text-sm font-semibold text-foreground">{title}</h4>
      <p className="mt-2 text-sm leading-relaxed text-muted">{text}</p>
    </div>
  );
}

function buildStandaloneReport(result: NonNullable<ReturnType<typeof useAnalysis>["result"]>): string {
  const { executive, input, prediction, simulation, financial, risk, decision, ramda, strategy, explainability } = result;

  const styles = `
    body { font-family: 'Inter', system-ui, sans-serif; color: #0F172A; background: #F8FAFC; margin: 0; padding: 40px; }
    .container { max-width: 900px; margin: 0 auto; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; overflow: hidden; }
    .hero { background: linear-gradient(135deg, #15803D, #166534); color: white; padding: 40px; }
    .hero h1 { margin: 0; font-size: 26px; }
    .hero p { color: rgba(255,255,255,0.8); }
    .body { padding: 36px; }
    h2 { font-size: 18px; margin: 28px 0 12px; }
    table { width: 100%; border-collapse: collapse; margin-bottom: 20px; }
    td, th { padding: 8px 12px; border: 1px solid #E2E8F0; text-align: left; font-size: 14px; }
    th { background: #F8FAFC; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
    .field { border: 1px solid #E2E8F0; border-radius: 10px; padding: 10px 12px; }
    .field .label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }
    .field .value { font-size: 14px; font-weight: 700; margin-top: 4px; }
    .badge { display: inline-block; background: #DCFCE7; color: #15803D; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .badge-red { background: #FEE2E2; color: #B91C1C; }
  `;

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>RAMDA Assessment Report — ${input.city} ${input.cuisine}</title>
<style>${styles}</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <p style="margin:0 0 4px;font-size:11px;text-transform:uppercase;letter-spacing:0.08em">RAMDA Decision Intelligence</p>
    <h1>AI Business Assessment Report</h1>
    <p>${new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "long", year: "numeric" })}</p>
    <div style="display:flex;gap:32px;margin-top:16px">
      <div><p style="margin:0;font-size:11px;opacity:0.6">Final Recommendation</p><p style="margin:4px 0 0;font-size:18px;font-weight:700">${executive.decision}</p></div>
      <div><p style="margin:0;font-size:11px;opacity:0.6">RAMDA Score</p><p style="margin:4px 0 0;font-size:18px;font-weight:700">${formatNumber(executive.ramda_score, 3)}</p></div>
      <div><p style="margin:0;font-size:11px;opacity:0.6">Confidence</p><p style="margin:4px 0 0;font-size:18px;font-weight:700">${executive.confidence}</p></div>
      <div><p style="margin:0;font-size:11px;opacity:0.6">Risk</p><p style="margin:4px 0 0;font-size:18px;font-weight:700">${executive.risk_level}</p></div>
    </div>
  </div>
  <div class="body">
    <h2>1 · Business Inputs</h2>
    <div class="grid">
      ${field("City", input.city)}${field("Cuisine", input.cuisine)}${field("Capacity", `${input.capacity} seats`)}${field("Footfall", `${input.footfall}/day`)}${field("Avg Spend", `₹${input.avg_spend.toLocaleString("en-IN")}`)}${field("Competition", input.competition)}${field("Investment", formatINR(input.investment))}
    </div>

    <h2>2 · Prediction Agent</h2>
    <div class="grid">
      ${field("Predicted Revenue", formatINR(prediction.predicted_revenue_in_inr))}${field("Success Probability", formatPercent(prediction.success_probability))}${field("Raw Revenue", `${formatNumber(prediction.raw_predicted_revenue, 2)} L`) }
    </div>

    <h2>3 · Simulation Agent</h2>
    <div class="grid">
      ${field("Expected Profit", formatINR(simulation.expected_profit))}${field("Profit Probability", formatPercent(simulation.profit_probability))}${field("Std Dev", formatINRCompact(simulation.std_dev))}${field("Variance", formatINRCompact(simulation.variance))}
    </div>

    <h2>4 · Financial Agent</h2>
    <div class="grid">
      ${field("Total Cost", formatINR(financial.total_cost))}${field("ROI", `${formatNumber(financial.roi, 2)}%`)}${field("Payback", `${formatNumber(financial.payback_period, 1)} yrs`)}${field("Annual Profit", formatINR(financial.annual_profit))}
    </div>

    <h2>5 · Risk Agent</h2>
    <div class="grid">
      ${field("Risk Score", formatNumber(risk.risk_score, 3))}${field("Level", risk.risk_level)}${field("Financial", formatNumber(risk.financial_risk, 3))}${field("Market", formatNumber(risk.market_risk, 3))}${field("Operational", formatNumber(risk.operational_risk, 3))}
    </div>

    <h2>6 · Decision Agent</h2>
    <div class="grid">
      ${field("Decision Score", formatNumber(decision.decision_score, 3))}${field("D⁺", formatNumber(decision.D_plus, 3))}${field("D⁻", formatNumber(decision.D_minus, 3))}${field("Verdict", decision.decision)}
    </div>

    <h2>7 · RAMDA Algorithm</h2>
    <div class="grid">
      ${field("RAMDA Score", formatNumber(ramda.ramda_score, 3))}${field("Decision", ramda.decision)}${field("Confidence", ramda.confidence)}${field("E_norm", formatNumber(ramda.profit_norm, 3))}${field("P_success", formatNumber(ramda.success_probability, 3))}${field("Var_norm", formatNumber(ramda.normalized_variance, 3))}
    </div>

    <h2>8 · Strategy Recommendations</h2>
    <table>
      <thead><tr><th>Area</th><th>Recommendation</th></tr></thead>
      <tbody>
        ${strategyRow("Action Priority", strategy.action_priority)}
        ${strategyRow("Strategic Summary", strategy.strategic_summary)}
        ${strategyRow("Pricing", strategy.pricing_strategy)}
        ${strategyRow("Branding", strategy.branding_strategy)}
        ${strategyRow("Promotion", strategy.promotional_strategy)}
        ${strategyRow("Differentiation", strategy.differentiation_strategy)}
        ${strategyRow("Expansion", strategy.expansion_strategy)}
        ${strategyRow("Operational", strategy.operational_insight)}
      </tbody>
    </table>

    <h2>9 · Explainability (SHAP)</h2>
    <h3 style="font-size:14px">Revenue Drivers</h3>
    <table>
      <thead><tr><th>Feature</th><th>SHAP Value</th><th>Impact</th></tr></thead>
      <tbody>
        ${explainability.revenue.top_features.slice(0, 5).map(f => `<tr><td>${f.feature}</td><td>${formatNumber(f.shap_value, 4)}</td><td><span class="${f.impact === "Positive" ? "badge" : "badge badge-red"}">${f.impact}</span></td></tr>`).join("")}
      </tbody>
    </table>
    <h3 style="font-size:14px">Success Drivers</h3>
    <table>
      <thead><tr><th>Feature</th><th>SHAP Value</th><th>Impact</th></tr></thead>
      <tbody>
        ${explainability.success.top_features.slice(0, 5).map(f => `<tr><td>${f.feature}</td><td>${formatNumber(f.shap_value, 4)}</td><td><span class="${f.impact === "Positive" ? "badge" : "badge badge-red"}">${f.impact}</span></td></tr>`).join("")}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>`;
}

function field(label: string, value: string) {
  return `<div class="field"><div class="label">${label}</div><div class="value">${value}</div></div>`;
}

function strategyRow(label: string, value: string) {
  return `<tr><td style="font-weight:600;white-space:nowrap">${label}</td><td>${value}</td></tr>`;
}