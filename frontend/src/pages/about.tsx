import { motion } from "framer-motion";
import { Brain, LineChart, ShieldCheck, Sparkles, Scale, Gauge, Compass, Wallet } from "lucide-react";
import { Card } from "@/components/ui/card";

const agents = [
  { icon: Brain, name: "Prediction Agent", desc: "Forecasts monthly revenue and success probability using trained Random Forest models." },
  { icon: Sparkles, name: "Explainability Agent", desc: "Uses SHAP to reveal exactly which features drive each prediction." },
  { icon: LineChart, name: "Simulation Agent", desc: "Runs 1,000 Monte Carlo scenarios to quantify profit uncertainty." },
  { icon: Wallet, name: "Financial Agent", desc: "Computes cost structure, ROI, and payback period." },
  { icon: ShieldCheck, name: "Risk Agent", desc: "Decomposes risk into financial, market, and operational components." },
  { icon: Scale, name: "Decision Agent", desc: "Synthesizes criteria using AHP weights and TOPSIS distance." },
  { icon: Gauge, name: "RAMDA Agent", desc: "Produces the final investment score and INVEST / DO NOT INVEST signal." },
  { icon: Compass, name: "Strategy Agent", desc: "Generates actionable pricing, branding, promotion, and expansion strategies." },
];

export function AboutPage() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6 lg:px-8">
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="mb-12 text-center"
      >
        <h1 className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
          About RAMDA
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-muted">
          RAMDA (Risk-Adjusted Multi-Agent Decision Algorithm) is a research-grade
          AI system that combines machine learning, Monte Carlo simulation, and
          multi-criteria decision analysis to help entrepreneurs evaluate business
          opportunities before investing.
        </p>
      </motion.div>

      <div className="mb-12 rounded-3xl bg-gradient-to-br from-primary to-primary-hover p-8 text-white shadow-premium sm:p-10">
        <h2 className="text-xl font-bold tracking-tight">The RAMDA Equation</h2>
        <p className="mt-4 font-mono text-lg sm:text-xl">
          RAMDA = (E_norm × P_success × C) / (1 + λ × Var_norm)
        </p>
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <p className="text-xs text-white/60">E_norm</p>
            <p className="mt-1 text-sm font-semibold">Normalized expected profit</p>
          </div>
          <div>
            <p className="text-xs text-white/60">P_success</p>
            <p className="mt-1 text-sm font-semibold">Model success probability</p>
          </div>
          <div>
            <p className="text-xs text-white/60">C</p>
            <p className="mt-1 text-sm font-semibold">TOPSIS decision score</p>
          </div>
          <div>
            <p className="text-xs text-white/60">λ × Var_norm</p>
            <p className="mt-1 text-sm font-semibold">Risk penalty from variance</p>
          </div>
        </div>
      </div>

      <h2 className="mb-6 text-2xl font-bold tracking-tight text-foreground">
        The Eight AI Agents
      </h2>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {agents.map((agent, index) => (
          <motion.div
            key={agent.name}
            initial={{ opacity: 0, y: 12 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.4, delay: index * 0.05 }}
          >
            <Card className="h-full p-5 transition-all duration-300 hover:-translate-y-0.5 hover:shadow-soft">
              <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-green-50 text-primary">
                <agent.icon className="h-4.5 w-4.5" />
              </span>
              <h3 className="mt-3 text-sm font-semibold text-foreground">{agent.name}</h3>
              <p className="mt-2 text-xs leading-relaxed text-muted">{agent.desc}</p>
            </Card>
          </motion.div>
        ))}
      </div>
    </div>
  );
}