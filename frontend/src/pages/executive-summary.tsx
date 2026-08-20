import * as React from "react";
import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { TrendingUp, Wallet, Percent, ShieldAlert, Gauge, CheckCircle2, XCircle, Landmark, Activity, Clock, Target } from "lucide-react";
import { StatCard } from "@/components/ui/stat-card";
import { Badge } from "@/components/ui/badge";
import { useAnalysis } from "@/context/analysis-context";
import { formatINR, formatINRCompact, formatPercent, formatNumber, decisionTone } from "@/lib/utils";

export function ExecutiveSummaryPage() {
  const { result } = useAnalysis();

  if (!result) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-20 text-center">
        <h2 className="text-2xl font-bold tracking-tight">No assessment yet</h2>
        <p className="mt-3 text-muted">Run a business assessment to see your executive summary.</p>
        <Link to="/assessment" className="mt-6 inline-block">
          <span className="rounded-xl bg-primary px-6 py-3 text-sm font-semibold text-white shadow-soft hover:bg-primary-hover">
            Start Assessment
          </span>
        </Link>
      </div>
    );
  }

  const { executive, input, ramda, prediction } = result;
  const isInvest = executive.decision === "INVEST";
  const tone = decisionTone(executive.decision);

  return (
    <div className="mx-auto max-w-7xl px-4 py-10 sm:px-6 lg:px-8">
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="mb-8 flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center"
      >
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">Executive Summary</h1>
          <p className="mt-2 text-muted">
            AI-powered decision for {input.cuisine} restaurant in {input.city}.
          </p>
        </div>
        <Badge
          variant={isInvest ? "success" : "danger"}
          className="px-4 py-2 text-sm"
        >
          {isInvest ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
          {executive.decision}
        </Badge>
      </motion.div>

      {/* Hero Decision Card */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.1 }}
        className={`mb-10 rounded-3xl p-8 shadow-premium sm:p-10 ${
          isInvest
            ? "bg-gradient-to-br from-primary to-primary-hover text-white"
            : "bg-gradient-to-br from-danger to-red-800 text-white"
        }`}
      >
        <div className="flex flex-col items-start justify-between gap-6 sm:flex-row sm:items-center">
          <div>
            <p className="text-sm font-medium text-white/70">Final Recommendation</p>
            <h2 className="mt-2 text-4xl font-extrabold tracking-tight sm:text-5xl">
              {executive.decision}
            </h2>
            <p className="mt-3 text-sm text-white/80">
              Confidence: {executive.confidence}
            </p>
          </div>
          <div className="text-left sm:text-right">
            <p className="text-sm font-medium text-white/70">RAMDA Score</p>
            <div className="mt-1 text-5xl font-extrabold tracking-tight">
              {formatNumber(executive.ramda_score, 3)}
            </div>
            <div className="mt-3">
              <Badge variant="outline" className="bg-white/20 text-white">
                <Gauge className="h-3 w-3" />
                Decision Score: {formatNumber(executive.decision_score, 2)}
              </Badge>
            </div>
          </div>
        </div>
      </motion.div>

      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        <StatCard
          label="Predicted Revenue"
          value={formatINRCompact(executive.predicted_revenue)}
          subtext="Monthly revenue"
          icon={TrendingUp}
        />
        <StatCard
          label="Expected Profit"
          value={formatINRCompact(executive.expected_profit)}
          subtext="Mean monthly profit"
          icon={Wallet}
        />
        <StatCard
          label="ROI"
          value={`${formatNumber(executive.roi, 2)}%`}
          subtext="Return on investment"
          icon={Percent}
        />
        <StatCard
          label="Success Probability"
          value={formatPercent(executive.success_probability)}
          subtext="Model + simulation based"
          icon={Target}
        />
        <StatCard
          label="Risk Score"
          value={formatNumber(executive.risk_score, 2)}
          subtext={executive.risk_level}
          icon={ShieldAlert}
          valueClassName={executive.risk_score > 0.6 ? "text-danger" : executive.risk_score > 0.4 ? "text-warning" : "text-success"}
        />
        <StatCard
          label="Risk Level"
          value={executive.risk_level}
          subtext={`Score: ${formatNumber(executive.risk_score, 2)}`}
          icon={Gauge}
        />
        <StatCard
          label="Confidence"
          value={executive.confidence}
          subtext={`RAMDA ${formatNumber(executive.ramda_score, 3)}`}
          icon={Activity}
        />
        <StatCard
          label="Payback Period"
          value={`${formatNumber(executive.payback_period, 1)} yrs`}
          subtext="Based on annual profit"
          icon={Clock}
        />
      </div>

      {/* Business Summary */}
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.2 }}
        className="mt-10 rounded-2xl border border-border bg-card p-6 shadow-softer sm:p-8"
      >
        <h3 className="text-lg font-semibold text-foreground">Business Summary</h3>
        <p className="mt-4 leading-relaxed text-muted">
          This {input.cuisine.toLowerCase()} restaurant in {input.city} with {input.capacity} seats
          and an expected daily footfall of {input.footfall} customers at an average spend of
          ₹{input.avg_spend.toLocaleString("en-IN")} per customer is projected to generate
          approximately {formatINR(executive.predicted_revenue)} in monthly revenue.
          After costs of {formatINR(executive.total_cost)}, the expected monthly profit is{" "}
          {formatINR(executive.expected_profit)}, yielding an ROI of {formatNumber(executive.roi, 2)}%.
          The RAMDA algorithm rates this opportunity at {formatNumber(executive.ramda_score, 3)}{" "}
          with a confidence level of {executive.confidence}, leading to a{" "}
          <strong className={isInvest ? "text-success" : "text-danger"}>{executive.decision}</strong>{" "}
          recommendation.
        </p>
      </motion.div>
    </div>
  );
}