/** Wire types that mirror the FastAPI response models (backend/schemas.py). */

export interface BusinessAssessmentRequest {
  capacity: number;
  avg_spend: number;
  footfall: number;
  competition: "Low" | "Medium" | "High";
  city: string;
  cuisine: string;
  investment: number;
}

export interface TopFeature {
  feature: string;
  shap_value: number;
  impact: "Positive" | "Negative";
}

export interface RevenueExplanation {
  prediction: number;
  top_features: TopFeature[];
  explainer_type: string;
  feature_count: number;
}

export interface SuccessExplanation {
  prediction: number;
  top_features: TopFeature[];
  explainer_type: string;
  feature_count: number;
}

export interface ExplanationOutput {
  revenue: RevenueExplanation;
  success: SuccessExplanation;
  text_explanation: string;
}

export interface VoteSummary {
  total_trees: number;
  success_votes: number;
  failure_votes: number;
  success_probability: number;
}

export interface RevenueSample {
  Footfall_per_Day: number;
  "Revenue (Raw)": number;
  "Revenue (Smoothed)": number;
  "Success Probability (Raw)": number;
  "Success Probability (Smoothed)": number;
}

export interface PredictionOutput {
  location_category: string;
  raw_predicted_revenue: number;
  model_success_probability: number;
  vote_summary: VoteSummary;
  raw_success_vote_probability: number;
  sensitivity: RevenueSample[];
  predicted_revenue: number;
  success_probability: number;
  predicted_revenue_in_inr: number;
}

export interface SimulationOutput {
  expected_profit: number;
  variance: number;
  std_dev: number;
  profit_probability: number;
  normalized_variance: number;
  normalized_std_dev: number;
  num_simulations: number;
  histogram_bins: number[];
  histogram_counts: number[];
}

export interface FinancialOutput {
  total_cost: number;
  fixed_cost: number;
  variable_cost: number;
  roi: number;
  payback_period: number;
  annual_profit: number;
}

export interface RiskOutput {
  financial_risk: number;
  market_risk: number;
  operational_risk: number;
  risk_score: number;
  risk_level: string;
}

export interface DecisionOutput {
  profit_norm: number;
  demand_norm: number;
  competition_norm: number;
  risk_norm: number;
  weights: number[];
  D_plus: number;
  D_minus: number;
  decision_score: number;
  decision: string;
}

export interface RAMDAOutput {
  expected_profit: number;
  profit_norm: number;
  success_probability: number;
  decision_score: number;
  variance: number;
  normalized_variance: number;
  lambda_used: number;
  ramda_score: number;
  decision: string;
  confidence: string;
  E_norm: number;
  Var_norm: number;
}

export interface StrategyOutput {
  pricing_strategy: string;
  pricing_reason: string;
  branding_strategy: string;
  branding_reason: string;
  promotional_strategy: string;
  promotional_reason: string;
  differentiation_strategy: string;
  differentiation_reason: string;
  expansion_strategy: string;
  expansion_reason: string;
  operational_insight: string;
  strategy_confidence: string;
  strategic_summary: string;
  action_priority: string;
}

export interface ExecutiveSummary {
  decision: string;
  ramda_score: number;
  predicted_revenue: number;
  expected_profit: number;
  roi: number;
  success_probability: number;
  risk_score: number;
  risk_level: string;
  confidence: string;
  payback_period: number;
  decision_score: number;
  total_cost: number;
  profit_probability: number;
  utilization: number;
}

export interface BusinessAssessmentResponse {
  input: BusinessAssessmentRequest;
  prediction: PredictionOutput;
  simulation: SimulationOutput;
  financial: FinancialOutput;
  risk: RiskOutput;
  decision: DecisionOutput;
  ramda: RAMDAOutput;
  strategy: StrategyOutput;
  explainability: ExplanationOutput;
  executive: ExecutiveSummary;
}