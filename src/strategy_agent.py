from __future__ import annotations

from typing import Dict


class StrategyAgent:
    """Generate deterministic business strategies from agent outputs."""

    def generate_strategy(
        self,
        *,
        expected_profit: float,
        roi: float,
        risk_level: str,
        risk_score: float,
        final_decision: str,
        competition: str,
        avg_spend: float,
        success_probability: float,
        capacity: int,
        footfall: int,
    ) -> Dict[str, str]:
        profit_value = float(expected_profit)
        roi_value = float(roi)
        success_value = float(success_probability)
        risk_value = float(risk_score)
        competition_label = str(competition).strip().lower()
        risk_label = str(risk_level).strip().lower()
        decision_label = str(final_decision).strip().upper()

        def _variant_index(*values: float, size: int) -> int:
            score = int(sum(values))
            return score % max(size, 1)

        metric_suffix = (
            f"(roi={roi_value:.1f}%, risk={risk_value:.2f}, success_prob={success_value:.2f})."
        )

        high_risk = risk_value >= 0.7 or risk_label == "high risk"
        high_roi_low_risk = roi_value >= 25 and risk_value <= 0.4

        if avg_spend < 150:
            pricing_options = [
                "Introduce value bundles and modest price testing to lift spend per customer without hurting demand",
                "Use tiered combos and add-on upgrades to raise ticket size while protecting volume",
            ]
            if success_value >= 0.7 and roi_value >= 15:
                pricing_options.append(
                    "Introduce premium pricing tiers or combo offers to increase revenue per customer"
                )
            pricing_base = pricing_options[_variant_index(avg_spend, roi_value, size=len(pricing_options))]
        elif avg_spend > 400:
            pricing_options = [
                "Maintain premium pricing but ensure value perception through quality and branding",
                "Keep premium positioning and reinforce value with signature items and service consistency",
            ]
            if competition_label == "high":
                pricing_options.append(
                    "Maintain premium pricing but add value cues and signature items to defend against competition"
                )
            pricing_base = pricing_options[_variant_index(avg_spend, risk_value * 10, size=len(pricing_options))]
        else:
            pricing_options = [
                "Use balanced pricing with occasional promotions to optimize revenue",
                "Keep core pricing stable and use targeted offers to lift off-peak demand",
            ]
            pricing_base = pricing_options[_variant_index(roi_value, success_value * 100, size=len(pricing_options))]
        pricing_strategy = f"{pricing_base}. {metric_suffix}"

        if competition_label == "high":
            branding_options = [
                "Focus on strong brand differentiation and unique identity to stand out in a crowded market",
                "Strengthen brand positioning and build a distinct identity to overcome heavy competition",
            ]
            branding_base = branding_options[_variant_index(success_value * 100, size=len(branding_options))]
        elif competition_label == "medium":
            branding_options = [
                "Develop a clear brand positioning to compete effectively",
                "Clarify brand promise and keep messaging consistent across channels",
            ]
            branding_base = branding_options[_variant_index(roi_value, size=len(branding_options))]
        else:
            branding_options = [
                "Leverage local branding and customer loyalty programs to dominate the niche",
                "Build neighborhood loyalty through community partnerships and repeat-visit incentives",
            ]
            branding_base = branding_options[_variant_index(success_value * 10, size=len(branding_options))]
        branding_strategy = f"{branding_base}. {metric_suffix}"

        if success_value < 0.6 or roi_value < 15:
            promotional_options = [
                "Increase marketing efforts through discounts, ads, and awareness campaigns focused on demand creation",
                "Boost visibility with targeted local ads and limited-time offers to lift traffic",
            ]
            promotional_base = promotional_options[_variant_index(roi_value, size=len(promotional_options))]
        elif success_value > 0.9 and roi_value > 20:
            promotional_options = [
                "Leverage strong demand with targeted promotions and referral programs",
                "Use loyalty and referral programs to convert high intent into repeat visits",
            ]
            promotional_base = promotional_options[_variant_index(success_value * 100, size=len(promotional_options))]
        else:
            promotional_options = [
                "Use balanced marketing strategies combining digital and offline channels",
                "Maintain steady marketing with seasonal campaigns and localized offers",
            ]
            promotional_base = promotional_options[_variant_index(avg_spend, size=len(promotional_options))]
        promotional_strategy = f"{promotional_base}. {metric_suffix}"

        if competition_label == "high" or risk_value > 0.6:
            differentiation_options = [
                "Focus on niche targeting, unique offerings, and superior customer experience",
                "Build signature menu items and service rituals to separate from competitors",
            ]
            differentiation_base = differentiation_options[
                _variant_index(risk_value * 100, size=len(differentiation_options))
            ]
        elif risk_label == "low risk" and roi_value > 25:
            differentiation_base = (
                "Maintain service quality and invest in premium experiences to reinforce differentiation"
            )
        else:
            differentiation_base = (
                "Maintain service quality and explore minor differentiation opportunities"
            )
        differentiation_strategy = f"{differentiation_base}. {metric_suffix}"

        if decision_label == "DO NOT INVEST":
            expansion_base = (
                "Do not expand. Focus on stabilizing unit economics and risk drivers before growth."
            )
        elif high_risk:
            expansion_base = (
                "High risk detected. Pause expansion and prioritize unit economics, cash buffer, and stability."
            )
        elif high_roi_low_risk and success_value > 0.8:
            expansion_base = (
                "Strong expansion opportunity. Consider scaling operations or opening new locations."
            )
        elif roi_value > 15:
            expansion_base = "Moderate growth potential. Expand cautiously with controlled investments."
        else:
            expansion_base = "Focus on stabilizing operations before expansion."
        expansion_strategy = f"{expansion_base} {metric_suffix}"

        safe_capacity = max(int(capacity), 1)
        utilization = float(footfall) / float(safe_capacity)
        utilization = min(utilization, 1.5)
        if utilization > 0.9:
            operational_base = (
                "High utilization detected. Consider increasing capacity or optimizing operations."
            )
        elif utilization < 0.5:
            operational_base = "Low utilization detected. Improve demand generation and marketing."
        else:
            operational_base = "Operational utilization is balanced."
        operational_insight = f"{operational_base} (utilization={utilization:.2f}, capacity={capacity})."

        if success_value > 0.9 and risk_value < 0.4:
            strategy_confidence = "High"
        elif success_value > 0.7:
            strategy_confidence = "Medium"
        else:
            strategy_confidence = "Low"

        if decision_label == "DO NOT INVEST" and high_risk:
            strategic_summary = (
                "High risk and weak decision signals suggest a defensive posture until stability improves."
            )
        elif high_roi_low_risk and decision_label == "INVEST":
            strategic_summary = (
                "Strong profitability with low risk supports an aggressive growth stance."
            )
        elif decision_label == "INVEST":
            strategic_summary = "Positive decision outlook with manageable risk; prioritize controlled scaling."
        else:
            strategic_summary = "Decision outlook is weak; focus on improving unit economics and demand."
        strategic_summary = f"{strategic_summary} {metric_suffix}"

        if decision_label == "INVEST" and high_roi_low_risk:
            action_priority = "Scale Immediately"
        elif decision_label == "INVEST":
            action_priority = "Controlled Expansion"
        elif high_risk or success_value < 0.6:
            action_priority = "Re-evaluate"
        else:
            action_priority = "Optimize"

        return {
            "pricing_strategy": pricing_strategy,
            "branding_strategy": branding_strategy,
            "promotional_strategy": promotional_strategy,
            "differentiation_strategy": differentiation_strategy,
            "expansion_strategy": expansion_strategy,
            "operational_insight": operational_insight,
            "strategy_confidence": strategy_confidence,
            "strategic_summary": strategic_summary,
            "action_priority": action_priority,
        }
