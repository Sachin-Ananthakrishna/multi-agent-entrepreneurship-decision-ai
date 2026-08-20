import * as React from "react";
import { useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import { ArrowLeft, ArrowRight, Building2, Users, Coins, UtensilsCrossed, Swords, Wallet, CheckCircle2, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { useAnalysis } from "@/context/analysis-context";
import type { BusinessAssessmentRequest } from "@/types/api";
import { fetchCities, fetchCuisines } from "@/lib/api";
import { cn } from "@/lib/utils";

const steps = [
  { id: "location", label: "Business Location", icon: Building2 },
  { id: "size", label: "Restaurant Size", icon: Users },
  { id: "footfall", label: "Expected Customers", icon: Users },
  { id: "pricing", label: "Pricing", icon: Coins },
  { id: "competition", label: "Competition", icon: Swords },
  { id: "investment", label: "Investment", icon: Wallet },
] as const;

type StepId = (typeof steps)[number]["id"];

const cuisineExamples = [
  { name: "Indian", desc: "Classic Indian regional cuisine", example: "Butter chicken, biryani" },
  { name: "Chinese", desc: "Indo-Chinese favourites", example: "Noodles, manchurian" },
  { name: "South Indian", desc: "Dosa, idli, vada", example: "Filter coffee, masala dosa" },
  { name: "North Indian", desc: "Tandoori and curry dishes", example: "Paneer tikka, naan" },
  { name: "Fast Food", desc: "Quick-service burgers and wraps", example: "Burgers, fries" },
];

const competitionOptions = [
  { value: "Low", desc: "Only a few direct competitors nearby", score: "0.3 market risk" },
  { value: "Medium", desc: "Several comparable restaurants in the area", score: "0.6 market risk" },
  { value: "High", desc: "Dense restaurant competition on the same street", score: "1.0 market risk" },
];

interface WizardState {
  city: string;
  cuisine: string;
  capacity: number;
  footfall: number;
  avg_spend: number;
  competition: "Low" | "Medium" | "High";
  investment: number;
}

export function AssessmentPage() {
  const navigate = useNavigate();
  const { runAnalysis, loading } = useAnalysis();

  const [stepIndex, setStepIndex] = React.useState(0);
  const [cities, setCities] = React.useState<string[]>(["Bangalore", "Mumbai", "Delhi", "Hyderabad"]);
  const [cuisines, setCuisines] = React.useState<string[]>(cuisineExamples.map((c) => c.name));
  const [state, setState] = React.useState<WizardState>({
    city: "",
    cuisine: "",
    capacity: 50,
    footfall: 80,
    avg_spend: 250,
    competition: "Medium",
    investment: 1000000,
  });

  React.useEffect(() => {
    fetchCities().then(setCities).catch(() => {});
    fetchCuisines().then(setCuisines).catch(() => {});
  }, []);

  const currentStep = steps[stepIndex];
  const isFirst = stepIndex === 0;
  const isLast = stepIndex === steps.length - 1;

  const update = <K extends keyof WizardState>(key: K, value: WizardState[K]) => {
    setState((prev) => ({ ...prev, [key]: value }));
  };

  const canProceed = () => {
    switch (currentStep.id) {
      case "location":
        return state.city.trim() !== "" && state.cuisine.trim() !== "";
      default:
        return true;
    }
  };

  const handleNext = () => {
    if (isLast) {
      const payload: BusinessAssessmentRequest = {
        capacity: state.capacity,
        avg_spend: state.avg_spend,
        footfall: state.footfall,
        competition: state.competition,
        city: state.city,
        cuisine: state.cuisine,
        investment: state.investment,
      };
      runAnalysis(payload).then(() => navigate("/journey")).catch(() => {});
    } else {
      setStepIndex((i) => Math.min(i + 1, steps.length - 1));
    }
  };

  return (
    <div className="mx-auto max-w-4xl px-4 py-12 sm:px-6 lg:px-8">
      <div className="mb-10 text-center">
        <h1 className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
          Business Assessment
        </h1>
        <p className="mt-3 text-muted">
          Answer a few questions and our AI agents will evaluate your restaurant opportunity.
        </p>
      </div>

      {/* Step progress indicator */}
      <div className="mb-10 flex items-center justify-between gap-2">
        {steps.map((step, index) => {
          const Icon = step.icon;
          const isActive = index === stepIndex;
          const isComplete = index < stepIndex;
          return (
            <div key={step.id} className="flex flex-1 flex-col items-center gap-2">
              <button
                type="button"
                onClick={() => (isComplete || isActive) && setStepIndex(index)}
                disabled={!isComplete && !isActive}
                className={cn(
                  "flex h-10 w-10 items-center justify-center rounded-full border-2 transition-all",
                  isComplete && "border-primary bg-primary text-white",
                  isActive && "border-primary bg-green-50 text-primary",
                  !isComplete && !isActive && "border-border bg-white text-muted"
                )}
                aria-label={`Step ${index + 1}: ${step.label}`}
              >
                {isComplete ? <CheckCircle2 className="h-5 w-5" /> : <Icon className="h-4 w-4" />}
              </button>
              <span className={cn("hidden text-[11px] font-medium sm:block", isActive && "text-primary")}>
                {step.label}
              </span>
            </div>
          );
        })}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={currentStep.id}
          initial={{ opacity: 0, x: 24 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: -24 }}
          transition={{ duration: 0.3 }}
        >
          <Card className="p-8">
            {currentStep.id === "location" && (
              <StepContent title="Where is your business located?" subtitle="Choose your city and cuisine type.">
                <div className="grid gap-4 sm:grid-cols-2">
                  <div>
                    <label htmlFor="city" className="mb-2 block text-sm font-semibold">
                      City
                    </label>
                    <select
                      id="city"
                      value={state.city}
                      onChange={(e) => update("city", e.target.value)}
                      className="w-full rounded-xl border border-border bg-white px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-primary"
                    >
                      <option value="">Select city...</option>
                      {cities.map((city) => (
                        <option key={city} value={city}>{city}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor="cuisine" className="mb-2 block text-sm font-semibold">
                      Cuisine
                    </label>
                    <select
                      id="cuisine"
                      value={state.cuisine}
                      onChange={(e) => update("cuisine", e.target.value)}
                      className="w-full rounded-xl border border-border bg-white px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-primary"
                    >
                      <option value="">Select cuisine...</option>
                      {cuisines.map((cuisine) => (
                        <option key={cuisine} value={cuisine}>{cuisine}</option>
                      ))}
                    </select>
                    <p className="mt-2 text-xs text-muted">
                      Cuisine type affects demand modelling and average ticket size.
                    </p>
                  </div>
                </div>
                <div className="mt-4">
                  <p className="mb-2 text-sm font-medium text-muted">Popular cuisine examples:</p>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {cuisineExamples.slice(0, 4).map((c) => (
                      <button
                        key={c.name}
                        type="button"
                        onClick={() => update("cuisine", c.name)}
                        className={cn(
                          "rounded-xl border p-3 text-left transition-all hover:border-primary hover:bg-green-50/50",
                          state.cuisine === c.name && "border-primary bg-green-50"
                        )}
                      >
                        <span className="text-sm font-semibold">{c.name}</span>
                        <span className="block text-xs text-muted">{c.example}</span>
                      </button>
                    ))}
                  </div>
                </div>
              </StepContent>
            )}

            {currentStep.id === "size" && (
              <StepContent title="How many seats does your restaurant have?" subtitle="Seating capacity is a core driver of monthly revenue.">
                <div className="mt-8 flex items-center gap-6">
                  <div className="text-5xl font-extrabold text-primary">{state.capacity}</div>
                  <div className="flex-1">
                    <input
                      type="range"
                      min={10}
                      max={200}
                      step={5}
                      value={state.capacity}
                      onChange={(e) => update("capacity", Number(e.target.value))}
                      className="w-full accent-primary"
                      aria-label="Seating capacity"
                    />
                    <div className="mt-2 flex justify-between text-xs text-muted">
                      <span>10 seats</span>
                      <span>200 seats</span>
                    </div>
                  </div>
                </div>
                <div className="mt-6 grid gap-3 sm:grid-cols-3">
                  {[20, 50, 100].map((val) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => update("capacity", val)}
                      className={cn(
                        "rounded-xl border p-3 text-center transition-all hover:border-primary hover:bg-green-50/50",
                        state.capacity === val && "border-primary bg-green-50"
                      )}
                    >
                      <span className="text-lg font-bold">{val}</span>
                      <span className="block text-xs text-muted">small bistro</span>
                    </button>
                  ))}
                </div>
              </StepContent>
            )}

            {currentStep.id === "footfall" && (
              <StepContent title="How many customers do you expect per day?" subtitle="Daily footfall drives revenue and operational utilization.">
                <div className="mt-8 flex items-center gap-6">
                  <div className="text-5xl font-extrabold text-primary">{state.footfall}</div>
                  <div className="flex-1">
                    <input
                      type="range"
                      min={20}
                      max={200}
                      step={5}
                      value={state.footfall}
                      onChange={(e) => update("footfall", Number(e.target.value))}
                      className="w-full accent-primary"
                      aria-label="Expected daily footfall"
                    />
                    <div className="mt-2 flex justify-between text-xs text-muted">
                      <span>20/day</span>
                      <span>200/day</span>
                    </div>
                  </div>
                </div>
                <div className="mt-6 grid gap-3 sm:grid-cols-3">
                  {[
                    { val: 40, label: "Quiet neighbourhood", desc: "40/day" },
                    { val: 100, label: "Typical restaurant", desc: "100/day" },
                    { val: 180, label: "High-traffic location", desc: "180/day" },
                  ].map((opt) => (
                    <button
                      key={opt.val}
                      type="button"
                      onClick={() => update("footfall", opt.val)}
                      className={cn(
                        "rounded-xl border p-3 text-center transition-all hover:border-primary hover:bg-green-50/50",
                        state.footfall === opt.val && "border-primary bg-green-50"
                      )}
                    >
                      <span className="text-sm font-semibold">{opt.label}</span>
                      <span className="block text-xs text-muted">{opt.desc}</span>
                    </button>
                  ))}
                </div>
              </StepContent>
            )}

            {currentStep.id === "pricing" && (
              <StepContent title="What is the average spend per customer?" subtitle="Average meal price (₹) per customer visit.">
                <div className="mt-8 flex items-center gap-6">
                  <div className="text-5xl font-extrabold text-primary">₹{state.avg_spend}</div>
                  <div className="flex-1">
                    <input
                      type="range"
                      min={100}
                      max={600}
                      step={10}
                      value={state.avg_spend}
                      onChange={(e) => update("avg_spend", Number(e.target.value))}
                      className="w-full accent-primary"
                      aria-label="Average spend per customer"
                    />
                    <div className="mt-2 flex justify-between text-xs text-muted">
                      <span>₹100</span>
                      <span>₹600</span>
                    </div>
                  </div>
                </div>
                <div className="mt-6 grid gap-3 sm:grid-cols-3">
                  {[
                    { val: 150, label: "Budget", desc: "₹100–200 street food" },
                    { val: 300, label: "Casual Dining", desc: "₹250–400 mid-range" },
                    { val: 500, label: "Premium", desc: "₹450+ fine dining" },
                  ].map((opt) => (
                    <button
                      key={opt.val}
                      type="button"
                      onClick={() => update("avg_spend", opt.val)}
                      className={cn(
                        "rounded-xl border p-3 text-center transition-all hover:border-primary hover:bg-green-50/50",
                        state.avg_spend === opt.val && "border-primary bg-green-50"
                      )}
                    >
                      <span className="text-sm font-semibold">{opt.label}</span>
                      <span className="block text-xs text-muted">{opt.desc}</span>
                    </button>
                  ))}
                </div>
              </StepContent>
            )}

            {currentStep.id === "competition" && (
              <StepContent title="How competitive is your chosen area?" subtitle="Competition level is a key risk factor in the model.">
                <div className="mt-6 grid gap-3 sm:grid-cols-3">
                  {competitionOptions.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => update("competition", opt.value as WizardState["competition"])}
                      className={cn(
                        "rounded-xl border p-4 text-left transition-all hover:border-primary hover:bg-green-50/50",
                        state.competition === opt.value && "border-primary bg-green-50"
                      )}
                    >
                      <span className="text-base font-semibold">{opt.value}</span>
                      <span className="mt-1 block text-xs text-muted">{opt.desc}</span>
                      <span className="mt-2 inline-block rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                        {opt.score}
                      </span>
                    </button>
                  ))}
                </div>
              </StepContent>
            )}

            {currentStep.id === "investment" && (
              <StepContent title="How much are you investing?" subtitle="Total initial investment in ₹ for setup, licence, and operations.">
                <div className="mt-8 flex items-center gap-6">
                  <div className="text-5xl font-extrabold text-primary">
                    ₹{(state.investment / 100000).toFixed(1)}L
                  </div>
                  <div className="flex-1">
                    <input
                      type="range"
                      min={250000}
                      max={10000000}
                      step={250000}
                      value={state.investment}
                      onChange={(e) => update("investment", Number(e.target.value))}
                      className="w-full accent-primary"
                      aria-label="Investment amount"
                    />
                    <div className="mt-2 flex justify-between text-xs text-muted">
                      <span>₹2.5L</span>
                      <span>₹1Cr</span>
                    </div>
                  </div>
                </div>
                <p className="mt-4 rounded-xl bg-slate-50 p-4 text-sm text-muted">
                  We recommend at least ₹5L for a small restaurant. Investment strongly affects
                  ROI and payback calculations.
                </p>
              </StepContent>
            )}
          </Card>
        </motion.div>
      </AnimatePresence>

      {/* Navigation buttons */}
      <div className="mt-8 flex items-center justify-between">
        <Button
          variant="secondary"
          onClick={() => setStepIndex((i) => Math.max(i - 1, 0))}
          disabled={isFirst || loading}
        >
          <ArrowLeft className="h-4 w-4" />
          Back
        </Button>
        <Button onClick={handleNext} disabled={!canProceed() || loading}>
          {loading && <Loader2 className="h-4 w-4 animate-spin" />}
          {isLast ? "Run AI Analysis" : "Continue"}
          {!isLast && <ArrowRight className="h-4 w-4" />}
        </Button>
      </div>
    </div>
  );
}

function StepContent({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <h2 className="text-2xl font-bold tracking-tight text-foreground">{title}</h2>
      <p className="mt-2 text-muted">{subtitle}</p>
      <div className="mt-6">{children}</div>
    </div>
  );
}