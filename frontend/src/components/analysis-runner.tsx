import { motion } from "framer-motion";
import { CheckCircle2, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

const agents = [
  { key: "prediction", label: "Prediction Agent" },
  { key: "explainability", label: "Explainability Agent" },
  { key: "simulation", label: "Simulation Agent" },
  { key: "financial", label: "Financial Agent" },
  { key: "risk", label: "Risk Agent" },
  { key: "decision", label: "Decision Agent" },
  { key: "ramda", label: "RAMDA Agent" },
  { key: "strategy", label: "Strategy Agent" },
];

interface AnalysisRunnerProps {
  running?: boolean;
  activeStep?: number;
}

export function AnalysisRunner({ running = true, activeStep = 0 }: AnalysisRunnerProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="rounded-2xl border border-border bg-card p-6 shadow-softer"
    >
      <div className="flex items-center justify-between">
        <h3 className="text-base font-semibold text-foreground">
          Running AI Analysis
        </h3>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-green-50 px-2.5 py-1 text-xs font-semibold text-primary">
          {running ? (
            <>
              <Loader2 className="h-3 w-3 animate-spin" />
              In progress
            </>
          ) : (
            <>
              <CheckCircle2 className="h-3 w-3" />
              Complete
            </>
          )}
        </span>
      </div>

      <ul className="mt-5 space-y-3">
        {agents.map((agent, index) => {
          const isActive = running && index === activeStep;
          const isDone = index < activeStep;
          return (
            <motion.li
              key={agent.key}
              initial={{ opacity: 0, x: -8 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: index * 0.08 }}
              className="flex items-center gap-3"
            >
              <span
                className={cn(
                  "flex h-7 w-7 items-center justify-center rounded-full border-2 transition-all",
                  isDone ? "border-primary bg-primary text-white" : "border-border",
                  isActive && "border-primary bg-green-50 text-primary",
                  !isDone && !isActive && "border-border bg-white text-muted"
                )}
              >
                {isDone ? (
                  <CheckCircle2 className="h-4 w-4" />
                ) : (
                  <Loader2 className={cn("h-3.5 w-3.5", isActive && "animate-spin")} />
                )}
              </span>
              <span className={cn("flex-1 text-sm font-medium", isActive && "text-primary")}>
                {agent.label}
              </span>
              {isActive && <span className="text-xs text-muted">running…</span>}
            </motion.li>
          );
        })}
      </ul>
    </motion.div>
  );
}