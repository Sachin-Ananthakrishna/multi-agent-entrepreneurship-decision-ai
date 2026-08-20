import * as React from "react";
import type { BusinessAssessmentRequest, BusinessAssessmentResponse } from "@/types/api";
import { analyzeBusiness } from "@/lib/api";

interface AnalysisContextValue {
  result: BusinessAssessmentResponse | null;
  loading: boolean;
  error: string | null;
  runAnalysis: (inputs: BusinessAssessmentRequest) => Promise<BusinessAssessmentResponse>;
  clear: () => void;
}

const AnalysisContext = React.createContext<AnalysisContextValue | undefined>(undefined);

export function AnalysisProvider({ children }: { children: React.ReactNode }) {
  const [result, setResult] = React.useState<BusinessAssessmentResponse | null>(null);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  const runAnalysis = React.useCallback(async (inputs: BusinessAssessmentRequest) => {
    setLoading(true);
    setError(null);
    try {
      const response = await analyzeBusiness(inputs);
      setResult(response);
      return response;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Analysis failed";
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }
  }, []);

  const clear = React.useCallback(() => {
    setResult(null);
    setError(null);
    setLoading(false);
  }, []);

  const value = React.useMemo(
    () => ({ result, loading, error, runAnalysis, clear }),
    [result, loading, error, runAnalysis, clear]
  );

  return <AnalysisContext.Provider value={value}>{children}</AnalysisContext.Provider>;
}

export function useAnalysis() {
  const context = React.useContext(AnalysisContext);
  if (!context) {
    throw new Error("useAnalysis must be used within AnalysisProvider");
  }
  return context;
}