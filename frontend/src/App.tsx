import { lazy, Suspense } from "react";
import { Routes, Route } from "react-router-dom";
import { AppLayout } from "@/components/layout/app-layout";
import { AnalysisProvider } from "@/context/analysis-context";

// Lazy-loaded pages for code splitting
const LandingPage = lazy(() => import("@/pages/landing").then((m) => ({ default: m.LandingPage })));
const AssessmentPage = lazy(() => import("@/pages/assessment").then((m) => ({ default: m.AssessmentPage })));
const ExecutiveSummaryPage = lazy(() => import("@/pages/executive-summary").then((m) => ({ default: m.ExecutiveSummaryPage })));
const DecisionJourneyPage = lazy(() => import("@/pages/decision-journey").then((m) => ({ default: m.DecisionJourneyPage })));
const AnalyticsPage = lazy(() => import("@/pages/analytics").then((m) => ({ default: m.AnalyticsPage })));
const ReportsPage = lazy(() => import("@/pages/reports").then((m) => ({ default: m.ReportsPage })));
const AboutPage = lazy(() => import("@/pages/about").then((m) => ({ default: m.AboutPage })));

function PageLoader() {
  return (
    <div className="flex min-h-[50vh] items-center justify-center">
      <div className="h-8 w-8 animate-spin rounded-full border-2 border-primary border-t-transparent" />
    </div>
  );
}

export default function App() {
  return (
    <AnalysisProvider>
      <Suspense fallback={<PageLoader />}>
        <Routes>
          <Route element={<AppLayout />}>
            <Route path="/" element={<LandingPage />} />
            <Route path="/assessment" element={<AssessmentPage />} />
            <Route path="/summary" element={<ExecutiveSummaryPage />} />
            <Route path="/journey" element={<DecisionJourneyPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/about" element={<AboutPage />} />
            <Route path="*" element={<LandingPage />} />
          </Route>
        </Routes>
      </Suspense>
    </AnalysisProvider>
  );
}