import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import { ArrowRight, PlayCircle, Sparkles, Brain, LineChart, ShieldCheck, GitBranch } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

const features = [
  { icon: Brain, title: "Prediction Agent", description: "Revenue and success probability forecasts from trained ML models." },
  { icon: LineChart, title: "Monte Carlo Simulation", description: "1,000+ profit scenarios to quantify uncertainty and risk." },
  { icon: ShieldCheck, title: "Explainable AI", description: "SHAP-based transparency into every prediction driver." },
  { icon: GitBranch, title: "RAMDA Algorithm", description: "A unified investment score combining profit, success, and risk." },
];

export function LandingPage() {
  return (
    <div className="relative overflow-hidden">
      <div className="pointer-events-none absolute inset-0 -z-10">
        <div className="absolute -top-32 -left-32 h-96 w-96 rounded-full bg-green-100/60 blur-3xl animate-float-slow" />
        <div className="absolute top-1/3 -right-32 h-96 w-96 rounded-full bg-emerald-100/60 blur-3xl animate-float-slow" />
        <div className="absolute bottom-0 left-1/3 h-80 w-80 rounded-full bg-teal-100/50 blur-3xl animate-float-slow" />
      </div>

      <section className="mx-auto max-w-7xl px-4 pt-20 pb-16 sm:px-6 lg:px-8 lg:pt-28">
        <div className="mx-auto max-w-3xl text-center">
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}>
            <span className="inline-flex items-center gap-2 rounded-full border border-border bg-white px-4 py-1.5 text-xs font-semibold text-primary shadow-softer">
              <Sparkles className="h-3.5 w-3.5" />
              AI Entrepreneurial Decision Support Platform
            </span>
          </motion.div>

          <motion.h1
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.1 }}
            className="mt-6 text-4xl font-extrabold tracking-tight text-foreground sm:text-5xl lg:text-6xl"
          >
            Evaluate business opportunities
            <span className="block bg-gradient-to-r from-primary to-accent bg-clip-text text-transparent">
              before you invest.
            </span>
          </motion.h1>

          <motion.p
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.2 }}
            className="mt-6 text-lg leading-relaxed text-muted"
          >
            Use Artificial Intelligence, Explainable AI, Monte Carlo Simulation and the
            RAMDA algorithm to evaluate business opportunities before investing.
          </motion.p>

          <motion.div
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.3 }}
            className="mt-10 flex flex-col items-center justify-center gap-4 sm:flex-row"
          >
            <Link to="/assessment">
              <Button size="lg" className="w-full sm:w-auto">
                Start Business Assessment
                <ArrowRight className="h-4 w-4" />
              </Button>
            </Link>
            <Link to="/journey">
              <Button variant="secondary" size="lg" className="w-full sm:w-auto">
                <PlayCircle className="h-4 w-4" />
                View Demo
              </Button>
            </Link>
            <Link to="/about">
              <Button variant="ghost" size="lg" className="w-full sm:w-auto">
                About RAMDA
              </Button>
            </Link>
          </motion.div>
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 pb-20 sm:px-6 lg:px-8">
        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          {features.map((feature, index) => (
            <motion.div
              key={feature.title}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.5, delay: index * 0.1 }}
            >
              <Card className="h-full p-6 transition-all duration-300 hover:-translate-y-1 hover:shadow-soft">
                <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-green-50 text-primary">
                  <feature.icon className="h-5 w-5" />
                </span>
                <h3 className="mt-4 text-base font-semibold">{feature.title}</h3>
                <p className="mt-2 text-sm leading-relaxed text-muted">{feature.description}</p>
              </Card>
            </motion.div>
          ))}
        </div>
      </section>

      <section className="mx-auto max-w-7xl px-4 pb-24 sm:px-6 lg:px-8">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.6 }}
          className="rounded-3xl bg-gradient-to-br from-primary to-accent p-10 text-center text-white shadow-premium sm:p-16"
        >
          <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">
            Ready to make a data-driven decision?
          </h2>
          <p className="mx-auto mt-4 max-w-xl text-white/80">
            Run a full AI assessment of your restaurant business in under two minutes.
          </p>
          <Link to="/assessment" className="mt-8 inline-block">
            <Button size="lg" className="bg-white text-primary hover:bg-white/90 hover:shadow-premium">
              Start Assessment
              <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </motion.div>
      </section>
    </div>
  );
}