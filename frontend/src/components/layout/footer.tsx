import { Sparkles } from "lucide-react";

export function Footer() {
  return (
    <footer className="border-t border-border/70 bg-white">
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="flex flex-col items-start justify-between gap-6 sm:flex-row sm:items-center">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-primary text-white">
              <Sparkles className="h-4 w-4" />
            </span>
            <span className="text-sm font-semibold text-foreground">
              RAMDA Decision Intelligence
            </span>
          </div>
          <p className="text-xs text-muted">
            © {new Date().getFullYear()} RAMDA · AI Entrepreneurial Decision Support Platform
          </p>
        </div>
      </div>
    </footer>
  );
}