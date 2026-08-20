import * as React from "react";
import { cn } from "@/lib/utils";

interface ProgressProps extends React.HTMLAttributes<HTMLDivElement> {
  value: number;
  max?: number;
  colorClassName?: string;
}

export function Progress({
  value,
  max = 100,
  colorClassName,
  className,
  ...props
}: ProgressProps) {
  const safeValue = Math.min(Math.max(value, 0), max);
  const percent = max === 0 ? 0 : (safeValue / max) * 100;
  return (
    <div
      role="progressbar"
      aria-valuenow={safeValue}
      aria-valuemin={0}
      aria-valuemax={max}
      className={cn("h-2 w-full overflow-hidden rounded-full bg-slate-100", className)}
      {...props}
    >
      <div
        className={cn(
          "h-full rounded-full bg-primary transition-all duration-500",
          colorClassName
        )}
        style={{ width: `${percent}%` }}
      />
    </div>
  );
}