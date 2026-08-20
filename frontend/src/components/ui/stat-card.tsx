import * as React from "react";
import { cn } from "@/lib/utils";
import { Card } from "@/components/ui/card";
import type { LucideIcon } from "lucide-react";

interface StatCardProps extends React.HTMLAttributes<HTMLDivElement> {
  label: string;
  value: string;
  subtext?: string;
  icon?: LucideIcon;
  iconClassName?: string;
  valueClassName?: string;
  delay?: number;
}

export function StatCard({
  label,
  value,
  subtext,
  icon: Icon,
  iconClassName,
  valueClassName,
  className,
  ...props
}: StatCardProps) {
  return (
    <Card
      className={cn(
        "group relative overflow-hidden p-5 transition-all duration-300 hover:-translate-y-0.5 hover:shadow-soft",
        className
      )}
      {...props}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-muted">
          {label}
        </span>
        {Icon && (
          <span
            className={cn(
              "flex h-8 w-8 items-center justify-center rounded-lg bg-green-50 text-primary transition-transform duration-300 group-hover:scale-110",
              iconClassName
            )}
          >
            <Icon className="h-4 w-4" />
          </span>
        )}
      </div>
      <div className={cn("mt-2 text-2xl font-bold tracking-tight", valueClassName)}>
        {value}
      </div>
      {subtext && <p className="mt-1 text-xs text-muted">{subtext}</p>}
    </Card>
  );
}