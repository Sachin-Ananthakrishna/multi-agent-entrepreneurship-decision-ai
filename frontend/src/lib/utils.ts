import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Format a number as Indian Rupees with separators. */
export function formatINR(value: number, decimals = 0): string {
  return `₹${value.toLocaleString("en-IN", {
    maximumFractionDigits: decimals,
    minimumFractionDigits: decimals,
  })}`;
}

/** Format compact INR (e.g. ₹1.2L, ₹3.4Cr). */
export function formatINRCompact(value: number): string {
  if (Math.abs(value) >= 10000000) {
    return `₹${(value / 10000000).toFixed(2)}Cr`;
  }
  if (Math.abs(value) >= 100000) {
    return `₹${(value / 100000).toFixed(1)}L`;
  }
  if (Math.abs(value) >= 1000) {
    return `₹${(value / 1000).toFixed(1)}K`;
  }
  return `₹${value.toFixed(0)}`;
}

export function formatPercent(value: number, decimals = 1): string {
  return `${(value * 100).toFixed(decimals)}%`;
}

export function formatNumber(value: number, decimals = 2): string {
  return value.toFixed(decimals);
}

/** Convert a risk level string to Tailwind badge classes. */
export function riskBadgeClass(level: string): string {
  const normalized = level.toLowerCase();
  if (normalized.includes("low")) return "badge-success";
  if (normalized.includes("medium")) return "badge-warning";
  return "badge-danger";
}

export function decisionTone(decision: string): "success" | "danger" | "warning" {
  const normalized = decision.toUpperCase();
  if (normalized.includes("INVEST")) return "success";
  if (normalized.includes("NOT")) return "danger";
  return "warning";
}