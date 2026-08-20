/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        primary: {
          DEFAULT: "#15803D",
          hover: "#166534",
          light: "#22C55E",
        },
        accent: "#10B981",
        background: "#F8FAFC",
        card: "#FFFFFF",
        border: "#E2E8F0",
        foreground: "#0F172A",
        muted: "#64748B",
        success: "#16A34A",
        warning: "#F59E0B",
        danger: "#DC2626",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
      },
      boxShadow: {
        soft: "0 10px 24px rgba(15, 23, 42, 0.08)",
        softer: "0 4px 12px rgba(15, 23, 42, 0.06)",
        premium: "0 24px 48px -12px rgba(15, 23, 42, 0.15)",
      },
      borderRadius: {
        xl: "0.85rem",
        "2xl": "1.15rem",
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(12px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        "float-slow": {
          "0%, 100%": { transform: "translate(0, 0)" },
          "50%": { transform: "translate(20px, -30px)" },
        },
        "pulse-soft": {
          "0%, 100%": { opacity: "0.5" },
          "50%": { opacity: "1" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.6s ease both",
        "float-slow": "float-slow 10s ease-in-out infinite",
        "pulse-soft": "pulse-soft 3s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
