import animate from "tailwindcss-animate";

const c = (name) => `hsl(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Inter Variable"', "Inter", '"Segoe UI"', "system-ui", "sans-serif"],
        mono: ['"Cascadia Code"', "Consolas", "ui-monospace", "monospace"],
      },
      colors: {
        background: c("background"),
        foreground: c("foreground"),
        surface: c("surface"),
        "surface-2": c("surface-2"),
        border: c("border"),
        input: c("input"),
        ring: c("ring"),
        muted: { DEFAULT: c("muted"), foreground: c("muted-foreground") },
        primary: { DEFAULT: c("primary"), foreground: c("primary-foreground") },
        accent: { DEFAULT: c("accent"), foreground: c("accent-foreground") },
        success: c("success"),
        warning: c("warning"),
        danger: c("danger"),
        m11: c("m11"),
        m26: c("m26"),
        truth: c("truth"),
      },
      borderRadius: { xl: "0.9rem", lg: "0.7rem", md: "0.5rem" },
      boxShadow: {
        card: "0 1px 0 0 hsl(var(--highlight) / 0.04) inset, 0 1px 2px hsl(var(--shadow) / 0.25)",
        glow: "0 0 0 1px hsl(var(--primary) / 0.35), 0 0 24px -6px hsl(var(--primary) / 0.45)",
      },
      keyframes: {
        "fade-up": { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
        pulseDot: { "0%,100%": { opacity: "1" }, "50%": { opacity: "0.35" } },
      },
      animation: { "fade-up": "fade-up 0.28s ease-out both", "pulse-dot": "pulseDot 1.4s ease-in-out infinite" },
    },
  },
  plugins: [animate],
};
