/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ['"Instrument Sans Variable"', "ui-sans-serif", "system-ui", "sans-serif"] },
      colors: {
        paper: "#F5F6F7",
        surface: "#FFFFFF",
        ink: { DEFAULT: "#1B2430", soft: "#47525F", faint: "#6E7986" },
        line: { DEFAULT: "#E2E5E9", strong: "#CBD1D8" },
        harbor: { DEFAULT: "#1F5F8B", dark: "#174A6D", tint: "#E7F0F7" },
        flag: { DEFAULT: "#9A5B0B", tint: "#FBF1DD", line: "#EBCF99" },
        ok: { DEFAULT: "#1F6B47", tint: "#E5F3EC" },
        bad: { DEFAULT: "#A12A2A", tint: "#FBEAEA" },
      },
      borderRadius: { DEFAULT: "6px", lg: "10px" },
      boxShadow: { pop: "0 8px 30px rgba(27,36,48,0.14)" },
    },
  },
  plugins: [],
};
