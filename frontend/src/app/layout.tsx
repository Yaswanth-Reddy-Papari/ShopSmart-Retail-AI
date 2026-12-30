import type { Metadata } from "next";
import "./globals.css";
import { ThemeProvider } from "@/components/ThemeProvider";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "ShopSmart Retail — AI Product Classification & Catalog Intelligence",
  description:
    "Enterprise dark-glass AI e-commerce product category classification and catalog intelligence platform.",
};

// Pre-hydration inline script prevents theme FOUC on refresh
const THEME_INIT_SCRIPT = `
(function() {
  try {
    var allowed = ['midnight-amethyst','midnight-nitro','crimson-forest','amber-royale','velvet-gold'];
    var saved = localStorage.getItem('shopsmart-theme-id');
    var theme = allowed.indexOf(saved) !== -1 ? saved : 'midnight-amethyst';
    document.documentElement.setAttribute('data-theme', theme);
  } catch (e) {
    document.documentElement.setAttribute('data-theme', 'midnight-amethyst');
  }
})();
`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" data-theme="midnight-amethyst" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body>
        <ThemeProvider>
          <AppShell>{children}</AppShell>
        </ThemeProvider>
      </body>
    </html>
  );
}
