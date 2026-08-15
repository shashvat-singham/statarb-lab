import type {Metadata} from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Stat Arb Lab — cointegration, Kalman hedging, and deflated Sharpe ratios",
  description:
    "Every pair on a crypto board tested for cointegration on Engle-Granger critical values, traded with a causal Kalman hedge ratio, walked forward, then deflated by the number of configurations searched."
};

export default function RootLayout({children}: {children: React.ReactNode}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
