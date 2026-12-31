import type { Metadata } from "next";
import "./style.css";

export const metadata: Metadata = { title: "ADRIAN claims", description: "Claims assistant for a fictional demo store" };

export default function Layout({ children }: { children: React.ReactNode }) {
  return <html lang="en-IN"><body>{children}</body></html>;
}
