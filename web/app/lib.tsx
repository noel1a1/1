"use client";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { Icon, IconName } from "./icons";

export type Me = { name: string; role: "customer" | "reviewer" | "manager"; company: string; notice: string | null };

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function api<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const form = body instanceof FormData;
  let answer: Response;
  try {
    answer = await fetch(`/api/${path}`, {
      method,
      headers: { "X-ADRIAN": "1", ...(body && !form ? { "Content-Type": "application/json" } : {}) },
      body: form ? body : body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "ADRIAN can't be reached. Check that it is running.");
  }
  const data = await answer.json().catch(() => ({}));
  if (!answer.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "That did not work. Please check what you entered.";
    throw new ApiError(answer.status, detail);
  }
  return data as T;
}

export const HOME = { customer: "/chat", reviewer: "/review", manager: "/manage" } as const;

/** The signed-in person, or a trip to the sign-in page. */
export function useMe(allowed: Me["role"][]) {
  const router = useRouter();
  const [me, setMe] = useState<Me | null>(null);
  const load = useCallback(() => {
    api<Me>("me").then((who) => {
      if (allowed.includes(who.role)) setMe(who); else router.replace(HOME[who.role]);
    }).catch(() => router.replace("/"));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [router]);
  useEffect(load, [load]);
  return { me, reload: load };
}

/** Runs `load` now and then every `ms` while the page is visible. */
export function usePolling(load: () => void, ms: number | null) {
  useEffect(() => {
    load();
    if (ms === null) return;
    const timer = setInterval(() => { if (!document.hidden) load(); }, ms);
    return () => clearInterval(timer);
  }, [load, ms]);
}

export function Logo() {
  return (
    <svg className="logo" viewBox="0 0 42 42" aria-hidden="true">
      <path d="M4 14L21 5l17 9v15l-17 9-17-9z" fill="#4da3ff" /><path d="M4 14l17 9 17-9M21 23v15" stroke="#0a2143" strokeWidth="2.600" fill="none" />
    </svg>
  );
}

/** A person's first letter in a circle, coloured by role. */
export function Face({ name, role }: { name: string; role: string }) {
  return <span className={`face ${role}`} aria-hidden="true">{name[0]}</span>;
}

const PLACES: Record<Me["role"], [string, string, IconName][]> = {
  customer: [["/chat", "Claims", "chat"]],
  reviewer: [["/review", "Cases", "cases"]],
  manager: [["/manage", "Console", "console"], ["/review", "Cases", "cases"]],
};

export function Shell({ me, children }: { me: Me; children: React.ReactNode }) {
  const router = useRouter(), path = usePathname();
  const leave = async () => { await api("sign-out", "POST").catch(() => null); router.replace("/"); };
  const hour = new Date().getHours();
  return (
    <div className="app">
      <nav className="rail" aria-label="Main">
        <Logo />
        {PLACES[me.role].map(([to, label, icon]) => (
          <a key={to} href={to} className={path.startsWith(to) ? "here" : ""} aria-current={path.startsWith(to) ? "page" : undefined}><Icon name={icon} />{label}</a>))}
        <button onClick={leave}><Icon name="out" />Sign out</button>
      </nav>
      <div className="inside">
        <header className="top">
          <p>Good {hour < 12 ? "morning" : hour < 17 ? "afternoon" : "evening"}, <b>{me.name[0].toUpperCase() + me.name.slice(1)}</b></p>
          <span className="chip">{me.company} · {me.role}</span><Face name={me.name} role={me.role} />
        </header>
        <main>{children}</main>
        <footer>Claims by ADRIAN. {me.company} is a fictional demo store. Customers, orders and refunds are invented, and no money moves. Product photos: Amazon Berkeley Objects, CC BY 4.0.</footer>
      </div>
    </div>
  );
}

/** One number on a bright tile. Colours only tell tiles apart. */
export function Tile({ label, icon, value, children }: { label: string; icon: IconName; value: React.ReactNode; children?: React.ReactNode }) {
  return <div className="tile"><span>{label}<Icon name={icon} /></span><strong>{value}</strong>{children && <small>{children}</small>}</div>;
}

export function Problem({ text }: { text: string }) {
  return text ? <p className="problem" role="alert">{text}</p> : null;
}

export const rupees = (paise: number) => `₹${(paise / 100).toLocaleString("en-IN")}`;
export const when = (iso: string) => new Date(iso).toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" });
export const plain = (word: string) => word.replaceAll("_", " ");
export const percent = (share: number) => `${(share * 100).toFixed(share > 0 && share < 0.1 ? 1 : 0)}%`;
export const STATUS: Record<string, string> = {
  waiting_for_customer: "Waiting for your answer", with_person: "With a person", closed: "Closed", deciding: "Being decided",
};
