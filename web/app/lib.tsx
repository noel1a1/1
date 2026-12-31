"use client";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";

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

export function Shell({ me, children }: { me: Me; children: React.ReactNode }) {
  const router = useRouter();
  const leave = async () => { await api("sign-out", "POST").catch(() => null); router.replace("/"); };
  return (
    <>
      <header>
        <strong>{me.company}</strong><span className="by">claims by ADRIAN</span>
        <nav>
          {me.role === "manager" && <><a href="/manage">Console</a><a href="/review">Cases</a></>}
          <span className="who">{me.name}, {me.role}</span>
          <button className="quiet" onClick={leave}>Sign out</button>
        </nav>
      </header>
      <main>{children}</main>
      <footer>{me.company} is a fictional demo store. Customers, orders and refunds are invented, and no money moves.</footer>
    </>
  );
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
