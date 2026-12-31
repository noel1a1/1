"use client";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { HOME, Me, Problem, api } from "./lib";

type Account = { company: string; name: string; role: string; password: string };
type Start = { companies: { id: string; name: string }[]; demo: Account[] };
const TASK: Record<string, string> = { customer: "make a claim", reviewer: "decide waiting cases", manager: "set levels and test rules" };

export default function SignIn() {
  const router = useRouter();
  const [start, setStart] = useState<Start | null>(null);
  const [form, setForm] = useState({ company: "", name: "", password: "" });
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api<Start>("start").then((s) => { setStart(s); setForm((f) => ({ ...f, company: s.companies[0].id })); })
      .catch((e) => setProblem(e.message));
    api<Me>("me").then((me) => router.replace(HOME[me.role])).catch(() => null);
  }, [router]);

  const enter = async (who: typeof form) => {
    setBusy(true); setProblem("");
    try {
      await api("sign-in", "POST", who);
      router.replace(HOME[(await api<Me>("me")).role]);
    } catch (e) { setProblem((e as Error).message); setBusy(false); }
  };
  const field = (name: "name" | "password") => ({
    id: name, value: form[name], required: true,
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => setForm({ ...form, [name]: e.target.value }),
  });

  return (
    <div className="welcome">
      <section className="pitch">
        <h1>Something wrong with your order?</h1>
        <p>Tell ADRIAN by text, voice or photo. It checks the evidence against the store&apos;s policy, settles clear claims, and passes the rest to a person.</p>
        <svg viewBox="0 0 420 260" role="img" aria-label="An opened parcel with a cracked mug inside">
          <path d="M60 110l150-50 150 50v100l-150 44-150-44z" fill="#c98a5e" />
          <path d="M210 154v100l150-44V110z" fill="#b07448" /><path d="M60 110l150 44 150-44-150-50z" fill="#7d4e2d" />
          <path d="M60 110L20 78l150-46 40 28z" fill="#e0a87f" /><path d="M360 110l40-32-150-46-40 28z" fill="#d99c70" />
          <path d="M168 64h72v58q0 20-36 20t-36-20z" fill="#fff" /><path d="M240 76q30 0 28 24t-30 20" fill="none" stroke="#fff" strokeWidth="10" />
          <ellipse cx="204" cy="64" rx="36" ry="9" fill="#d7e5e2" />
          <path d="M196 72l8 14-9 11 12 15-6 20" fill="none" stroke="#0b5351" strokeWidth="3.5" strokeLinejoin="round" />
          <path d="M60 110l150 44v100l-150-44z" fill="#c98a5e" /><path d="M210 154l150-44v100l-150 44z" fill="#b07448" />
        </svg>
      </section>
      <section className="enter">
        <h2>Sign in</h2>
        <form onSubmit={(e) => { e.preventDefault(); enter(form); }}>
          <label htmlFor="company">Store</label>
          <select id="company" value={form.company} onChange={(e) => setForm({ ...form, company: e.target.value })}>
            {start?.companies.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
          <label htmlFor="name">Name</label><input autoComplete="username" {...field("name")} />
          <label htmlFor="password">Password</label><input type="password" autoComplete="current-password" {...field("password")} />
          <Problem text={problem} />
          <button disabled={busy || !start}>{busy ? "Signing in…" : "Sign in"}</button>
        </form>
        {!!start?.demo.length && <>
          <h3>Or try an invented account</h3>
          <ul className="demo">{start.demo.map((a) => (
            <li key={a.company + a.name}><button className="quiet" disabled={busy} onClick={() => enter(a)}>
              <b>{a.name}</b> {a.role} at {start.companies.find((c) => c.id === a.company)?.name}: {TASK[a.role]}
            </button></li>))}
          </ul></>}
      </section>
    </div>
  );
}
