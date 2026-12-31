"use client";
import { useCallback, useState } from "react";
import { Problem, Shell, api, percent, plain, rupees, useMe, usePolling, when } from "../lib";

type Level = { claim_type: string; level: number; reviewed: number; wrong: number; wrong_range: [number, number]; why_not_up: string | null; changed_at: string; changed_by: string; can_pay: boolean };
type Rules = Record<"auto_limit_rupees" | "damaged_days" | "damage_score" | "item_match_score" | "risk_score" | "max_questions", number>;
type Version = { version: number; lessons: number; exam_score: number; active: boolean; at: string };
type Health = { claims: number; alerts: string[]; typical_seconds: number; slow_seconds: number; slow_wait: number; failing_share: number; failures: Record<string, number>; to_person_share: number; drift: { claim_types: number; sure: number } | null; rupees_per_claim: number };
type Overview = { health: Health; learned: Version[]; stopped: boolean; levels: Level[]; cases: Record<string, number>; rules: Rules };
type Result = { claims: number; before: Record<string, number>; after: Record<string, number>; automatic_paise: { before: number; after: number }; moved: { case_id: string; before: string; after: string; why: string }[] };
const LEVELS = ["Shadow: decides in private", "Assist: proposes, a person approves", "Limited: small payouts alone", "Full: payouts up to the limit alone"];
const RULE: Record<keyof Rules, [string, string]> = {
  auto_limit_rupees: ["Automatic limit in rupees", "1"], damaged_days: ["Days to report damage", "1"], damage_score: ["Damage score needed", "0.01"],
  item_match_score: ["Item match needed", "0.0001"], risk_score: ["Risk score that needs a person", "0.001"], max_questions: ["Questions before a person", "1"],
};
const STATE: Record<string, string> = { waiting_for_customer: "waiting for the customer", with_person: "waiting for a person", closed: "closed", deciding: "being decided" };

export default function Manage() {
  const { me } = useMe(["manager"]);
  const [o, setO] = useState<Overview | null>(null);
  const [problem, setProblem] = useState("");
  const load = useCallback(() => { if (me) api<Overview>("manager").then(setO).catch((e) => setProblem(e.message)); }, [me]);
  usePolling(load, 10000);
  const put = (path: string, body: unknown) => { setProblem(""); api(`manager/${path}`, "PUT", body).catch((e) => setProblem(e.message)).finally(load); };
  if (!me || !o) return <p className="loading">{problem || "Loading…"}</p>;
  return (
    <Shell me={me}>
      <section className={`switch ${o.stopped ? "stopped" : ""}`}>
        <div><h1>{o.stopped ? "Automatic actions are stopped" : "Automatic actions are on"}</h1>
          <p>{o.stopped ? "Every payout goes to a person. ADRIAN still answers and collects evidence." : "Stopping sends every payout to a person at once, including claims being read now."}</p></div>
        <button className={o.stopped ? "" : "danger"} onClick={() => put("stop", { stopped: !o.stopped })}>{o.stopped ? "Start again" : "Stop all payouts"}</button>
      </section>
      <Problem text={problem} />
      <p className="counts">{Object.entries(o.cases).map(([k, n]) => <span key={k}><b>{n}</b> {STATE[k] ?? plain(k)}</span>)}{!Object.keys(o.cases).length && "No cases yet."}</p>

      <h2>How far ADRIAN may act alone</h2>
      <p className="hint">A level goes up only after enough reviewed cases with a low wrong rate, and only when you approve. It drops by itself when people disagree too often.</p>
      <div className="cards">{o.levels.map((l) => (
        <article key={l.claim_type}>
          <h3>{l.claim_type}</h3>
          <div className="steps" role="img" aria-label={`Level ${l.level} of 3`}>{[0, 1, 2, 3].map((n) => <i key={n} className={n <= l.level ? "on" : ""} />)}</div>
          <p><b>Level {l.level}</b> {LEVELS[l.level]}</p>
          <p className="hint">{l.reviewed ? `${l.wrong} wrong of ${l.reviewed} reviewed. The true wrong rate is probably ${percent(l.wrong_range[0])} to ${percent(l.wrong_range[1])}.` : "No proposals reviewed since the last change."}
            {!l.can_pay && " Company rules send every payout of this type to a person, whatever the level."}
            {l.changed_at && ` Changed ${when(l.changed_at)} by ${l.changed_by}.`}</p>
          <div className="row">{l.level < 3 && <button disabled={!!l.why_not_up} onClick={() => put("level", { claim_type: l.claim_type, direction: "up" })}>Move up</button>}
            <button className="quiet" disabled={l.level === 0} onClick={() => put("level", { claim_type: l.claim_type, direction: "down" })}>Move down</button></div>
          {l.why_not_up && l.level < 3 && <small>Not yet: {l.why_not_up}.</small>}
        </article>))}</div>
      <HealthPart h={o.health} />
      <Learned versions={o.learned} use={(version) => put("learned", { version })} />
      <Simulator rules={o.rules} />
    </Shell>
  );
}

function HealthPart({ h }: { h: Health }) {
  const rows: [string, string][] = !h.claims ? [] : [
    ["Messages handled", String(h.claims)], ["Usual time", `${h.typical_seconds} s`], ["Slowest 1 in 20", `${h.slow_seconds} s or more`],
    ["Longest waits, 1 in 20", `${h.slow_wait} s or more`], ["Sent to a person", percent(h.to_person_share)],
    ["Something failed", `${percent(h.failing_share)}${Object.keys(h.failures).length ? ` (${Object.entries(h.failures).map(([k, n]) => `${k} ${n}`).join(", ")})` : ""}`],
    ["Cost of computing", h.rupees_per_claim ? `₹${h.rupees_per_claim} each` : "₹0, on your own computer"],
    ["Change from the 4 weeks before", h.drift ? `claim types ${h.drift.claim_types}, certainty ${h.drift.sure} (0 is no change)` : "Not enough messages to compare"],
  ];
  return (
    <section>
      <h2>Health over the last 7 days</h2>
      {h.alerts.map((a) => <p key={a} role="alert" className="problem">{a}</p>)}
      {!h.claims ? <p>No messages handled yet.</p> : <dl className="facts">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>}
    </section>
  );
}

function Learned({ versions, use }: { versions: Version[]; use: (version: number | null) => void }) {
  return (
    <section>
      <h2>What ADRIAN learned from your reviewers</h2>
      <p className="hint">When its two models disagree about the kind of claim, ADRIAN can lean on claim types your reviewers confirmed. Each version has passed a fixed exam. You choose which one is used, and can go back at any time.</p>
      {!versions.length ? <p>No version yet. Reviewers teach ADRIAN by choosing the real problem when they decide a case.</p> :
        <div className="wide"><table><thead><tr><th>Version</th><th>Lessons</th><th>Exam</th><th>Made</th><th></th></tr></thead><tbody>
          {versions.map((v) => <tr key={v.version}><td>{v.version}</td><td>{v.lessons}</td><td>{percent(v.exam_score)}</td><td>{when(v.at)}</td>
            <td>{v.active ? <button className="quiet" onClick={() => use(null)}>In use. Turn off</button> : <button onClick={() => use(v.version)}>Use this</button>}</td></tr>)}
        </tbody></table></div>}
    </section>
  );
}

function Simulator({ rules }: { rules: Rules }) {
  const [trial, setTrial] = useState<Partial<Record<keyof Rules, string>>>({});
  const [result, setResult] = useState<Result | null>(null);
  const [problem, setProblem] = useState("");
  const names = Object.keys(RULE) as (keyof Rules)[];
  const run = () => {
    const changes = Object.fromEntries(Object.entries(trial).filter(([, v]) => v !== "").map(([k, v]) => [k, Number(v)]));
    setProblem(""); api<Result>("manager/simulate", "POST", changes).then(setResult).catch((e) => { setResult(null); setProblem(e.message); });
  };
  const actions = result ? [...new Set([...Object.keys(result.before), ...Object.keys(result.after)])].sort() : [];
  return (
    <section>
      <h2>Try different rules on past claims</h2>
      <p className="hint">This replays recorded claims through the real rule checker. Nothing is changed, sent or paid. It cannot know what customers would have answered to a different question.</p>
      <form className="rules" onSubmit={(e) => { e.preventDefault(); run(); }}>
        {names.map((n) => <label key={n}>{RULE[n][0]}<input type="number" step={RULE[n][1]} min={0} placeholder={`now ${rules[n]}`} value={trial[n] ?? ""} onChange={(e) => setTrial({ ...trial, [n]: e.target.value })} /></label>)}
        <button>Try these rules</button>
      </form>
      <Problem text={problem} />
      {result && (result.claims === 0 ? <p>There are no recorded claims to replay yet.</p> : <>
        <div className="wide"><table><thead><tr><th>Outcome</th><th>Now</th><th>With these rules</th></tr></thead><tbody>
          {actions.map((a) => <tr key={a}><td>{a}</td><td>{result.before[a] ?? 0}</td><td>{result.after[a] ?? 0}</td></tr>)}
          <tr><td>paid automatically</td><td>{rupees(result.automatic_paise.before)}</td><td>{rupees(result.automatic_paise.after)}</td></tr></tbody></table></div>
        <p>{result.moved.length} of {result.claims} claims would end differently.</p>
        <ul>{result.moved.map((m) => <li key={m.case_id}>{m.case_id}: {m.before} becomes {m.after} ({m.why})</li>)}</ul></>)}
    </section>
  );
}
