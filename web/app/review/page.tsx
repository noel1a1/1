"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Product } from "../icons";
import { Problem, Shell, Tile, api, percent, plain, rupees, useMe, usePolling, when } from "../lib";

type Row = { case_id: string; order_id: string; complaint: string; created_at: string; why?: string; decided?: string; busy?: boolean };
type Queue = { waiting: Row[]; checks: Row[] };
type Photo = { usable: boolean; damage_score: number; item_match_score: number };
type Decision = {
  level: number; failures: string[]; llm: string; today: string;
  evidence: {
    claim_type: string; claim_confidence: number; preference: string | null; photo: Photo | null; flags: string[];
    bill: { total_paise: number | null; matches_order: boolean } | null; risk: { score: number; reasons: string[] } | null;
    policies: { section_id: string; title: string; version: string }[];
  };
  plan: { action: string; source: string }; ruling: { action: string; reasons: string[] };
};
type Record_ = {
  case: { case_id: string; order_id: string; customer_id: string; complaint: string; status: string; created_at: string; photo_hash: string | null; note: string };
  order: { product: string; amount_paise: number; delivered_on: string | null; in_stock: boolean; category: string } | null;
  messages: { message_id: string; sender: string; text: string; at: string }[];
  payment: { action: string; amount_paise: number; status: string; reference: string | null } | null;
  decision: Decision | null; proposed: string | null; proposal_hidden: boolean; busy: boolean;
  trail: { at: string; event: string; detail: unknown }[]; refusals: Record<string, string>;
};

export default function Review() {
  const { me } = useMe(["reviewer", "manager"]);
  const [queue, setQueue] = useState<Queue | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [problem, setProblem] = useState("");
  const load = useCallback(() => {
    if (me) api<Queue>("review/queue").then((q) => { setQueue(q); setProblem(""); }).catch((e) => setProblem(e.message));
  }, [me]);
  usePolling(load, 5000);
  if (!me) return <p className="loading">Loading…</p>;
  const list = (rows: Row[], empty: string) => rows.length ? (
    <ul className="list">{rows.map((r) => (
      <li key={r.case_id}><button className={r.case_id === open ? "on" : ""} onClick={() => setOpen(r.case_id)}><span className="words">
        <b>{r.complaint || "No words, see the photo"}</b>
        <span>{r.why ? <em className={r.why === "safety" || r.why === "legal" ? "urgent" : ""}>{r.why}</em> : `ADRIAN chose ${r.decided}`} · {r.order_id} · {when(r.created_at)}</span>
      </span></button></li>))}
    </ul>) : <p className="hint">{empty}</p>;
  return (
    <Shell me={me}>
      <div className="two">
        <aside>
          <Problem text={problem} />
          <div><h2>Waiting for a decision{queue && ` (${queue.waiting.length})`}</h2>
          {queue && list(queue.waiting, "Nothing is waiting. New cases appear here by themselves.")}</div>
          <div><h2>Check an automatic decision{queue && ` (${queue.checks.length})`}</h2>
          {queue && list(queue.checks, "Nothing to check. About one in ten automatic decisions is picked.")}</div>
        </aside>
        {open ? <Detail key={open} id={open} manager={me.role === "manager"} check={!!queue?.checks.some((c) => c.case_id === open)} changed={load} />
          : <section className="panel blank"><p>Choose a case. The most urgent are at the top: safety, legal, long waits, then upset customers.</p></section>}
      </div>
    </Shell>
  );
}

function Detail({ id, manager, check, changed }: { id: string; manager: boolean; check: boolean; changed: () => void }) {
  const [r, setR] = useState<Record_ | null>(null);
  const [problem, setProblem] = useState("");
  const [reason, setReason] = useState("");
  const [kind, setKind] = useState("");
  const [words, setWords] = useState("");
  const [busy, setBusy] = useState(false);
  const load = useCallback(() => { api<Record_>(`review/cases/${id}`).then(setR).catch((e) => setProblem(e.message)); }, [id]);
  useEffect(load, [load]);
  const top = useRef<HTMLElement>(null), ready = !!r;
  useEffect(() => { // on a phone the case opens below the list, out of sight
    if (ready && matchMedia("(max-width: 800px)").matches) top.current?.scrollIntoView();
  }, [ready]);
  const act = async (path: string, body: unknown) => {
    setBusy(true); setProblem("");
    try { await api(`review/cases/${id}/${path}`, "POST", body); setWords(""); } catch (e) { setProblem((e as Error).message); }
    setBusy(false); load(); changed();
  };
  if (!r) return <section><Problem text={problem} /><p className="loading">Loading…</p></section>;
  const e = r.decision?.evidence, waiting = r.case.status === "with_person", unsettled = r.payment && r.payment.status !== "done";
  const facts: [string, React.ReactNode][] = e ? [
    ["Bill", e.bill ? (e.bill.total_paise === null ? "could not be read" : `${rupees(e.bill.total_paise)}, ${e.bill.matches_order ? "matches" : "differs from"} the order`) : "none"],
    ["Risk score based on", e.risk ? <>{e.risk.reasons.join(", ") || "nothing in particular"}<small> Trained on invented claims. A reason to look, not proof.</small></> : "not checked"],
    ["Policies found", e.policies.map((p) => `${p.section_id} ${p.title} (${p.version})`).join("; ") || "none"],
    ["Raised", e.flags.map(plain).join(", ") || "nothing"],
    ["Why it went this way", r.decision!.ruling.reasons.join(", ")],
    ["Planned by", `${r.decision!.plan.source}${r.case.note ? `: ${r.case.note}` : ""}`],
    ["Autonomy level", r.decision!.level],
    ...(r.decision!.failures.length ? [["Models that failed", r.decision!.failures.join(", ")] as [string, string]] : []),
  ] : [];
  return (
    <section className="detail" ref={top}>
      <div className="hero"><div>
        <h1>{r.order?.product ?? r.case.order_id}</h1>
        <blockquote>{r.case.complaint || "No words were kept."}</blockquote>
        <div className="row">{r.order && <><span className="chip bright">{rupees(r.order.amount_paise)}</span>
          <span className="chip">{r.order.delivered_on ? `Delivered ${r.order.delivered_on}` : "Not delivered"}</span><span className="chip">{r.order.in_stock ? "In stock" : "Out of stock"}</span></>}
          <span className="chip">{r.case.order_id}</span><span className="chip">{r.case.case_id}</span></div></div>
        {r.order && <Product name={r.order.product} />}</div>

      {r.proposal_hidden && <p className="note">ADRIAN is in shadow mode for this kind of claim. It has an answer, shown after you decide, so that it can be compared fairly.</p>}
      {r.proposed && <p className="note">ADRIAN {waiting ? "would choose" : "chose"}: <b>{r.proposed}</b>.</p>}

      {waiting && r.busy && <p className="note">A new message is being read. Please wait a moment.</p>}
      {waiting && !unsettled && <div className="decide"><h2>Your decision</h2>
        <div className="row"><label htmlFor="kind">What was the problem really?</label>
          <select id="kind" value={kind} onChange={(x) => setKind(x.target.value)}>
            <option value="">Not sure (teaches ADRIAN nothing)</option>
            {["damaged", "wrong", "defective", "missing", "overcharged", "other"].map((k) => <option key={k}>{k}</option>)}
          </select></div>
        <div className="row">
          <button disabled={busy || r.busy} onClick={() => act("decide", { action: "refund", claim_type: kind || null })}>Refund {r.order && rupees(r.order.amount_paise)}</button>
          <button disabled={busy || r.busy || !r.order?.in_stock} onClick={() => act("decide", { action: "replace", claim_type: kind || null })}>Replace</button>
        </div>
        <div className="row">
          <select aria-label="Reason for refusing" value={reason} onChange={(x) => setReason(x.target.value)}>
            <option value="">Reason for refusing…</option>
            {Object.entries(r.refusals).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <button className="danger" disabled={busy || r.busy || !reason} onClick={() => act("decide", { action: "refuse", reason, claim_type: kind || null })}>Refuse</button>
        </div></div>}
      {waiting && unsettled && <div className="decide"><h2>Unconfirmed {r.payment!.action} of {rupees(r.payment!.amount_paise)}</h2>
        <p>The store did not answer, so it may or may not have gone through. {manager ? "Look in the store, then say what happened." : "A manager must check it."}</p>
        {manager && <div className="row"><button disabled={busy} onClick={() => act("settle", { went_through: true })}>It went through</button>
          <button className="quiet" disabled={busy} onClick={() => act("settle", { went_through: false })}>It did not</button></div>}</div>}
      {check && <div className="decide"><h2>Was this right?</h2><div className="row">
        <button disabled={busy} onClick={() => act("check", { right: true })}>Right</button>
        <button className="danger" disabled={busy} onClick={() => act("check", { right: false })}>Wrong</button></div></div>}
      <Problem text={problem} />
      {r.payment && r.payment.status === "done" && <p>Paid: {r.payment.action}, {rupees(r.payment.amount_paise)}, {r.payment.reference}</p>}

      {e && <div className="tiles">
        <Tile label="Claim type" icon="tag" value={e.claim_type}>{e.claim_confidence < 0.6 ? "ADRIAN is unsure" : "ADRIAN is sure"}</Tile>
        <Tile label="Customer wants" icon="chat" value={e.preference ?? "Not said"} />
        <Tile label="Damage in photo" icon="eye" value={e.photo?.usable ? percent(e.photo.damage_score) : e.photo ? "Unclear" : "No photo"}>{e.photo?.usable && "How sure the model is"}</Tile>
        <Tile label="Right item" icon="check" value={e.photo?.usable ? percent(e.photo.item_match_score) : "Not checked"}>{e.photo?.usable && "Match with the shop's photo"}</Tile>
        <Tile label="Risk score" icon="shield" value={e.risk ? percent(e.risk.score) : "Not checked"}>{e.risk && "Not proof of anything"}</Tile>
      </div>}
      <div className="beside">
        <div>
          {r.case.photo_hash && <img className="sent" src={`/api/review/cases/${id}/photo`} alt="Photo sent by the customer" onError={(x) => { x.currentTarget.style.display = "none"; }} />}
          {!!facts.length && <div className="panel"><h2>What ADRIAN found</h2><dl>{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></div>}
        </div>
        <div className="panel">
          <h2>Conversation</h2>
          <ol className="lines">{r.messages.map((m) => <li key={m.message_id} className={m.sender}><small>{m.sender === "adrian" ? "ADRIAN" : plain(m.sender)} · {when(m.at)}</small><p>{m.text || "No words"}</p></li>)}</ol>
          {waiting && <form className="send" onSubmit={(x) => { x.preventDefault(); act("message", { text: words }); }}>
            <label htmlFor="words">Write to the customer</label><textarea id="words" rows={2} maxLength={2000} value={words} onChange={(x) => setWords(x.target.value)} />
            <div className="row"><button className="go" disabled={busy || !words.trim()}>Send message</button></div></form>}
        </div>
      </div>
      <details className="panel"><summary>Audit log ({r.trail.length})</summary>
        {r.trail.map((t, i) => <div key={i} className="trail"><b>{plain(t.event)}</b> <small>{when(t.at)}</small><pre>{JSON.stringify(t.detail, null, 2)}</pre></div>)}</details>
    </section>
  );
}
