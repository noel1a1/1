"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Icon, Product } from "../icons";
import { Problem, STATUS, Shell, api, rupees, useMe, usePolling, when } from "../lib";

type Order = { order_id: string; product: string; amount_paise: number; delivered_on: string | null };
type Case = { case_id: string; order_id: string; status: string; created_at: string };
type Message = { message_id: string; sender: string; text: string; attached: string; at: string };
type Talk = Case & { busy: boolean; messages: Message[] };
const SENDER: Record<string, string> = { customer: "You", adrian: "ADRIAN, an AI assistant", person: "A person from the store" };

export default function Chat() {
  const { me, reload } = useMe(["customer"]);
  const [orders, setOrders] = useState<Order[]>([]);
  const [cases, setCases] = useState<Case[]>([]);
  const [order, setOrder] = useState<Order | null>(null);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [talk, setTalk] = useState<Talk | null>(null);
  const [problem, setProblem] = useState("");

  const loadCases = useCallback(() => { if (me) api<Case[]>("cases").then(setCases).catch(() => null); }, [me]);
  useEffect(() => {
    if (me) api<Order[]>("orders").then((o) => { setOrders(o); setOrder(o[0] ?? null); }).catch((e) => setProblem(e.message));
  }, [me]);
  useEffect(loadCases, [loadCases, talk?.status]);
  const loadTalk = useCallback(() => {
    if (caseId) api<Talk>(`cases/${caseId}`).then(setTalk).catch((e) => setProblem(e.message));
  }, [caseId]);
  usePolling(loadTalk, talk?.busy ? 1200 : 6000);

  // Opening an order shows its newest case.
  const newest = cases.find((c) => c.order_id === order?.order_id)?.case_id ?? null;
  useEffect(() => { setCaseId(newest); if (!newest) setTalk(null); }, [order, newest]);

  if (!me) return <p className="loading">Loading…</p>;
  if (me.notice) return <Shell me={me}><Notice text={me.notice} done={reload} /></Shell>;
  const shown = talk && talk.case_id === caseId ? talk : null;
  return (
    <Shell me={me}>
      <div className="two">
        <aside>
          <div><h2>Your orders</h2>
          <ul className="list">{orders.map((o) => (
            <li key={o.order_id}><button className={o === order ? "on" : ""} onClick={() => setOrder(o)}>
              <Product name={o.product} /><span className="words"><b>{o.product}</b><span>{rupees(o.amount_paise)} · {o.delivered_on ? `delivered ${o.delivered_on}` : "on its way"}</span>
              <span>{o.order_id}{cases.some((c) => c.order_id === o.order_id) && ` · ${STATUS[cases.find((c) => c.order_id === o.order_id)!.status]}`}</span></span>
            </button></li>))}
          </ul></div>
          <MyData />
        </aside>
        <section>
          <Problem text={problem} />
          {order && <div className="hero"><div>
            <h1>{order.product}</h1>
            <div className="row"><span className="chip bright">{rupees(order.amount_paise)}</span><span className="chip">{order.delivered_on ? `Delivered ${order.delivered_on}` : "On its way"}</span>
              {shown && <span className="chip">{STATUS[shown.status]}</span>}</div></div>
            <Product name={order.product} /></div>}
          <div className="panel">
          {!shown && <p className="hint">What went wrong? You can type in English, record a message, or add a photo. Say whether you want a refund or a replacement.</p>}
          <ol className="lines" aria-live="polite">{shown?.messages.map((m) => (
            <li key={m.message_id} className={m.sender}>
              <small>{SENDER[m.sender]} · {when(m.at)}</small>
              <p>{m.text || (m.attached.includes("audio") ? "Voice message" : "No words")}</p>
              {m.attached && <small>With {m.attached.replaceAll(",", ", ")}</small>}
            </li>))}
            {shown?.busy && <li className="adrian working"><p>Checking your claim. This can take a minute.</p></li>}
          </ol>
          {order && <Send order={order} caseId={caseId} busy={!!shown?.busy} sent={(id) => { setProblem(""); setCaseId(id); loadCases(); api<Talk>(`cases/${id}`).then(setTalk); }} />}
          </div>
        </section>
      </div>
    </Shell>
  );
}

function Send({ order, caseId, busy, sent }: { order: Order; caseId: string | null; busy: boolean; sent: (id: string) => void }) {
  const [text, setText] = useState("");
  const [files, setFiles] = useState<Record<string, File>>({});
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState("");
  const recorder = useRef<MediaRecorder | null>(null);
  const [recording, setRecording] = useState(false);
  useEffect(() => { setText(""); setFiles({}); setProblem(""); }, [order]);

  const send = async (words: string, attached = files) => {
    const form = new FormData();
    form.set("order_id", order.order_id); form.set("text", words);
    if (caseId) form.set("case_id", caseId);
    Object.entries(attached).forEach(([kind, file]) => form.set(kind, file));
    setSending(true); setProblem("");
    try {
      const { case_id } = await api<{ case_id: string }>("claims", "POST", form);
      setText(""); setFiles({}); sent(case_id);
    } catch (e) { setProblem((e as Error).message); }
    setSending(false);
  };
  const record = async () => {
    if (recording) { recorder.current?.stop(); return; }
    try {
      const sound = await navigator.mediaDevices.getUserMedia({ audio: true });
      const parts: Blob[] = [], r = new MediaRecorder(sound);
      r.ondataavailable = (e) => parts.push(e.data);
      r.onstop = () => {
        sound.getTracks().forEach((t) => t.stop()); setRecording(false);
        setFiles((f) => ({ ...f, audio: new File(parts, "recording", { type: r.mimeType }) }));
      };
      r.start(); recorder.current = r; setRecording(true);
      setTimeout(() => r.state === "recording" && r.stop(), 180_000);
    } catch { setProblem("The microphone isn't available. You can type instead."); }
  };
  const pick = (kind: string, label: string) => (
    <label className="pick"><Icon name={kind === "photo" ? "photo" : "bill"} />{files[kind] ? `${label} added` : `Add ${label.toLowerCase()}`}
      <input type="file" accept="image/jpeg,image/png,image/webp" onChange={(e) => { const f = e.target.files?.[0]; if (f) setFiles({ ...files, [kind]: f }); e.target.value = ""; }} />
    </label>
  );
  const empty = !text.trim() && !Object.keys(files).length;
  return (
    <form className="send" onSubmit={(e) => { e.preventDefault(); send(text); }}>
      <label htmlFor="text">Your message</label>
      <textarea id="text" rows={3} maxLength={2000} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="row">
        {pick("photo", "Photo")}{pick("bill", "Bill")}
        <button type="button" className="quiet" onClick={record}><Icon name={recording ? "stop" : "voice"} />{recording ? "Stop recording" : files.audio ? "Record again" : "Record"}</button>
        {!!Object.keys(files).length && <button type="button" className="quiet" onClick={() => setFiles({})}>Remove files</button>}
        <button className="go" disabled={busy || sending || empty || recording}><Icon name="send" />{sending ? "Sending…" : "Send"}</button>
      </div>
      <Problem text={problem} />
      <div><button type="button" className="link" disabled={busy || sending} onClick={() => send("I want to talk to a person", {})}>Talk to a person</button></div>
    </form>
  );
}

function Notice({ text, done }: { text: string; done: () => void }) {
  const [problem, setProblem] = useState("");
  return (
    <section className="panel notice"><h1>Before you start</h1><p>{text}</p><Problem text={problem} />
      <button onClick={() => api("notice", "POST").then(done).catch((e) => setProblem(e.message))}>I understand, continue</button>
    </section>
  );
}

function MyData() {
  const [told, setTold] = useState("");
  const [sure, setSure] = useState(false);
  const take = async () => {
    try {
      const data = await api("my-data");
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
      Object.assign(document.createElement("a"), { href: url, download: "my-adrian-data.json" }).click();
      URL.revokeObjectURL(url);
    } catch (e) { setTold((e as Error).message); }
  };
  const erase = () => api<{ erased: number }>("my-data", "DELETE")
    .then((r) => setTold(`Your messages and photos were erased from ${r.erased} closed ${r.erased === 1 ? "claim" : "claims"}.`))
    .catch((e) => setTold(e.message)).finally(() => setSure(false));
  return (
    <details className="panel"><summary>Your data</summary>
      <p><button className="quiet" onClick={take}>Download my data</button></p>
      <p>{sure
        ? <><button className="danger" onClick={erase}>Erase for good</button> <button className="quiet" onClick={() => setSure(false)}>Keep it</button></>
        : <button className="quiet" onClick={() => setSure(true)}>Erase my messages and photos</button>}</p>
      <p role="status">{told}</p>
    </details>
  );
}
