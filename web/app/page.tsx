"use client";

import { FormEvent, useEffect, useState } from "react";

type Citation = { title: string; source_url: string | null; department: string; file_path: string; page: number | null; heading: string | null; policy_date: string | null; label: string; complete: boolean };
type Evidence = { evidence: string; citation: Citation; term_coverage: number; semantic_score?: number | null; retrieval_source?: string };
type ChatReply = { status: string; answer: string; departments: string[]; citations: Citation[]; evidence: Evidence[]; answer_mode?: "gemini" | "retrieval"; generation_warning?: string | null; evidence_status?: "exact_answer_supported" | "relevant_document_found" | "related_policy_found_detail_missing" | "no_reliable_evidence"; requested_detail?: string | null; retrieval_method?: string };
type Message = { role: "student" | "yiti"; text: string; reply?: ChatReply };
const examples = ["What are the rules for late fee payment?", "How do I connect to campus Wi-Fi?", "SCSET UG academic rules", "Hostel curfew timings"];

function evidenceStatusLabel(reply?: ChatReply) {
  if (!reply?.evidence_status) return "";
  if (reply.evidence_status === "exact_answer_supported") return "Requested detail appears in the retrieved policy";
  if (reply.evidence_status === "related_policy_found_detail_missing") return `Related policy found; ${reply.requested_detail?.replaceAll("_", " ") || "requested detail"} is not stated in the retrieved passages`;
  if (reply.evidence_status === "no_reliable_evidence") return "No reliable policy passage found";
  return "Relevant policy passages found";
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState("checking");
  const [historyLoaded, setHistoryLoaded] = useState(false);
  useEffect(() => {
    try { const saved=window.localStorage.getItem("yiti-current-chat"); if(saved) setMessages(JSON.parse(saved)); } catch { window.localStorage.removeItem("yiti-current-chat"); }
    setHistoryLoaded(true);
  }, []);
  useEffect(() => { if(historyLoaded) window.localStorage.setItem("yiti-current-chat",JSON.stringify(messages.filter(m => m.role !== "yiti" || !!m.text).slice(-40))); },[messages,historyLoaded]);
  useEffect(() => { let alive=true; fetch("/api/health").then(r => r.json()).then(h => { if(alive) setHealth(h.local_index?.available ? "Policy library ready" : "Policy index unavailable"); }).catch(() => {if(alive)setHealth("Backend offline");}); return ()=>{alive=false}; }, []);

  async function send(text: string) {
    const question = text.trim(); if (!question || busy) return;
    const assistantIndex = messages.length + 1;
    setMessages(old => [...old, { role: "student", text: question }, { role: "yiti", text: "" }]); setDraft(""); setError(""); setBusy(true);
    try {
      const history=messages.slice(-6).map(m=>({role:m.role==="student"?"user":"assistant",content:m.text}));
      const res = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: question, history }) });
      if (!res.ok && res.status !== 503) {
        const body = await res.json();
        throw new Error(body.detail || "The request failed. Please try again.");
      }

      if (res.headers.get("content-type")?.includes("text/event-stream") && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let answer = "";
        let streamStarted = false;
        let streamCompleted = false;

        const updateAssistant = (textValue: string, reply?: ChatReply, append = false) => {
          setMessages(old => {
            if (old[assistantIndex]?.role !== "yiti") return old;
            const next = [...old];
            next[assistantIndex] = {
              ...next[assistantIndex],
              text: append ? next[assistantIndex].text + textValue : textValue,
              ...(reply ? { reply } : {}),
            };
            return next;
          });
        };

        const handleBlock = (block: string) => {
          let event = "message";
          const dataLines: string[] = [];
          for (const line of block.split(/\r?\n/)) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
          }
          if (!dataLines.length) return;
          const data = JSON.parse(dataLines.join("\n")) as ChatReply & { text?: string };
          if (event === "start") {
            streamStarted = true;
            updateAssistant("", data as ChatReply);
          } else if (event === "delta" && typeof data.text === "string") {
            answer += data.text;
            updateAssistant(data.text, undefined, true);
          } else if (event === "fallback") {
            answer = data.answer;
            updateAssistant(data.answer, data as ChatReply);
          } else if (event === "done") {
            streamCompleted = true;
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          buffer += decoder.decode(value, { stream: !done });
          let boundary = /\r?\n\r?\n/.exec(buffer);
          while (boundary && boundary.index !== undefined) {
            handleBlock(buffer.slice(0, boundary.index));
            buffer = buffer.slice(boundary.index + boundary[0].length);
            boundary = /\r?\n\r?\n/.exec(buffer);
          }
          if (done) break;
        }
        if (buffer.trim()) handleBlock(buffer);
        if (!streamStarted || !streamCompleted) {
          setMessages(old => old.filter((_, index) => index !== assistantIndex));
          throw new Error("The response was interrupted. Please try again.");
        }
      } else {
        const body = await res.json();
        setMessages(old => {
          const next = [...old];
          next[assistantIndex] = { role: "yiti", text: body.answer, reply: body };
          return next;
        });
      }
    } catch (e) {
      setMessages(old => old[assistantIndex]?.role === "yiti" && !old[assistantIndex].text
        ? old.filter((_, index) => index !== assistantIndex)
        : old);
      setError(e instanceof Error ? e.message : "Could not reach Yiti AI.");
    }
    finally { setBusy(false); }
  }
  function submit(e: FormEvent) { e.preventDefault(); void send(draft); }
  return <main className="shell">
    <aside className="rail"><div className="brand"><span className="brand-icon">Y</span><span>yiti<span className="brand-light">.ai</span></span></div><div className="rail-label">YOUR CAMPUS, IN ONE PLACE</div><button className="nav active"><span>✦</span> Ask Yiti</button></aside>
    <section className="main"><header><div className="crumb">Campus guide <span>/</span> Ask Yiti</div><div className="header-right"><span className={`status ${health === "Backend offline" ? "offline" : ""}`}><i/> {health}</span><span className="help" title="Questions can be in English or Hinglish">English / Hinglish</span></div></header>
      <div className="content"><div className="intro"><div className="eyebrow"><span>✦</span> YOUR CAMPUS COMPANION</div><h1>Hi there. What can<br/>I help you <em>figure out?</em></h1><p>Ask about policies, academics, hostel life, fees, and more.<br/>Try English or Hinglish — I’ll help you find the right source.</p></div>
        <div className="chat">
          {messages.length === 0 ? <><div className="suggest-label">A FEW THINGS YOU CAN ASK</div><div className="suggestions">{examples.map((q,i)=><button key={q} onClick={() => void send(q)}><span>{["₹","⌁","▤","⌂"][i]}</span>{q}<b>↗</b></button>)}</div></> : <div className="thread">{messages.map((m,i)=><div key={i} className={`message ${m.role}`}><div className="message-icon">{m.role === "student" ? "S" : "Y"}</div><div className="bubble"><div className="role-label">{m.role === "student" ? "YOU" : m.reply?.answer_mode === "gemini" ? "YITI AI · GEMINI ANSWER" : "YITI AI · RETRIEVED POLICY EVIDENCE"}</div><p>{m.text}</p>{m.reply && <div className={`evidence-status evidence-${m.reply.evidence_status || "unknown"}`}>{evidenceStatusLabel(m.reply)}{m.reply.retrieval_method && <span> · {m.reply.retrieval_method.replaceAll("_", " ")}</span>}</div>}{m.reply?.answer_mode !== "gemini" && m.reply?.generation_warning && <div className="fallback-note">Retrieval only · {m.reply.generation_warning}</div>}{(m.reply?.citations?.length ?? 0) > 0 && <div className="inline-citations">Sources: {m.reply?.citations?.map((c,j)=><span key={`${c.file_path}-${c.page}-${j}`}>{j>0 ? ", " : ""}{c.source_url ? <a href={c.source_url} target="_blank" rel="noreferrer">[{j+1}]</a> : <span>[{j+1}]</span>}</span>)}</div>}{m.reply?.evidence.map((ev,j)=><article className="source" key={j}><div className="source-top"><span>{ev.citation.department.replaceAll("_"," ")}</span><span>{ev.retrieval_source?.replaceAll("+", " + ") || "keyword"} retrieval</span></div><h3>{ev.citation.title}</h3>{ev.citation.page && <small>Page {ev.citation.page}{ev.citation.heading ? ` · ${ev.citation.heading}` : ""}</small>}<blockquote>{ev.evidence}</blockquote>{ev.citation.source_url && <a href={ev.citation.source_url} target="_blank" rel="noreferrer">Open source ↗</a>}</article>)}</div></div>)}{busy && <div className="loading"><span/> Searching policies and writing a grounded answer…</div>}</div>}
          {error && <div className="error">{error}</div>}
          <form className="composer" onSubmit={submit}><textarea value={draft} onChange={e=>setDraft(e.target.value)} onKeyDown={e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();void send(draft)}}} placeholder="Ask a campus question… (English or Hinglish)" rows={2}/><div className="composer-foot"><span>↵ Enter to send · Shift + ↵ for a new line</span><button disabled={busy||!draft.trim()} aria-label="Send message">↑</button></div></form>
          <div className="disclaimer">Yiti AI finds relevant source passages. Always check the linked policy for complete and current details.</div>
        </div>
      </div><footer><span>✳ Yiti AI</span><span>Campus knowledge, made easier.</span><button onClick={()=>{setMessages([]);setError("")}}>New conversation</button></footer>
    </section>
  </main>;
}
