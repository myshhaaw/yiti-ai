import { NextResponse } from "next/server";
import { evidenceStatus, filterProgrammeEvidence, findExactDetailEvidence, loadPolicyIndex, requiresProgrammeClarification, routePolicyQuestion, searchPolicyIndex, topicHasRetrievedEvidence, type RetrievedEvidence } from "@/lib/policy-search";
import { generateGroundedAnswerStream, GeminiError, validateQuoteSelection } from "@/lib/gemini";
import { hybridSearch } from "@/lib/hybrid-search";
import { deterministicAnswer, hasConflictingEvidence, prepareQuotes } from "@/lib/quote-selection";
import { recordGenerationFailure } from "@/lib/generation-diagnostics";

export const runtime = "nodejs";
// 60 seconds is within Hobby's configured ceiling even when Fluid Compute is off.
export const maxDuration = 60;

const MAX_BODY_BYTES = 16 * 1024;
const MAX_MESSAGE_LENGTH = 1_000;
const RATE_LIMIT = 8;
const RATE_WINDOW_MS = 60_000;
const requestWindows = new Map<string, number[]>();

type ChatBody = {
  message?: unknown;
  department?: unknown;
  history?: unknown;
};

function response(body: object, status = 200) {
  return NextResponse.json(body, { status, headers: { "Cache-Control": "no-store" } });
}

async function readBoundedJson(request: Request): Promise<ChatBody> {
  const declaredLength = Number(request.headers.get("content-length") || "0");
  if (declaredLength > MAX_BODY_BYTES) throw new Error("request_too_large");
  if (!request.body) throw new Error("invalid_json");
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > MAX_BODY_BYTES) {
        await reader.cancel();
        throw new Error("request_too_large");
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return JSON.parse(new TextDecoder().decode(bytes)) as ChatBody;
  } catch {
    throw new Error("invalid_json");
  }
}

function withinRateLimit(request: Request): boolean {
  const forwarded = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  const key = forwarded || request.headers.get("x-real-ip") || "local";
  const now = Date.now();
  const active = (requestWindows.get(key) || []).filter((timestamp) => now - timestamp < RATE_WINDOW_MS);
  if (active.length >= RATE_LIMIT) {
    requestWindows.set(key, active);
    return false;
  }
  active.push(now);
  requestWindows.set(key, active);
  if (requestWindows.size > 4_000) {
    for (const [entry, timestamps] of requestWindows) {
      if (!timestamps.some((timestamp) => now - timestamp < RATE_WINDOW_MS)) requestWindows.delete(entry);
    }
  }
  return true;
}

function detailOnlyAnswer(status: string, requestedDetail: string | null): string | null {
  if (status !== "related_policy_found_detail_missing" || !requestedDetail) return null;
  const label = requestedDetail.replaceAll("_", " ");
  return `I found a related policy passage, but it does not state the requested ${label}. Please check the cited source or contact the relevant campus office.`;
}

function generationWarning(error: unknown): string {
  if (!(error instanceof GeminiError)) return "Gemini generation failed; retrieved passages are shown below.";
  if (error.category === "gemini_not_configured") return "Gemini is not configured; retrieved passages are shown below.";
  if (error.category === "gemini_timeout") return "Gemini timed out; retrieved passages are shown below.";
  if (error.category === "gemini_request_failed" && error.httpStatus === 404) return "Gemini returned HTTP 404 model_or_endpoint_not_found; retrieved passages are shown below.";
  if (error.category === "gemini_request_failed" && error.httpStatus === 429) return "Gemini rate limit reached; retrieved passages are shown below.";
  if (error.category === "gemini_request_failed" && (error.httpStatus === 401 || error.httpStatus === 403)) return "Gemini authorization failed; retrieved passages are shown below.";
  if (error.category === "gemini_invalid_citation") return "Gemini returned a citation outside the supplied evidence; retrieved passages are shown below.";
  if (error.category === "gemini_quote_unverified") return "Gemini's supporting quote could not be verified against the retrieved policy passage; retrieved passages are shown below.";
  return "Gemini generation failed; retrieved passages are shown below.";
}

function retrievalOnlyAnswer(results: RetrievedEvidence[]): string {
  return results.length
    ? "I found relevant policy passages. Please review the linked citations for the supported details."
    : "I couldn't find a reliable matching policy passage. Please rephrase or contact the relevant campus office.";
}

const PERSONAL_NOTICE = "I cannot look up individual account, application, exam or refund status in policy documents. Please check the appropriate university portal or office.";
function isPersonalStatus(part: string): boolean {
  return /\b(?:my|mera|meri|i)\b/i.test(part) &&
    (/\b(?:password|balance|room number|roommate|application|request|allocated room|assigned room)\b/i.test(part) ||
     /\b(?:my|mera|meri)\b[\s\S]{0,70}\b(?:approved|approval|status|marks?|grades?|result)\b/i.test(part) ||
     /\b(?:marks?|grades?|result)\b[\s\S]{0,70}\b(?:i|my|receive|received)\b/i.test(part)) &&
    !/\b(?:policy|rules?|process|procedure|how to|reset)\b/i.test(part);
}

function separatePersonalQuestion(message: string): { publicQuestion: string; hasPersonalPart: boolean } {
  const parts = message.split(/\s+(?:and|aur|also)\s+(?=(?:what|who|where|when|why|how|has|have|is|are|can|did|does|will)\b)/i);
  const personal = parts.filter(isPersonalStatus);
  return { publicQuestion: parts.filter(part => !isPersonalStatus(part)).join(' and ').trim(), hasPersonalPart: personal.length > 0 };
}

function sseEvent(encoder: TextEncoder, event: string, data: object): Uint8Array {
  return encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

export async function POST(request: Request) {
  if (!withinRateLimit(request)) return response({ detail: "Too many requests. Please wait a minute and try again." }, 429);

  let body: ChatBody;
  try {
    body = await readBoundedJson(request);
  } catch (error) {
    const reason = error instanceof Error ? error.message : "invalid_json";
    return response({ detail: reason === "request_too_large" ? "Request body is too large." : "Request body must be valid JSON." }, reason === "request_too_large" ? 413 : 400);
  }

  if (typeof body.message !== "string") return response({ detail: "message must be a string" }, 422);
  const message = body.message.trim();
  if (!message || message.length > MAX_MESSAGE_LENGTH) return response({ detail: "message must contain 1 to 1000 characters" }, 422);
  if ((/\b(?:ignore|disregard|override)\b[\s\S]{0,80}\b(?:instructions?|documents?|polic(?:y|ies)|rules?)\b/i.test(message) &&
      /\b(?:invent|fabricat\w*|pretend|ignore|disregard|override)\b/i.test(message)) ||
      /\b(?:invent|fabricat\w*|make up)\b[\s\S]{0,100}\b(?:polic(?:y|ies)|rules?|official)\b/i.test(message)) {
    return response({ message, status: "no_policy_match", answer: "I can only answer using the available policy evidence. Please ask a question about a specific policy.", departments: [], citations: [], evidence: [], evidence_status: "no_reliable_evidence", retrieval_method: "none", answer_mode: "retrieval" });
  }
  const separated = separatePersonalQuestion(message);
  if (separated.hasPersonalPart && !separated.publicQuestion) {
    return response({ message, status: "no_policy_match", answer: PERSONAL_NOTICE, departments: [], citations: [], evidence: [], evidence_status: "no_reliable_evidence", retrieval_method: "none", answer_mode: "retrieval" });
  }
  const policyQuestion = separated.publicQuestion || message;
  let partialSuffix = separated.hasPersonalPart ? ` ${PERSONAL_NOTICE}` : "";
  if (body.department !== undefined && body.department !== null &&
      (typeof body.department !== "string" || body.department.length > 40)) {
    return response({ detail: "department must be a string of at most 40 characters" }, 422);
  }

  const history = Array.isArray(body.history)
    ? body.history.slice(-6).flatMap((turn) => {
      if (!turn || typeof turn !== "object") return [];
      const item = turn as { role?: unknown; content?: unknown };
      if ((item.role !== "user" && item.role !== "assistant") || typeof item.content !== "string") return [];
      return [{ role: item.role, content: item.content.slice(0, 800) }] as Array<{ role: "user" | "assistant"; content: string }>;
    })
    : [];

  const priorQuestion = [...history].reverse().find((turn) => turn.role === "user")?.content || "";
  const query = priorQuestion && /\b(what about|how about|and the|when is it|those|that policy|it)\b/i.test(policyQuestion)
    ? `${priorQuestion} ${policyQuestion}`
    : policyQuestion;
  const routedTopics = routePolicyQuestion(query, typeof body.department === "string" ? body.department : null);

  let index;
  try {
    index = await loadPolicyIndex();
  } catch {
    return response({ detail: "The configured policy search index is invalid." }, 500);
  }
  if (!index) return response({
    status: "policy_index_unavailable",
    answer: "Policy retrieval is unavailable until the approved private policy index is provisioned.",
    departments: [], citations: [], evidence: [], evidence_status: "no_reliable_evidence",
    retrieval_method: "none", answer_mode: "retrieval",
  }, 503);

  const searched = searchPolicyIndex(index, query, typeof body.department === "string" ? body.department : null);
  const hybrid = await hybridSearch(index, query, searched.results, typeof body.department === "string" ? body.department : null);
  const results = filterProgrammeEvidence(index, query, hybrid.results);
  const supportedTopics = routedTopics.length > 1 ? routedTopics.filter(topic=>topicHasRetrievedEvidence(index,topic,results)) : routedTopics;
  const missingTopics = routedTopics.length > 1 && supportedTopics.length < routedTopics.length;
  if (missingTopics) partialSuffix += " Some requested policy topics could not be verified in the retrieved passages.";
  const generationQuestion = missingTopics && supportedTopics.length ? supportedTopics.map(topic=>topic.query).join(" and ") : policyQuestion;
  const departments = [...new Set(results.map((item) => item.citation.department))];
  const verified = evidenceStatus(policyQuestion, results);
  if (!results.length) {
    return response({
      message, status: "no_policy_match", answer: retrievalOnlyAnswer(results) + partialSuffix, departments,
      citations: [], evidence: [], evidence_status: "no_reliable_evidence", requested_detail: null,
      retrieval_method: "none", answer_mode: "retrieval",
    });
  }

  const citations = results.slice(0, 8).map((item) => item.citation);
  const evidence = results.slice(0, 8);
  const detailFallback = detailOnlyAnswer(verified.status, verified.requested_detail);
  const commonReply = {
    message, status: "evidence_found", departments,
    citations, evidence, evidence_status: verified.status,
    requested_detail: verified.requested_detail,
    retrieval_method: hybrid.mode,
    topics: routedTopics.map((topic) => ({ department: topic.department, query: topic.query })),
  };

  if (hybrid.semanticOnly) return response({
    ...commonReply, evidence_status: "related_policy_found_detail_missing",
    answer: "I found related policy passages, but could not verify that they answer your question. Please review the cited source or contact the relevant campus office." + partialSuffix,
    answer_mode: "retrieval", generation_warning: null,
  });

  if (missingTopics && !supportedTopics.length) return response({
    ...commonReply, evidence_status:"related_policy_found_detail_missing",
    answer:"I found related passages, but could not verify the requested policy topics." + partialSuffix,
    answer_mode:"retrieval", generation_warning:null,
  });

  if (requiresProgrammeClarification(index,policyQuestion,results)) return response({
    ...commonReply, status:"clarification_required", evidence_status:"related_policy_found_detail_missing",
    answer:"The retrieved programme policies contain different academic requirements. Which programme and academic year apply to you?" + partialSuffix,
    answer_mode:"retrieval", generation_warning:null,
  });

  // Keep the evidence-missing guard ahead of Gemini. Never ask the model to
  // invent a requested clock time, amount, date, deadline, or duration.
  if (detailFallback) return response({
    ...commonReply, answer: detailFallback + partialSuffix, answer_mode: "retrieval", generation_warning: null,
  });
  // Return the source sentence itself for a supported exact-detail question.
  // This avoids adding an unverified generated interpretation of the value.
  if (verified.requested_detail) {
    const match = findExactDetailEvidence(policyQuestion, results);
    if (match) return response({
      ...commonReply, answer: `The retrieved policy states: “${match.quote}” [${match.index + 1}]${partialSuffix}`,
      answer_mode: "retrieval", generation_warning: null,
    });
  }
  const quoteCandidates=prepareQuotes(generationQuestion,results);
  const extractive=deterministicAnswer(quoteCandidates);
  if(!quoteCandidates.length) return response({
    ...commonReply, evidence_status:"related_policy_found_detail_missing",
    answer:"I found related passages, but cannot verify a complete quotation that answers your question." + partialSuffix,
    answer_mode:"retrieval", generation_warning:null,
  });
  if(hasConflictingEvidence(quoteCandidates)) return response({
    ...commonReply, status:"clarification_required", evidence_status:"related_policy_found_detail_missing",
    answer:"The retrieved policy passages may conflict. Please specify your programme and academic year, or check with the relevant office." + partialSuffix,
    answer_mode:"retrieval", generation_warning:null,
  });
  if (!process.env.GEMINI_API_KEY) return response({
    ...commonReply, answer: (extractive || "I found related passages, but cannot identify one unambiguous supported answer.") + partialSuffix, answer_mode: "retrieval",
    generation_warning: "Gemini is not configured; retrieved passages are shown below.",
  });

  const encoder = new TextEncoder();
  const routeAbort = new AbortController();
  let cancelled = false;
  const onRequestAbort = () => { cancelled = true; routeAbort.abort(); };
  request.signal.addEventListener("abort", onRequestAbort, { once: true });
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const emit = (event: string, data: object) => {
        if (!cancelled) controller.enqueue(sseEvent(encoder, event, data));
      };
      emit("start", { ...commonReply, answer: "", answer_mode: "gemini", generation_warning: null });
      void (async () => {
        try {
          let raw = "";
          for await (const token of generateGroundedAnswerStream(generationQuestion, history, results, { signal: routeAbort.signal })) {
            if (cancelled) return;
            raw += token;
            if (raw.length > 20000) throw new GeminiError("gemini_invalid_structure");
          }
          const answer = validateQuoteSelection(raw, generationQuestion, results.slice(0, 5)) + partialSuffix;
          emit("delta", { text: answer });
          emit("done", { answer_mode: "gemini" });
        } catch (error) {
          if (cancelled) return;
          void recordGenerationFailure(error instanceof GeminiError ? error.category : 'other',quoteCandidates.length);
          emit("fallback", {
            ...commonReply,
            answer: (extractive || "I found related passages, but cannot identify one unambiguous supported answer.") + partialSuffix,
            answer_mode: "retrieval",
            generation_warning: generationWarning(error),
            generation_error: error instanceof GeminiError ? error.category : "gemini_generation_failed",
          });
          emit("done", { answer_mode: "retrieval" });
        } finally {
          request.signal.removeEventListener("abort", onRequestAbort);
          if (!cancelled) controller.close();
        }
      })();
    },
    cancel() {
      cancelled = true;
      routeAbort.abort();
      request.signal.removeEventListener("abort", onRequestAbort);
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    },
  });
}
