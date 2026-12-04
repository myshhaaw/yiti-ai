import { gunzipSync } from "node:zlib";
import { readFile } from "node:fs/promises";
import path from "node:path";

export type PolicyRecord = {
  chunk_id: number;
  document_id: string;
  department: string;
  title: string;
  heading: string | null;
  file_path: string;
  source_url: string | null;
  page: number | null;
  policy_date: string | null;
  course: string | null;
  content: string;
};

export type PolicyIndex = {
  schema_version: number;
  retrieval: "bm25";
  document_count: number;
  chunk_count: number;
  records: PolicyRecord[];
};

export type PolicyCitation = {
  title: string;
  source_url: string | null;
  department: string;
  file_path: string;
  page: number | null;
  heading: string | null;
  policy_date: string | null;
  label: string;
  complete: boolean;
  document_id: string;
  chunk_id: number;
};

export type RetrievedEvidence = {
  evidence: string;
  citation: PolicyCitation;
  term_coverage: number;
  matched_terms: string[];
  retrieval_source: "keyword" | "semantic";
  score: number;
};

export type PolicySearchResult = {
  index: PolicyIndex;
  topics: string[];
  results: RetrievedEvidence[];
};

export type RoutedPolicyTopic = { query: string; department: string | null };

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "can", "do", "does", "for", "from", "how", "i", "in", "is",
  "it", "me", "my", "of", "on", "or", "please", "should", "the", "to", "what", "when", "where", "which", "who",
  "why", "with", "would", "you", "your", "get", "find", "tell", "show", "explain", "know", "check",
  "look", "search", "give", "provide", "need", "want", "about", "kya", "hai", "hain", "ka", "ki", "ke",
  "ko", "mein", "me", "mujhe", "mera", "meri", "kaise", "kese", "karu", "kare", "karna", "kab", "tak",
  "kaha", "kahan",
  "happens", "happen", "allowed", "allow", "permitted", "need", "bring", "keep", "using", "use",
  "student", "students", "resident", "residents", "someone", "anyone", "should", "must", "may",
  "according", "required", "require", "requirements", "rule", "rules", "regarding", "university",
  "who", "whose", "into", "outside", "inside", "room", "rooms", "hostel", "campus", "personal",
  "chahiye", "chahiyeh", "batao", "batana", "kisko", "problem", "kya", "kaise", "hota", "hai",
  "new", "another", "other", "needed", "liye", "nikalne", "sakta", "sakti", "mere",
  "am", "have", "has", "had", "been", "did",
]);

const BROAD_TERMS = new Set([
  "policy", "policies", "rule", "rules", "campus", "university", "bennett", "hostel", "time", "times",
  "timing", "timings", "hour", "hours",
]);

const QUERY_NORMALIZATIONS: Array<[RegExp, string]> = [
  [/\b(?:dikkat|pareshani|problem)\b/gi, "difficulty"],
  [/\b(?:batana|batao|reporting)\b/gi, "refer"],
  [/\bwi[\s-]?fi\b/gi, "wifi"],
  [/\bconnect(?:ing)?\s+(?:to\s+)?(?:the\s+)?(?:campus\s+)?internet\b/gi, "wifi connection"],
  [/\bin[\s-]+time\b/gi, "curfew"],
  [/\bfinancial aid\b/gi, "scholarship"],
  [/\bfee reimbursement\b/gi, "fee refund"],
  [/\bstudent complaints?\b/gi, "student grievance"],
  [/\b(?:tuition|fees?|money)\b.*\bback\b.*/gi, "tuition refund"],
  [/\bhostel\b.*\b(?:kab tak|wa?pas|va?apas)\b.*/gi, "hostel curfew return in-time"],
  [/\bfees?\s+(?:wa?pas|va?apas)\b.*/gi, "fee refund"],
  [/\b(?:wa?pas|va?apas)\s+fees?\b.*/gi, "fee refund"],
  [/\b(?:attendance\s+(?:kam|low|less)|miss(?:ed|ing)?\s+(?:too\s+many\s+)?(?:lectures?|classes?)|skip(?:ped|ping)?\s+(?:too\s+many\s+)?(?:lectures?|classes?))\b.*/gi, "attendance exam eligibility"],
  [/\b(?:come back late|return late|gate closing time)\b/gi, "hostel curfew return time"],
];

const TERM_ALIASES: Record<string, string[]> = {
  curfew: ["in-time", "in time", "return time", "night return", "stipulated time"],
  refund: ["reimbursement", "return of fees"],
  reimbursement: ["refund", "fee return"],
  scholarship: ["fellowship", "financial aid"],
  renewal: ["continuation", "renew", "continued"],
  requirements: ["requirement", "eligibility", "criteria"],
  wifi: ["wi-fi", "wireless", "internet connection"],
  internet: ["wifi", "wi-fi", "wireless"],
  grievance: ["complaint", "complaints"],
  complaint: ["grievance", "grievances"],
  transport: ["bus", "shuttle"],
  bus: ["transport", "shuttle"],
  shuttle: ["transport", "bus"],
  wireless: ["wifi", "wi-fi", "internet"],
  identification: ["id", "identity"], entering: ["enter", "entry"], leaving: ["leave", "exit"],
  interfere: ["fiddling", "tampering"], electrical: ["electric", "electricity"], connections: ["connection"],
  paint: ["painting", "sketching"], pictures: ["painting", "sketching"], walls: ["wall"],
  cleaning: ["cleaned", "housekeeping"], arranged: ["schedule", "scheduled"],
  firearm: ["firearms", "fire-arms", "weapon"], licensed: ["license", "licence"],
  heater: ["heaters", "appliances"], pet: ["pets"], repeatedly: ["repeated"], returns: ["returning", "return"],
  difficulty: ["difficulties", "problem", "problems"], refer: ["report", "refer", "referred"],
  allots: ["allot", "allotted", "allocate", "allocated"], allotted: ["allocated", "allot", "allotment"],
  changing: ["change", "changed"], change: ["changing", "changed"], permission: ["permitted", "permit"],
  move: ["removed", "remove", "moving"], overnight: ["night"], music: ["musical"],
  shelter: ["shelters", "sheltering"], parent: ["parents"], parents: ["parent", "visitors"],
  alcohol: ["liquor"], smoking: ["smoke"], furniture: ["furniture"],
  enter: ["entry", "inside"], studying: ["study"], study: ["studying"],
  firearms: ["firearm", "fire-arms", "weapon"], appliances: ["appliance", "electrical", "heater"],
  evacuation: ["evacuation"], medical: ["medical"],
  structure: ["fees", "charges"], charge: ["charges"], calculate: ["charged", "distance"],
  return: ["curfew", "in-time", "stipulated time", "night return"],
  "kab": ["return time", "curfew"],
  "wapas": ["return", "refund"],
  "vaapas": ["return", "refund"],
  "baje": ["time", "hours"],
};

const DOMAIN_PATTERNS: Array<[string, RegExp]> = [
  ["FINANCE", /\b(fee|fees|refund|reimburse|scholarship|payment|tuition|receipt|installment|money back)\b/i],
  ["HOSTEL", /\b(hostel|warden|curfew|in[ -]?time|roommate|room partner|leave from hostel|come back late|return late|gate|kab tak wapas)\b/i],
  ["IT", /\b(it policy|information technology|wifi|wi-fi|wireless|internet|password|login|email|lms|erp|portal|account)\b/i],
  ["COURSE_SPECIFIC", /\b(scset|seas|sol|mba|bajmc|bba|course rules|academic rules)\b/i],
  ["ACADEMICS", /\b(attendance|exam|examination|semester|academic calendar|registrar|course registration|lecture|class|eligibility)\b/i],
  ["STUDENT_SUPPORT", /\b(anti-ragging|ragging|posh|harassment|wellbeing|counselling|grievance|complaint)\b/i],
  ["CAMPUS_SERVICES", /\b(mess|food|transport|bus|shuttle|library|sports|maintenance|cleaning|lost and found)\b/i],
  ["EMPLOYEES", /\b(employee|staff|faculty|payroll|hr manual)\b/i],
];

const DETAIL_REQUESTS: Array<[string, RegExp, RegExp]> = [
  ["clock_time", /\b(curfew|in[ -]?time|closing time|what time|at what time|gate.*time|timings?|kitne baje|kab tak|come back late|return late)\b/i,
    /\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)\b|\b\d{1,2}:[0-5]\d\b|\b(?:midnight|noon)\b/i],
  ["amount", /\b(how much|what amount|how many rupees|cost|price|amount|kitna|kitne paise)\b/i,
    /(?:₹|\b(?:rs\.?|inr|rupees?)\s*)[\d,]+(?:\.\d+)?|\b[\d,]+(?:\.\d+)?\s*(?:rupees?|inr|rs\.?|percent|%)\b/i],
  ["deadline", /\b(deadline|due date|last date|by what date|submit by|kab tak)\b/i,
    /\b(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?/i],
  ["duration", /\b(how long|how many days|within how many|kitne din|kitne time tak)\b/i,
    /\b\d+\s+(?:working\s+)?(?:days?|weeks?|months?|years?|hours?)\b/i],
];

let cachedIndex: PolicyIndex | null = null;
const tokenCache = new WeakMap<PolicyRecord, string[]>();

function tokens(text: string): string[] {
  return text.toLocaleLowerCase("en").match(/[\p{L}\p{N}]+/gu) ?? [];
}

export function normalizePolicyQuery(query: string): string {
  let normalized = query.trim();
  for (const [pattern, replacement] of QUERY_NORMALIZATIONS) normalized = normalized.replace(pattern, replacement);
  return normalized;
}

function queryTerms(query: string): string[] {
  let normalized = normalizePolicyQuery(query);
  normalized = normalized.replace(/\bin[\s-]+time\b/gi, "curfew")
    .replace(/\bfinancial aid\b/gi, "scholarship")
    .replace(/\bfee reimbursement\b/gi, "fee refund")
    .replace(/\bstudent complaints?\b/gi, "student grievance");
  return [...new Set(tokens(normalized).filter((term) => !STOP_WORDS.has(term)))];
}

function expandTerm(term: string): string[] {
  return [term, ...(TERM_ALIASES[term] ?? []).flatMap(tokens)];
}

function departmentName(value: string | null | undefined): string | null {
  if (!value?.trim()) return null;
  const normalized = value.trim().toUpperCase().replace(/[\s-]+/g, "_");
  const aliases: Record<string, string> = {
    FEES: "FINANCE", "CAMPUS_SERVICES": "CAMPUS_SERVICES", "STUDENT_SUPPORT": "STUDENT_SUPPORT",
  };
  const final = aliases[normalized] ?? normalized;
  return DOMAIN_PATTERNS.some(([name]) => name === final) ? final : null;
}

function identifyDepartments(query: string): string[] {
  return DOMAIN_PATTERNS.filter(([, pattern]) => pattern.test(query)).map(([name]) => name);
}

function departmentFamily(department: string | null): Array<string | null> {
  if (department === "ACADEMICS") return ["ACADEMICS", "COURSE_SPECIFIC"];
  if (department === "COURSE_SPECIFIC") return ["COURSE_SPECIFIC", "ACADEMICS"];
  return [department];
}

export function routePolicyQuestion(query: string, selectedDepartment?: string | null): RoutedPolicyTopic[] {
  const normalized = normalizePolicyQuery(query);
  const selected = departmentName(selectedDepartment);
  if (selected) return [{ query: normalized, department: selected }];

  const clauses = normalized.split(/\b(?:and|aur|also)\b|[;]/i).map((part) => part.trim()).filter(Boolean);
  if (clauses.length > 1) {
    const routed: RoutedPolicyTopic[] = [];
    let inheritedDepartment: string | null = null;
    const overallDepartments = identifyDepartments(normalized);
    const singleDepartment = overallDepartments.length === 1 ? overallDepartments[0] : null;
    for (const clause of clauses) {
      const found = identifyDepartments(clause);
      if (found.length) {
        inheritedDepartment = found[0];
        routed.push(...found.map((department) => ({ query: clause, department })));
      } else if (inheritedDepartment || singleDepartment) {
        // Carry the preceding topic's office through follow-up clauses such as
        // "hostel rules and what happens if I return late".
        routed.push({ query: clause, department: inheritedDepartment || singleDepartment });
      }
    }
    if (routed.length > 1) return routed;
  }

  const departments = identifyDepartments(normalized);
  return departments.length
    ? departments.map((department) => ({ query: normalized, department }))
    : [{ query: normalized, department: null }];
}

function recordTokens(record: PolicyRecord): string[] {
  const cached = tokenCache.get(record);
  if (cached) return cached;
  const value = tokens([record.title, record.heading ?? "", record.department, record.content].join(" "));
  tokenCache.set(record, value);
  return value;
}

function rankTopic(index: PolicyIndex, query: string, department: string | null, limit: number): RetrievedEvidence[] {
  const terms = queryTerms(query);
  if (!terms.length) return [];
  const broad = terms.filter((term) => !BROAD_TERMS.has(term));
  const relevanceTerms = broad.length ? broad : terms.filter((term) => ["hostel", "wifi", "policy", "rule"].includes(term));
  if (!relevanceTerms.length) return [];

  const expandedTerms = new Map(relevanceTerms.map((term) => [term, new Set(expandTerm(term))]));
  const corpus = index.records.map((record) => ({ record, words: recordTokens(record), frequency: new Map<string, number>() }));
  for (const item of corpus) for (const word of item.words) item.frequency.set(word, (item.frequency.get(word) ?? 0) + 1);
  const avgLength = corpus.reduce((sum, item) => sum + item.words.length, 0) / Math.max(1, corpus.length);
  const docFrequency = new Map<string, number>();
  for (const [, values] of expandedTerms) {
    for (const term of values) {
      const count = corpus.reduce((sum, item) => sum + (item.frequency.has(term) ? 1 : 0), 0);
      docFrequency.set(term, count);
    }
  }

  const candidates: RetrievedEvidence[] = [];
  for (const item of corpus) {
    if (department && !departmentFamily(department).includes(item.record.department)) continue;
    let score = 0;
    const matchedTerms: string[] = [];
    for (const [concept, alternatives] of expandedTerms) {
      let conceptScore = 0;
      let matched = false;
      for (const term of alternatives) {
        const tf = item.frequency.get(term) ?? 0;
        if (!tf) continue;
        matched = true;
        const df = docFrequency.get(term) ?? 0;
        const idf = Math.log(1 + (corpus.length - df + 0.5) / (df + 0.5));
        const k1 = 1.2;
        const b = 0.75;
        conceptScore = Math.max(conceptScore, idf * (tf * (k1 + 1)) /
          (tf + k1 * (1 - b + b * item.words.length / Math.max(avgLength, 1))));
      }
      if (matched) {
        matchedTerms.push(concept);
        score += conceptScore;
      }
    }
    const coverage = matchedTerms.length / relevanceTerms.length;
    const minimumCoverage = relevanceTerms.length > 1 ? 0.55 : 1;
    if (score <= 0 || coverage < minimumCoverage) continue;
    const record = item.record;
    const label = record.title + (record.page ? `, p. ${record.page}` : record.heading ? ` — ${record.heading}` : "");
    candidates.push({
      evidence: record.content.slice(0, 3000),
      citation: {
        title: record.title,
        source_url: record.source_url || null,
        department: record.department,
        file_path: record.file_path,
        page: record.page,
        heading: record.heading || null,
        policy_date: record.policy_date || null,
        label,
        complete: Boolean(record.source_url && (record.page !== null || record.heading)),
        document_id: record.document_id,
        chunk_id: record.chunk_id,
      },
      term_coverage: Number(coverage.toFixed(3)),
      matched_terms: matchedTerms,
      retrieval_source: "keyword",
      score,
    });
  }
  return candidates.sort((left, right) => right.score - left.score ||
    right.term_coverage - left.term_coverage || left.citation.chunk_id - right.citation.chunk_id).slice(0, limit);
}

export function searchPolicyIndex(index: PolicyIndex, query: string, department?: string | null): PolicySearchResult {
  const topics = routePolicyQuestion(query, department);
  const merged = new Map<string, RetrievedEvidence>();
  for (const topic of topics) {
    const scoped = rankTopic(index, topic.query, topic.department, topic.department ? 5 : 8);
    const global = topic.department ? rankTopic(index, topic.query, null, 3) : [];
    const addRanked = (items: RetrievedEvidence[], weight: number) => {
      items.forEach((result, rank) => {
        const key = `${result.citation.document_id}:${result.citation.chunk_id}`;
        const contribution = weight / (60 + rank + 1);
        const existing = merged.get(key);
        if (existing) existing.score += contribution;
        else merged.set(key, { ...result, score: contribution });
      });
    }
    // Reciprocal-rank fusion combines office-specific BM25 with a small
    // cross-department safety net without letting broad matches dominate.
    addRanked(scoped, 1);
    addRanked(global, 0.65);
  }
  const results = [...merged.values()].sort((left, right) => right.score - left.score ||
    right.term_coverage - left.term_coverage).slice(0, 8);
  return { index, topics: topics.map((topic) => topic.query), results };
}

// Candidate admission uses the same lexical subject coverage and department
// routing as BM25, without discarding eligible passages beyond the top eight.
export function eligiblePolicyEvidence(index: PolicyIndex, query: string, department?: string | null): RetrievedEvidence[] {
  const merged = new Map<string, RetrievedEvidence>();
  for (const topic of routePolicyQuestion(query, department)) {
    const scoped = rankTopic(index, topic.query, topic.department, index.records.length);
    const global = topic.department ? rankTopic(index, topic.query, null, index.records.length) : [];
    for (const item of [...scoped, ...global]) {
      const key = `${item.citation.document_id}:${item.citation.chunk_id}`;
      if (!merged.has(key)) merged.set(key, item);
    }
  }
  return [...merged.values()];
}

/** A retrieval relevance check, not proof that a passage answers the topic. */
export function topicHasRetrievedEvidence(index: PolicyIndex, topic: RoutedPolicyTopic, results: RetrievedEvidence[]): boolean {
  const eligible = rankTopic(index, topic.query, topic.department, index.records.length);
  const keys = new Set(eligible.map(item=>`${item.citation.document_id}:${item.citation.chunk_id}`));
  return results.some(item=>keys.has(`${item.citation.document_id}:${item.citation.chunk_id}`));
}

// A blank programme field is unknown, not proof of university-wide scope.
// Only exclude a clearly conflicting, explicitly tagged programme.
export function filterProgrammeEvidence(index: PolicyIndex, query: string, results: RetrievedEvidence[]): RetrievedEvidence[] {
  const patterns: Array<[RegExp, string[]]> = [
    [/\b(?:b\.?\s*tech|bachelor of technology)\b/i, ['BTECH', 'SCSET']],
    [/\b(?:m\.?\s*tech|master of technology)\b/i, ['MTECH', 'SCSET', 'MASTERS PROG']],
    [/\b(?:bba\s*llb|bba\s*ll\.b)\b/i, ['BBALLB']],
    [/\bmba\b/i, ['MBA', 'MASTERS PROG']],
    [/\bbajmc\b/i, ['BAJMC']],
    [/\bbba\b(?!\s*ll)/i, ['BBA']],
  ];
  const requested = patterns.find(([pattern]) => pattern.test(query));
  if (!requested) return results;
  const records = new Map(index.records.map(record => [record.chunk_id, record]));
  return results.filter(item => {
    const course = (records.get(item.citation.chunk_id)?.course || '').replace(/[^a-z0-9 ]/gi, '').trim().toUpperCase();
    return !course || requested[1].includes(course);
  });
}

export function requiresProgrammeClarification(index: PolicyIndex, query: string, results: RetrievedEvidence[]): boolean {
  if (!/\b(?:attendance|exam(?:ination)?|eligib(?:le|ility)|cgpa|credit)\b/i.test(query) ||
      /\b(?:b\.?\s*tech|m\.?\s*tech|bba|mba|bajmc|llb)\b/i.test(query)) return false;
  const records = new Map(index.records.map(record=>[record.chunk_id,record]));
  const values = new Map<string, Set<string>>();
  for (const result of results) {
    const course = records.get(result.citation.chunk_id)?.course;
    if (!course) continue;
    // Narrow to sentences that actually discuss the requested academic subject.
    for (const sentence of result.evidence.split(/(?<=[.!?])\s+|\n+/)) {
      if (!/\b(?:attendance|exam(?:ination)?|eligib(?:le|ility)|cgpa|credit)\b/i.test(sentence)) continue;
      for (const number of sentence.match(/\b\d+(?:\.\d+)?\s*(?:%|\b(?:percent(?:age)?|cgpa|credits?)\b)/gi) || []) {
        const key=number.toLowerCase().replace(/\s+/g,'');
        if (!values.has(course)) values.set(course,new Set());
        values.get(course)!.add(key);
      }
    }
  }
  if (values.size<2) return false;
  const distinct = new Set([...values.values()].flatMap(set=>[...set]));
  return distinct.size>1;
}

export async function loadPolicyIndex(): Promise<PolicyIndex | null> {
  if (cachedIndex) return cachedIndex;
  const indexPath = process.env.YITI_POLICY_INDEX_PATH || path.join(process.cwd(), ".data", "policy-index.json.gz");
  try {
    const compressed = await readFile(indexPath);
    const parsed = JSON.parse(gunzipSync(compressed).toString("utf8")) as PolicyIndex;
    if (parsed.schema_version !== 1 || parsed.retrieval !== "bm25" ||
        parsed.document_count !== 24 || !Number.isSafeInteger(parsed.chunk_count) ||
        parsed.chunk_count < 1 || parsed.chunk_count > 10000 || parsed.records.length !== parsed.chunk_count) {
      throw new Error("policy_index_metadata_invalid");
    }
    const chunkIds = new Set<number>();
    const documentIds = new Set<string>();
    for (const record of parsed.records) {
      if (!Number.isSafeInteger(record.chunk_id) || chunkIds.has(record.chunk_id) ||
          typeof record.document_id !== "string" || !record.document_id ||
          typeof record.title !== "string" || !record.title ||
          typeof record.department !== "string" || !record.department ||
          typeof record.content !== "string" || !record.content || record.content.length > 3000 ||
          (record.page !== null && (!Number.isInteger(record.page) || record.page < 1))) {
        throw new Error("policy_index_record_invalid");
      }
      if (record.source_url) {
        const url = new URL(record.source_url);
        if (!['https:', 'http:'].includes(url.protocol) || url.username || url.password) throw new Error("policy_index_url_invalid");
      }
      chunkIds.add(record.chunk_id);
      documentIds.add(record.document_id);
    }
    if (documentIds.size !== parsed.document_count) throw new Error("policy_index_documents_invalid");
    cachedIndex = parsed;
    return parsed;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw new Error("policy_index_invalid");
  }
}

export function requestedDetail(query: string): { name: string; pattern: RegExp } | null {
  for (const [name, requestPattern, valuePattern] of DETAIL_REQUESTS) {
    if (requestPattern.test(query)) return { name, pattern: valuePattern };
  }
  return null;
}

export function evidenceStatus(query: string, results: RetrievedEvidence[]): { status: string; requested_detail: string | null } {
  if (!results.length) return { status: "no_reliable_evidence", requested_detail: null };
  const detail = requestedDetail(query);
  if (!detail) return { status: "relevant_document_found", requested_detail: null };
  if (findExactDetailEvidence(query, results)) {
    return { status: "exact_answer_supported", requested_detail: detail.name };
  }
  return { status: "related_policy_found_detail_missing", requested_detail: detail.name };
}

// Conservative extractive check: the requested subject and value must occur
// together in one sentence, in the routed department. This is not entailment.
export function findExactDetailEvidence(query: string, results: RetrievedEvidence[]): { quote: string; index: number } | null {
  const detail = requestedDetail(query);
  if (!detail) return null;
  const topics = routePolicyQuestion(query);
  if (topics.length !== 1 || !topics[0].department) return null;
  const subjects = queryTerms(query).filter((term) => !BROAD_TERMS.has(term) &&
    !["what", "much", "many", "long", "deadline", "date", "amount", "cost", "price"].includes(term));
  if (!subjects.length) return null;
  const matches: Array<{ quote: string; index: number; value: string }> = [];
  results.forEach((item, index) => {
    if (!departmentFamily(topics[0].department).includes(item.citation.department)) return;
    for (const sentence of item.evidence.split(/(?<=[.!?])\s+|\n+/)) {
      const words = new Set(tokens(sentence));
      if (!subjects.every((subject) => expandTerm(subject).some((term) => words.has(term)))) continue;
      const value = sentence.match(detail.pattern)?.[0];
      if (!value || /\b(?:not|no|unless|except|however|but|although|while|whereas|and|or)\b|[;,]/i.test(sentence)) continue;
      const valueOffset = sentence.indexOf(value);
      const subjectOffsets = subjects.map((subject) => expandTerm(subject).map((term) => sentence.toLowerCase().indexOf(term)).filter((offset) => offset >= 0));
      if (subjectOffsets.some((offsets) => !offsets.some((offset) => offset < valueOffset && valueOffset - offset < 60))) continue;
      const beforeValue = sentence.slice(0, valueOffset);
      if (!/\b(?:is|are|at|of|by|within|before|until|equals?|amounts?\s+to)\s*$/i.test(beforeValue)) continue;
      matches.push({ quote: sentence.trim(), index, value: value.toLowerCase() });
    }
  });
  if (!matches.length || new Set(matches.map((match) => match.value)).size !== 1) return null;
  return matches[0];
}
