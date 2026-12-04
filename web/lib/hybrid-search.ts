import { eligiblePolicyEvidence, routePolicyQuestion, type PolicyIndex, type RetrievedEvidence } from "@/lib/policy-search";
import { nodeSemanticCandidates } from "@/lib/node-semantic";

export async function hybridSearch(index: PolicyIndex, query: string, lexical: RetrievedEvidence[], department?: string | null): Promise<{results: RetrievedEvidence[]; mode: string; semanticOnly?: boolean}> {
  if (process.env.YITI_RETRIEVAL_MODE !== "hybrid") return { results: lexical, mode: "keyword + routed BM25" };
  let dense;
  try { dense = await nodeSemanticCandidates(index,query); }
  catch { return { results: lexical, mode: "keyword + routed BM25 (semantic unavailable)" }; }
  const key = (item: RetrievedEvidence) => `${item.citation.document_id}:${item.citation.chunk_id}`;
  const eligible = new Map(eligiblePolicyEvidence(index, query, department).map(item => [key(item), item]));
  const scored = new Map<string, {item: RetrievedEvidence; score: number}>();
  lexical.forEach((item, i) => scored.set(key(item), { item, score: 1 / (61 + i) }));
  dense.forEach((item, i) => {
    const k = `${item.document_id}:${item.chunk_id}`;
    const admitted = eligible.get(k);
    if (!admitted) return;
    const entry = scored.get(k) ?? { item: admitted, score: 0 };
    entry.score += 1 / (61 + i);
    scored.set(k, entry);
  });
  const results = [...scored.values()].sort((a,b)=>b.score-a.score || a.item.citation.chunk_id-b.item.citation.chunk_id)
    .slice(0,8).map(x=>x.item);
  if (!results.length) {
    // Candidate relevance is deliberately separate from answer sufficiency.
    // A high semantic score plus matching policy department can surface a
    // related passage without claiming that it answers the question.
    const departments = new Set(routePolicyQuestion(query,department).map(x=>x.department).filter(Boolean));
    const records = new Map(index.records.map(record=>[record.chunk_id,record]));
    const related: RetrievedEvidence[] = [];
    for (const candidate of dense) {
      const r=records.get(candidate.chunk_id);
      if (!r || r.document_id!==candidate.document_id || candidate.score<0.86 || !departments.has(r.department) || !r.source_url) continue;
      related.push({ evidence:r.content.slice(0,3000), citation:{title:r.title,source_url:r.source_url,
        department:r.department,file_path:r.file_path,page:r.page,heading:r.heading,policy_date:r.policy_date,
        label:r.title+(r.page?`, p. ${r.page}`:r.heading?` — ${r.heading}`:""),
        complete:Boolean(r.source_url&&(r.page!==null||r.heading)),document_id:r.document_id,chunk_id:r.chunk_id},
        term_coverage:0,matched_terms:[],retrieval_source:"semantic",score:candidate.score });
      if (related.length===3) break;
    }
    if (related.length) return {results:related,mode:"E5 related passages (answer not verified)",semanticOnly:true};
  }
  return {results, mode: "BM25 + E5 RRF (lexical evidence gate)"};
}
