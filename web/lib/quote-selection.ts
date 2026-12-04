import type { RetrievedEvidence } from "./policy-search";

export type QuoteCandidate = { id: string; source: number; quote: string; documentId: string; chunkId: number };
const ignored = new Set(('a an and are as at be can could did do does for from had has have how i in is it its may me my of on or our please should shall the their there these they this to us was were what when where which who why will with would you your any some much many requirement requirements rule rules policy policies university bennett campus hostel student students resident residents allowed allow permitted require required must need needed').split(' '));
const aliases: Record<string,string> = {fees:'fee',payments:'payment',paid:'pay',payable:'pay',
  pets:'pet',valuables:'valuable',belongings:'belonging',locking:'lock',locked:'lock',locks:'lock',
  requirements:'requirement',attending:'attendance',classes:'class',lectures:'class',refunds:'refund',
  warden:'warden',administrator:'administrator',residents:'resident'};
function words(text:string):string[] {
  return (text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]).map(x=>aliases[x]||x);
}
function validUrl(value:string|null):boolean {
  if(!value) return false;
  try {const u=new URL(value);return ['https:','http:'].includes(u.protocol)&&!u.username&&!u.password;} catch {return false;}
}

/** Only complete, source-bound sentences with independently checked subject coverage. */
export function prepareQuotes(question:string,evidence:RetrievedEvidence[]):QuoteCandidate[] {
  const terms=[...new Set(words(question).filter(x=>!ignored.has(x)&&x.length>2))];
  if(!terms.length || terms.length>12) return [];
  const out:QuoteCandidate[]=[];
  evidence.slice(0,5).forEach((item,sourceIndex)=>{
    if(!item.citation || typeof item.citation.document_id!=='string' || !item.citation.document_id ||
       !Number.isSafeInteger(item.citation.chunk_id) || !validUrl(item.citation.source_url)) return;
    const text=item.evidence;
    const parts=[...text.matchAll(/([^.!?]+[.!?])(?=\s|$)/gu)];
    let count=0;
    for(let i=0;i<parts.length;i++){
      let quoteStart=parts[i].index! + parts[i][0].indexOf(parts[i][1]);
      let quote=parts[i][1].trim().replace(/^\d+\s+/, '');
      if(quote.length<24||quote.length>650||!/^[\p{Lu}\d]/u.test(quote)) continue;
      if(/^(?:they|he|she|it|these|those|such)\b/i.test(quote)) {
        const previous=parts[i-1];
        if(!previous) continue;
        const currentWords=new Set(words(quote));
        // Only carry a clear human/institutional antecedent and its responsibility
        // from the previous sentence; substantive topics must occur in this sentence.
        if(!/\b(?:students?|residents?|employees?|university|warden|administrator)\b/i.test(previous[1]) ||
           !terms.filter(term=>term!=='responsible'&&term!=='responsibility').every(term=>currentWords.has(term))) continue;
        const context=text.slice(previous.index!+previous[0].indexOf(previous[1]),parts[i].index!+parts[i][0].length).trim();
        if(context.length>900 || !/^[\p{Lu}\d]/u.test(context)) continue;
        quoteStart=previous.index!+previous[0].indexOf(previous[1]);
        quote=context;
      }
      // Include an immediately following explicit exception, never hide it.
      const next=parts[i+1]?.[1]?.trim();
      if(next && /^(?:however|unless|except|nevertheless)\b/i.test(next)) {
        const combined=text.slice(quoteStart, parts[i+1].index!+parts[i+1][0].length).trim();
        if(combined.length>900) continue;
        quote=combined;
      }
      // A pronoun alone cannot identify its subject without the prior sentence.
      if(/^(?:they|he|she|it|these|those|such)\b/i.test(quote)) continue;
      // Avoid accepting an unrelated clause merely because another clause matches.
      const clauses=quote.split(/;|\b(?:whereas|while)\b/i);
      if(clauses.length>1) continue;
      // A shared word in one clause cannot establish support for a separate claim.
      if(/\b(?:is|are|shall|must|may|will|can)\b[^.!?]*\b(?:and|but|or)\b[^.!?]*\b(?:is|are|shall|must|may|will|can)\b/i.test(quote)) continue;
      const present=new Set(words(quote));
      if(!terms.every(term=>present.has(term))) continue;
      const joinedClauses=quote.split(/\b(?:and|but|or)\b/i);
      if(joinedClauses.length>1 && !joinedClauses.some(clause=>{
        const clauseWords=new Set(words(clause));return terms.every(term=>clauseWords.has(term));
      })) continue;
      if(/^\s*who\b/i.test(question) && !/\b(?:students?|residents?|warden|administrator|registrar|dean|committee|authority|officer|department|university|faculty|guardians?)\b/i.test(quote)) continue;
      if(!/\b(?:is|are|shall|must|may|will|can|cannot|prohibit\w*|permit\w*|allow\w*|require\w*|pay\w*|responsib\w*|entitl\w*|eligible|not|no)\b/i.test(quote)) continue;
      if(!text.includes(quote)) continue;
      out.push({id:`q${sourceIndex+1}_${++count}`,source:sourceIndex+1,quote,documentId:item.citation.document_id,chunkId:item.citation.chunk_id});
      if(count>=8) break;
    }
  });
  return out;
}

export function deterministicAnswer(candidates:QuoteCandidate[]):string|null {
  if(hasConflictingEvidence(candidates)) return null;
  const unique=new Map(candidates.map(c=>[c.quote,c]));
  if(unique.size!==1) return null; // competing or ambiguous evidence needs review
  const c=[...unique.values()][0];
  return `The policy states: “${c.quote}” [${c.source}]`;
}

/** Conservative conflict signal; finding no conflict is not proof of consistency. */
export function hasConflictingEvidence(candidates:QuoteCandidate[]):boolean {
  let positive=false,negative=false;
  const numeric=new Set<string>();
  for(const item of candidates){
    if(/\b(?:not|no|prohibit\w*|forbid\w*|never)\b/i.test(item.quote)) negative=true;
    else if(/\b(?:allowed|permitted|may|can)\b/i.test(item.quote)) positive=true;
    for(const match of item.quote.matchAll(/\b\d+(?:\.\d+)?\s*(?:%|percent\b|days?\b|hours?\b|weeks?\b)/gi)) numeric.add(match[0].toLowerCase().replace(/\s+/g,''));
  }
  return (positive&&negative)||numeric.size>1;
}
