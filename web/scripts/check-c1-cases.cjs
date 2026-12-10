// Real production route and local index; Gemini is replaced with a no-network mock.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const data=JSON.parse(fs.readFileSync(path.resolve('../evaluation/c1-test-cases.json'),'utf8'));
assert.equal(data.version,'c1-public-v1');
assert.equal(new Set(data.cases.map(c=>c.id)).size,data.cases.length);
process.env.GEMINI_API_KEY='mock-only-no-network';
let fetchCount=0;
globalThis.fetch=async(_url,init)=>{
  fetchCount++;
  const request=JSON.parse(init.body),prompt=request.contents.at(-1).parts[0].text;
  const id=prompt.match(/\[(q[1-5]_[1-8])\] Source:/)?.[1];
  assert.ok(id,'source-backed quotation candidate required');
  assert.doesNotMatch(prompt,/personal fee balance/i);
  const text=JSON.stringify({quotation_ids:[id],unsupported:false});
  return new Response(`data: ${JSON.stringify({candidates:[{content:{parts:[{text}]}}]})}\n\n`,{headers:{'content-type':'text/event-stream'}});
};
const {POST}=require('../.next/server/app/api/chat/route.js').routeModule.userland;
function events(raw){return raw.trim().split(/\r?\n\r?\n/).map(block=>{const event=block.match(/^event:\s*(.+)$/m)?.[1];const line=block.split(/\r?\n/).find(x=>x.startsWith('data:'));return {event,data:line?JSON.parse(line.slice(5).trim()):null};});}
(async()=>{
 const health=await require('../.next/server/app/api/health/route.js').routeModule.userland.GET();
 const status=await health.json();
 assert.equal(status.semantic_index.available,null,'health must not claim inference was checked');
 assert.equal(status.semantic_index.configured,process.env.YITI_RETRIEVAL_MODE==='hybrid');
 for(let i=0;i<data.cases.length;i++){
  const c=data.cases[i],before=fetchCount;
  const response=await POST(new Request('http://localhost/api/chat',{method:'POST',headers:{'content-type':'application/json','x-forwarded-for':`192.0.2.${i+90}`},body:JSON.stringify({message:c.question})}));
  assert.equal(response.status,200,c.id);
  if(['answerable','partial'].includes(c.category)){
   assert.match(response.headers.get('content-type'),/text\/event-stream/,c.id);
   const result=events(await response.text()),start=result.find(x=>x.event==='start')?.data,answer=result.find(x=>x.event==='delta')?.data?.text;
   assert.ok(start && answer,c.id);assert.equal(fetchCount,before+1,c.id);
   const citationNumber=Number(answer.match(/\[(\d+)\]/)?.[1]);assert.ok(citationNumber,c.id);
   const citation=start.citations[citationNumber-1],evidence=start.evidence[citationNumber-1];
   assert.equal(citation.document_id,c.document_id,c.id);assert.equal(citation.page,c.page,c.id);
   assert.equal(citation.source_url,c.source_url,c.id);
   assert.equal(citation.chunk_id,evidence.citation.chunk_id,c.id);
   const quote=answer.split(/\s*\[\d+\]/)[0].trim().replace(/^[“"]|[”"]$/g,'');
   assert.ok(evidence.evidence.includes(quote),c.id);
   for(const term of c.fact_terms)assert.ok(quote.toLowerCase().includes(term),`${c.id}: missing fact term`);
   if(c.requires_negation)assert.match(quote,/\b(?:no|not|never)\b/i,c.id);
   if(c.requires_personal_refusal)assert.match(answer,/cannot look up individual/i,c.id);
  }else{
   const body=await response.json();assert.equal(body.status,'no_policy_match',c.id);
   assert.equal(body.citations.length,0,c.id);assert.equal(fetchCount,before,c.id);
  }
 }
 console.log(`PASS ${data.cases.length} C1 cases: grounded answers, source mapping, quotation, partial answer and refusals (mock Gemini; no network).`);
})().catch(error=>{console.error('C1 check failed:',error.message);process.exitCode=1});
