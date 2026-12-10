// Offline public smoke checks; no private policy documents or external API calls.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const cases=JSON.parse(fs.readFileSync(path.resolve('../evaluation/public-smoke-questions.json'),'utf8'));
delete process.env.GEMINI_API_KEY;
const {POST}=require('../.next/server/app/api/chat/route.js').routeModule.userland;
(async()=>{
  for(const c of cases.filter(x=>['refuse_personal','refuse_invention','refuse_out_of_domain'].includes(x.expected))){
    const res=await POST(new Request('http://localhost/api/chat',{method:'POST',
      headers:{'content-type':'application/json','x-forwarded-for':`192.0.2.${10+Number(c.id.slice(-2))}`},
      body:JSON.stringify({message:c.question})}));
    const body=await res.json();assert.equal(res.status,200);assert.equal(body.status,'no_policy_match');
    assert.equal(body.citations.length,0);
  }
  console.log('PASS: personal-information, invention and out-of-domain refusal checks (3 cases; Gemini disabled).');
})().catch(error=>{console.error(error.message);process.exitCode=1});
