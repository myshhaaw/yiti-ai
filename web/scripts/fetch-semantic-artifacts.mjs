// Optional private build-time provisioning. No network unless explicitly enabled.
import {createHash} from 'node:crypto';
import {mkdir,writeFile,rename} from 'node:fs/promises';
import path from 'node:path';
if (process.env.YITI_SEMANTIC_FETCH !== '1') process.exit(0);
const token=process.env.YITI_POLICY_ARTIFACT_TOKEN?.trim(), repo=process.env.YITI_POLICY_ARTIFACT_REPO?.trim();
if(!token || !repo || !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo)) throw Error('Private semantic artifact repository or token not configured.');
const base=`https://api.github.com/repos/${repo}`, headers={Authorization:`Bearer ${token}`,'X-GitHub-Api-Version':'2022-11-28','User-Agent':'yiti-ai-semantic-build'};
async function get(url,accept){
  const res=await fetch(url,{headers:{...headers,Accept:accept},redirect:'error',signal:AbortSignal.timeout(120000)});
  if(!res.ok) throw Error(`Private semantic artifact request failed (HTTP ${res.status}).`);
  return res;
}
const info=await(await get(base,'application/vnd.github+json')).json();
if(info.private!==true) throw Error('Semantic artifact repository must be private.');
const pinned={
  'vectors.f32':'151bde82242b6fec519120bce4c7cebe2a568ccc7759b83f75f0ea38a6be993f',
  'metadata.json':'043ea30843fa3cfac8b272f7cdcd33a38805c12ba52f3587e4cb33e1c28d505e',
  'model.part1':'f8541ed34f5d0ad1506b42a1fc29847bc6c909a7a7ab024890cc212867d146ff',
  'model.part2':'c23673d814306c475d1c956c95e1902212f7c8e1ce2d207df72fad18790de47f',
  'tokenizer.json':'0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39',
  'tokenizer_config.json':'a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b'
};
const output=path.resolve('.data/semantic');await mkdir(output,{recursive:true});
const parts=[];
for(const [name,expected] of Object.entries(pinned)){
  const response=await get(`${base}/contents/semantic/${name}?ref=main`,'application/vnd.github.raw+json');
  const declared=Number(response.headers.get('content-length')||0);
  if(declared>100_000_000) throw Error('Semantic artifact exceeds allowed size.');
  const bytes=Buffer.from(await response.arrayBuffer());
  if(bytes.length>65_000_000 || createHash('sha256').update(bytes).digest('hex')!==expected) throw Error(`Semantic artifact ${name} failed verification.`);
  if(name.startsWith('model.part')) parts.push(bytes);
  else {const temp=path.join(output,name+'.tmp');await writeFile(temp,bytes,{mode:0o600});await rename(temp,path.join(output,name));}
}
const model=Buffer.concat(parts);
if(createHash('sha256').update(model).digest('hex')!=='4a071b5efc28a25a60f62cba8be3c4eefc5a97efdb81357e84feaa0a7a0b4ad8') throw Error('Semantic model checksum mismatch.');
await writeFile(path.join(output,'model.onnx.tmp'),model,{mode:0o600});await rename(path.join(output,'model.onnx.tmp'),path.join(output,'model.onnx'));
console.log('Private semantic artifacts provisioned and verified.');
