import { appendFile, mkdir, stat } from 'node:fs/promises';
import path from 'node:path';

let writes=0;
const allowed=new Set(['gemini_invalid_structure','gemini_invalid_citation','gemini_source_mismatch',
  'gemini_no_supported_claims','gemini_timeout','gemini_network_error','gemini_request_failed',
  'gemini_output_truncated','gemini_output_blocked','gemini_stream_invalid_event','gemini_returned_no_text']);

/** Explicitly enabled local-only, metadata-only diagnostic; never writes prompts or responses. */
export async function recordGenerationFailure(category:string,candidateCount:number):Promise<void> {
  if(process.env.VERCEL || process.env.YITI_LOCAL_DIAGNOSTICS!=='1' || writes>=100) return;
  writes++;
  try {
    const dir=path.join(process.cwd(),'.data','diagnostics');
    const file=path.join(dir,'generation-failures.jsonl');
    await mkdir(dir,{recursive:true});
    const existing=await stat(file).catch(()=>null);
    if(existing && existing.size>=256*1024) return;
    const row={timestamp:new Date().toISOString(),category:allowed.has(category)?category:'other',
      candidate_count:Math.min(40,Math.max(0,Math.floor(candidateCount)))};
    await appendFile(file,JSON.stringify(row)+'\n',{encoding:'utf8',mode:0o600});
  } catch { /* diagnostics must never affect answers */ }
}
