import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { Tokenizer } from "@huggingface/tokenizers";
import type { PolicyIndex } from "@/lib/policy-search";

type Entry = { document_id: string; chunk_id: number };
type Metadata = { schema: number; count: number; dimension: number; policy_sha256: string; vector_sha256: string; records: Entry[] };
export type SemanticCandidate = Entry & { score: number };
const hash = (value: Buffer) => createHash("sha256").update(value).digest("hex");
const POLICY_SHA = "7b132877cecb6dde9f2c28e0c23b1fed65dbc21c153e164e88a55e200b80fc9b";
const VECTOR_SHA = "151bde82242b6fec519120bce4c7cebe2a568ccc7759b83f75f0ea38a6be993f";
const META_SHA = "043ea30843fa3cfac8b272f7cdcd33a38805c12ba52f3587e4cb33e1c28d505e";
const MODEL_SHA = "4a071b5efc28a25a60f62cba8be3c4eefc5a97efdb81357e84feaa0a7a0b4ad8";
const TOKENIZER_SHA = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39";
const CONFIG_SHA = "a1d6bc8734a6f635dc158508beF000f8e2e5a759c7d92f984b2c86e5ff53425b".toLowerCase();

type Ort = typeof import("onnxruntime-node");
type Engine = { tokenizer: Tokenizer; ort: Ort; session: import("onnxruntime-node").InferenceSession; vectors: Buffer; metadata: Metadata };
let enginePromise: Promise<Engine> | undefined;

async function loadEngine(index: PolicyIndex): Promise<Engine> {
  const dir = process.env.YITI_SEMANTIC_DIR || path.join(process.cwd(), ".data", "semantic");
  const modelPath = process.env.YITI_ONNX_MODEL_PATH || path.join(dir, "model.onnx");
  const tokenizerPath = process.env.YITI_TOKENIZER_PATH || path.join(dir, "tokenizer.json");
  const configPath = process.env.YITI_TOKENIZER_CONFIG_PATH || path.join(dir, "tokenizer_config.json");
  const policyPath = process.env.YITI_POLICY_INDEX_PATH || path.join(process.cwd(), ".data", "policy-index.json.gz");
  const [metaBytes, vectors, modelBytes, tokenizerBytes, configBytes, policyBytes] = await Promise.all([
    readFile(path.join(dir, "metadata.json")), readFile(path.join(dir, "vectors.f32")), readFile(modelPath),
    readFile(tokenizerPath), readFile(configPath), readFile(policyPath),
  ]);
  if (hash(metaBytes)!==META_SHA || hash(vectors)!==VECTOR_SHA || hash(modelBytes)!==MODEL_SHA ||
      hash(tokenizerBytes)!==TOKENIZER_SHA || hash(configBytes)!==CONFIG_SHA || hash(policyBytes)!==POLICY_SHA) throw Error("semantic_artifact_checksum_mismatch");
  const metadata = JSON.parse(metaBytes.toString("utf8")) as Metadata;
  if (metadata.schema!==1 || metadata.count!==1370 || metadata.dimension!==384 || metadata.records.length!==1370 ||
      metadata.policy_sha256!==POLICY_SHA || metadata.vector_sha256!==VECTOR_SHA || vectors.length!==1370*384*4) throw Error("semantic_artifact_invalid");
  const docs = new Map(index.records.map(record => [record.chunk_id,record.document_id]));
  if (new Set(metadata.records.map(r=>r.chunk_id)).size!==1370 || metadata.records.some(r=>docs.get(r.chunk_id)!==r.document_id)) throw Error("semantic_mapping_invalid");
  const tokenizer = new Tokenizer(JSON.parse(tokenizerBytes.toString("utf8")), JSON.parse(configBytes.toString("utf8")));
  const ort = await import("onnxruntime-node");
  const session = await ort.InferenceSession.create(modelPath,{ executionProviders:["cpu"], intraOpNumThreads:1 });
  return { tokenizer, ort, session, vectors, metadata };
}

export async function nodeSemanticEmbedding(index: PolicyIndex, query: string): Promise<Float32Array> {
  enginePromise ??= loadEngine(index).catch(error => { enginePromise = undefined; throw error; });
  const engine = await enginePromise;
  let ids = engine.tokenizer.encode("query: " + query.trim()).ids;
  if (ids.length > 512) ids = [...ids.slice(0,511), ids[ids.length-1]];
  const input = BigInt64Array.from(ids, x=>BigInt(x));
  const mask = BigInt64Array.from(ids, ()=>BigInt(1));
  const output = await engine.session.run({input_ids:new engine.ort.Tensor("int64",input,[1,ids.length]), attention_mask:new engine.ort.Tensor("int64",mask,[1,ids.length])});
  const hidden = output.last_hidden_state.data as Float32Array;
  const queryVector = new Float32Array(384);
  for (let t=0;t<ids.length;t++) for(let j=0;j<384;j++) queryVector[j]+=hidden[t*384+j]/ids.length;
  let norm=0; for(const x of queryVector) norm+=x*x;
  norm=Math.sqrt(norm); if (!Number.isFinite(norm)||norm===0) throw Error("semantic_query_invalid");
  for(let j=0;j<384;j++) queryVector[j]/=norm;
  return queryVector;
}

export async function nodeSemanticCandidates(index: PolicyIndex, query: string, limit = 20): Promise<SemanticCandidate[]> {
  const queryVector = await nodeSemanticEmbedding(index,query);
  const engine = await enginePromise!;
  const candidates = engine.metadata.records.map((record,i)=>{
    let score=0; for(let j=0;j<384;j++) score+=queryVector[j]*engine.vectors.readFloatLE((i*384+j)*4);
    return {...record,score};
  });
  return candidates.sort((a,b)=>b.score-a.score || a.chunk_id-b.chunk_id).slice(0,limit);
}
