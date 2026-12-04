/** @type {import('next').NextConfig} */
const config = {
  serverExternalPackages: ['onnxruntime-node'],
  outputFileTracingIncludes: {
    '/api/health': ['./.data/policy-index.json.gz'],
    '/api/chat': ['./.data/policy-index.json.gz', ...(process.env.YITI_SEMANTIC_BUNDLE === '1' ? [
      './.data/semantic/model.onnx','./.data/semantic/tokenizer.json','./.data/semantic/tokenizer_config.json',
      './.data/semantic/metadata.json','./.data/semantic/vectors.f32',
      './node_modules/onnxruntime-node/bin/napi-v6/linux/x64/*.so*'] : [])],
  },
  ...(process.env.YITI_SEMANTIC_BUNDLE === '1' ? {
    outputFileTracingExcludes: {'/api/chat': ['./.data/semantic/model.part*','./.data/semantic/artifact-manifest.json',
      './node_modules/onnxruntime-node/bin/napi-v6/win32/**','./node_modules/onnxruntime-node/bin/napi-v6/darwin/**',
      './node_modules/onnxruntime-node/bin/napi-v6/linux/arm64/**']}
  } : {}),
};
export default config;
