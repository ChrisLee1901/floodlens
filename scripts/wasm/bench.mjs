// Time one 512 x 512 tile with onnxruntime-web, WASM, one thread (GitHub Pages cannot set the
// headers that threads need).
//   npm ci --prefix scripts/wasm
//   node scripts/wasm/bench.mjs runs/kaggle/evaluate/model-int8.onnx runs/kaggle/evaluate/sample_input.bin
import { readFileSync } from "node:fs";
import os from "node:os";
import * as ort from "onnxruntime-web/wasm";

const [modelPath, inputPath, runs = "10", channels = "4"] = process.argv.slice(2);
if (!modelPath) throw new Error("usage: node bench.mjs <model.onnx> [input.bin] [runs] [channels]");
ort.env.wasm.numThreads = 1;

const shape = [1, Number(channels), 512, 512];
const size = shape.reduce((a, b) => a * b);
let input = Float32Array.from({ length: size }, (_, i) => Math.sin(i)); // noise-like fallback
if (inputPath) {
  const raw = readFileSync(inputPath);
  if (raw.byteLength !== size * 4) throw new Error(`${inputPath}: ${raw.byteLength} bytes`);
  input = new Float32Array(new Uint8Array(raw).buffer);
}

const model = readFileSync(modelPath);
let start = performance.now();
const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
const loadMs = performance.now() - start;

const times = [];
let logits;
for (let i = 0; i <= Number(runs); i++) {
  start = performance.now();
  ({ logits } = await session.run({ input: new ort.Tensor("float32", input, shape) }));
  times.push(performance.now() - start);
}
if (logits.dims.join() !== "1,3,512,512" || !logits.data.every(Number.isFinite)) {
  throw new Error(`bad output: ${logits.dims}`);
}
const [first, ...rest] = times;
rest.sort((a, b) => a - b);
const median = rest[Math.floor(rest.length / 2)] ?? first;
const round = (ms) => Math.round(ms);
console.log(
  JSON.stringify({
    model: modelPath,
    mb: +(model.length / 1e6).toFixed(1),
    ort: ort.env.versions.web,
    node: process.version,
    cpu: os.cpus()[0].model.trim(),
    threads: ort.env.wasm.numThreads,
    load_ms: round(loadMs),
    first_ms: round(first),
    median_ms: round(median),
    max_ms: round(rest.at(-1) ?? first),
    target_ms: 3000,
    target_met: median <= 3000,
  }),
);
