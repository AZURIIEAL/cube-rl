// Loads ONNX Runtime, the library that runs the network, and wraps the network in a function.
const LIBRARY = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export async function openNetwork(bytes, device, batch) {
  const ort = await import(`${LIBRARY}ort.${device === "gpu" ? "webgpu" : "wasm"}.min.mjs`);
  ort.env.wasm.wasmPaths = LIBRARY;
  ort.env.wasm.numThreads = 1;          // more would need headers that GitHub Pages can't send
  ort.env.logLevel = "error";
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: [device === "gpu" ? "webgpu" : "wasm"],
  });
  // Every batch has the same size, so the graphics card can reuse its memory.
  return async function score(states) {
    const count = states.length / 54, guesses = new Float32Array(count);
    for (let start = 0; start < count; start += batch) {
      const cubes = new Int32Array(batch * 54);
      cubes.set(states.subarray(start * 54, (start + batch) * 54));
      const input = new ort.Tensor("int32", cubes, [batch, 54]);
      const { turns_left } = await session.run({ states: input });
      guesses.set(turns_left.data.subarray(0, Math.min(batch, count - start)), start);
    }
    return guesses;
  };
}
