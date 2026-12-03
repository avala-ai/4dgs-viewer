/** Decode local indexed chunks off the UI thread, sharing their typed arrays by transfer. */
export function localChunkReader(file, signal, source, readOnMainThread) {
  if (!file || signal?.aborted || typeof Worker === "undefined") return readOnMainThread;

  let worker;
  try {
    worker = new Worker(new URL("./chunkWorker.js", import.meta.url), { type: "module" });
    worker.postMessage({ file });
  } catch {
    worker?.terminate();
    return readOnMainThread;
  }

  let nextId = 0;
  let lastBytes = 0;
  let lastReads = 0;
  const requests = new Map();
  const stop = () => {
    worker?.terminate();
    worker = null;
    signal?.removeEventListener("abort", stop);
    for (const resolve of requests.values()) resolve(null);
    requests.clear();
  };
  worker.onerror = stop;
  worker.onmessageerror = stop;
  worker.onmessage = ({ data: { id, chunk, failed, bytesRead, reads } }) => {
    source.bytes += bytesRead - lastBytes;
    source.reads += reads - lastReads;
    lastBytes = bytesRead;
    lastReads = reads;
    const resolve = requests.get(id);
    requests.delete(id);
    resolve?.(failed ? null : chunk);
  };
  signal?.addEventListener("abort", stop, { once: true });

  return async (entry) => {
    if (worker === null) return readOnMainThread(entry);
    const id = nextId++;
    const chunk = await new Promise((resolve) => {
      requests.set(id, resolve);
      try {
        worker.postMessage({ id, entry });
      } catch {
        stop();
      }
    });
    // Let the original decoder report SDK error types and refusal codes.
    return chunk ?? readOnMainThread(entry);
  };
}
