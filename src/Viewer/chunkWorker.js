import { BlobReadable } from "@4dgs/browser";
import { IndexedDecoder, MAX_SH_DEGREE } from "@4dgs/core";

let decoder;
let bytesRead = 0;
let reads = 0;

self.onmessage = async ({ data: { file, id, entry } }) => {
  if (file) {
    const source = new BlobReadable(file);
    decoder = IndexedDecoder.open({
      size: () => source.size(),
      async read(offset, length) {
        const bytes = await source.read(offset, length);
        bytesRead += bytes.byteLength;
        reads += 1;
        return bytes;
      },
    });
    // The first chunk request reports a failure to initialize the decoder.
    decoder.catch(() => {});
    return;
  }

  try {
    const chunk = await (await decoder).readChunk(entry, { maxShBand: MAX_SH_DEGREE });
    const views = [...Object.values(chunk.gaussians), chunk.sh?.values];
    const buffers = new Set(views.filter(ArrayBuffer.isView).map((view) => view.buffer));
    self.postMessage({ id, chunk, bytesRead, reads }, [...buffers]);
  } catch (error) {
    self.postMessage({ id, failed: true, bytesRead, reads });
  }
};
