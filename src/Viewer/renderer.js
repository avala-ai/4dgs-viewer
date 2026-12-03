/**
 * High-performance WebGL2 4D Gaussian Splat rasterizer for 4dgs scenes.
 *
 * Optimizations while preserving exact spec semantics:
 * - GPU-side 4D temporal evaluation: `pos + motion*(t - mu_t)` & `alpha * exp(-0.5*((t-mu_t)/sigma_t)^2)`
 *   evaluated directly in the vertex shader via the `u_time` uniform
 * - Ahead-of-playback chunk uploads with bounded GPU residency for large indexed scenes
 * - Prefix reuse for temporal batches outside that cache
 * - GPU-side spherical harmonics (SH1-SH3) evaluated in the vertex shader
 * - 16-bit O(N) counting sort with camera/time sort caching
 * - Allocation-free covariance packing
 */

const TEXTURE_WIDTH = 1024;
const QUAD_RADIUS = 3.0;
const DILATION = 0.3;
const SORT_BUCKETS = 65536;
// Allow room for the next chunks while the current ones are still drawn.
const MAX_TEMPORAL_CACHE_HEADROOM = 500_000;
const TEMPORAL_UPLOAD_SLICE = 32_768;

const VERTEX_SHADER = `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D u_geometry;
uniform sampler2D u_colour;
uniform sampler2D u_sh;
uniform sampler2D u_temporal;
uniform int u_isTemporal;
uniform float u_time;
uniform float u_cutoff;
uniform int u_shDegree;
uniform int u_shCoeffs;
uniform int u_shTexels;
uniform mat4 u_view;
uniform mat4 u_projection;
uniform vec3 u_eye;
uniform vec2 u_focal;
uniform vec2 u_viewport;
uniform float u_near;

in vec2 a_corner;
in uint a_index;

out vec4 v_colour;
out vec2 v_offset;

ivec2 texelAt(int width, int i) {
  return ivec2(i % width, i / width);
}

float linearToSrgb(float v) {
  return v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

float shCoeff(int shWidth, int baseTexel, int idx) {
  int t = idx >> 2;
  int lane = idx & 3;
  vec4 v = texelFetch(u_sh, texelAt(shWidth, baseTexel + t), 0);
  float raw = lane == 0 ? v.x : (lane == 1 ? v.y : (lane == 2 ? v.z : v.w));
  return raw * 8.0 - 4.0;
}

vec3 evalSH(int gaussian, vec3 pos, vec3 dc) {
  if (u_shDegree <= 0 || u_shCoeffs <= 0 || u_shTexels <= 0) return dc;
  vec3 dir = pos - u_eye;
  float len = length(dir);
  if (len > 1e-8) dir /= len;
  float x = dir.x, y = dir.y, z = dir.z;
  float xx = x * x, yy = y * y, zz = z * z;
  float xy = x * y, yz = y * z, xz = x * z;

  int shWidth = textureSize(u_sh, 0).x;
  int baseTexel = gaussian * u_shTexels;
  vec3 rgb = dc;

  for (int c = 0; c < 3; c++) {
    int off = c * u_shCoeffs;
    float s = 0.4886025119029199 * (
      -y * shCoeff(shWidth, baseTexel, off + 0)
      + z * shCoeff(shWidth, baseTexel, off + 1)
      - x * shCoeff(shWidth, baseTexel, off + 2)
    );
    if (u_shDegree >= 2) {
      s +=
        1.0925484305920792 * xy * shCoeff(shWidth, baseTexel, off + 3)
        - 1.0925484305920792 * yz * shCoeff(shWidth, baseTexel, off + 4)
        + 0.31539156525252005 * (2.0 * zz - xx - yy) * shCoeff(shWidth, baseTexel, off + 5)
        - 1.0925484305920792 * xz * shCoeff(shWidth, baseTexel, off + 6)
        + 0.5462742152960396 * (xx - yy) * shCoeff(shWidth, baseTexel, off + 7);
    }
    if (u_shDegree >= 3) {
      s +=
        -0.5900435899266435 * y * (3.0 * xx - yy) * shCoeff(shWidth, baseTexel, off + 8)
        + 2.890611442640554 * x * y * z * shCoeff(shWidth, baseTexel, off + 9)
        - 0.4570457994644658 * y * (4.0 * zz - xx - yy) * shCoeff(shWidth, baseTexel, off + 10)
        + 0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * shCoeff(shWidth, baseTexel, off + 11)
        - 0.4570457994644658 * x * (4.0 * zz - xx - yy) * shCoeff(shWidth, baseTexel, off + 12)
        + 1.445305721320277 * z * (xx - yy) * shCoeff(shWidth, baseTexel, off + 13)
        - 0.5900435899266435 * x * (xx - 3.0 * yy) * shCoeff(shWidth, baseTexel, off + 14);
    }
    if (c == 0) rgb.r += s;
    else if (c == 1) rgb.g += s;
    else rgb.b += s;
  }
  return rgb;
}

void main() {
  int gaussian = int(a_index);
  int width = textureSize(u_geometry, 0).x;
  vec4 g0 = texelFetch(u_geometry, texelAt(width, gaussian * 3), 0);
  vec4 g1 = texelFetch(u_geometry, texelAt(width, gaussian * 3 + 1), 0);
  vec4 g2 = texelFetch(u_geometry, texelAt(width, gaussian * 3 + 2), 0);

  vec3 worldPos = g0.xyz;
  float alpha = g0.w;
  if (u_isTemporal != 0) {
    int tWidth = textureSize(u_temporal, 0).x;
    vec4 tp0 = texelFetch(u_temporal, texelAt(tWidth, gaussian * 2), 0);
    vec4 tp1 = texelFetch(u_temporal, texelAt(tWidth, gaussian * 2 + 1), 0);
    float dt = u_time - tp0.w;
    worldPos += tp0.xyz * dt;
    float invSig = tp1.x;
    if (invSig > 0.0) {
      float z = dt * invSig;
      float marginal = exp(-0.5 * z * z);
      if (marginal < u_cutoff) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      alpha *= marginal;
    }
  }

  vec4 viewPosition = u_view * vec4(worldPos, 1.0);
  if (-viewPosition.z < u_near) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  mat3 sigma = mat3(
    g1.x, g1.y, g1.z,
    g1.y, g2.x, g2.y,
    g1.z, g2.y, g2.z
  );
  mat3 rotation = mat3(u_view);
  mat3 sigmaCamera = rotation * sigma * transpose(rotation);

  float invZ = 1.0 / viewPosition.z;
  vec3 jacobianX = vec3(-u_focal.x * invZ, 0.0, u_focal.x * viewPosition.x * invZ * invZ);
  vec3 jacobianY = vec3(0.0, -u_focal.y * invZ, u_focal.y * viewPosition.y * invZ * invZ);

  float a = dot(jacobianX, sigmaCamera * jacobianX) + ${DILATION.toFixed(1)};
  float b = dot(jacobianX, sigmaCamera * jacobianY);
  float c = dot(jacobianY, sigmaCamera * jacobianY) + ${DILATION.toFixed(1)};

  float middle = 0.5 * (a + c);
  float radius = sqrt(max(middle * middle - (a * c - b * b), 0.0));
  float major = middle + radius;
  float minor = max(middle - radius, 0.0);
  if (major <= 0.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec2 axis1 = abs(b) < 1e-9 ? (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0))
                             : normalize(vec2(b, major - a));
  vec2 axis2 = vec2(-axis1.y, axis1.x);

  vec2 offsetPixels = ${QUAD_RADIUS.toFixed(1)} *
    (a_corner.x * axis1 * sqrt(major) + a_corner.y * axis2 * sqrt(minor));

  vec4 clip = u_projection * viewPosition;
  gl_Position = vec4(clip.xy + offsetPixels * 2.0 / u_viewport * clip.w, clip.z, clip.w);

  vec3 dc = texelFetch(u_colour, texelAt(textureSize(u_colour, 0).x, gaussian), 0).rgb;
  vec3 linear = clamp(evalSH(gaussian, worldPos, dc), 0.0, 1.0);
  vec3 srgb = vec3(linearToSrgb(linear.r), linearToSrgb(linear.g), linearToSrgb(linear.b));
  v_colour = vec4(srgb, alpha);
  v_offset = a_corner * ${QUAD_RADIUS.toFixed(1)};
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec4 v_colour;
in vec2 v_offset;

out vec4 fragment;

void main() {
  float power = -0.5 * dot(v_offset, v_offset);
  float alpha = v_colour.a * exp(power);
  if (alpha < 1.0 / 255.0) discard;
  fragment = vec4(v_colour.rgb * alpha, alpha);
}
`;

/** A WebGL device limit or allocation failure, not a verdict about the file's bytes. */
export class RendererCapabilityError extends Error {
  constructor(message) {
    super(message);
    this.name = "RendererCapabilityError";
  }
}

export class SplatRenderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
      powerPreference: "high-performance",
    });
    if (gl === null) {
      throw new RendererCapabilityError(
        "this browser did not give the page a WebGL2 context, which the viewer needs",
      );
    }
    this.gl = gl;
    this.canvas = canvas;
    this.contextLossExtension = gl.getExtension("WEBGL_lose_context");
    this.program = linkProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER);
    this.uniforms = {
      geometry: gl.getUniformLocation(this.program, "u_geometry"),
      colour: gl.getUniformLocation(this.program, "u_colour"),
      sh: gl.getUniformLocation(this.program, "u_sh"),
      temporal: gl.getUniformLocation(this.program, "u_temporal"),
      isTemporal: gl.getUniformLocation(this.program, "u_isTemporal"),
      time: gl.getUniformLocation(this.program, "u_time"),
      cutoff: gl.getUniformLocation(this.program, "u_cutoff"),
      shDegree: gl.getUniformLocation(this.program, "u_shDegree"),
      shCoeffs: gl.getUniformLocation(this.program, "u_shCoeffs"),
      shTexels: gl.getUniformLocation(this.program, "u_shTexels"),
      view: gl.getUniformLocation(this.program, "u_view"),
      projection: gl.getUniformLocation(this.program, "u_projection"),
      eye: gl.getUniformLocation(this.program, "u_eye"),
      focal: gl.getUniformLocation(this.program, "u_focal"),
      viewport: gl.getUniformLocation(this.program, "u_viewport"),
      near: gl.getUniformLocation(this.program, "u_near"),
    };

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);

    this.cornerBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.cornerBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const corner = gl.getAttribLocation(this.program, "a_corner");
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);

    this.indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    const index = gl.getAttribLocation(this.program, "a_index");
    gl.enableVertexAttribArray(index);
    gl.vertexAttribIPointer(index, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(index, 1);

    gl.bindVertexArray(null);

    this.geometryTexture = createTexture(gl);
    this.colourTexture = createTexture(gl);
    this.shTexture = null;
    this.shLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.shData = null;
    this.shCapacityTexels = 0;
    this.activeShDegree = 0;
    this.activeShCoeffs = 0;
    this.activeShTexels = 0;

    // Lazily allocated GPU temporal buffers (only created when GPU temporal mode is used).
    this.temporalTexture = null;
    this.temporalLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.temporalData = null;
    this.temporalCapacity = 0;
    this.tPos = null;
    this.tMot = null;
    this.tMu = null;
    this.tHalfLife = null;
    this.tWinLo = null;
    this.tWinHi = null;

    this.isTemporal = false;
    this.temporalKey = null;
    this.temporalTime = 0;
    this.temporalCutoff = 0.01;
    this.temporalTotalCount = 0;
    this.liveCount = 0;
    this.uploadedChunkOffsets = [];
    this.temporalCache = null;
    this.temporalRanges = [];

    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.maxViewportDims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    this.geometryLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.colourLayout = { width: TEXTURE_WIDTH, rows: 0, texels: 0 };
    this.capacity = 0;
    this.frame = null;
    this.frameSerial = 0;

    this.bucketCounts = new Uint32Array(SORT_BUCKETS);
    this.bucketKeys = null;
    this.visIndices = null;
    this.sortedForFrame = -1;
    this.sortedForCamera = -1;
    this.sortedForTime = NaN;
    this.sortedVisible = 0;
  }

  get count() {
    if (this.isTemporal) return this.liveCount;
    return this.frame === null ? 0 : this.frame.count;
  }

  clear() {
    this.frame = null;
    this.isTemporal = false;
    this.temporalKey = null;
    this.temporalTotalCount = 0;
    this.liveCount = 0;
    this.uploadedChunkOffsets = [];
    this.temporalCache = null;
    this.temporalRanges = [];
    this.frameSerial += 1;
    this.sortedForFrame = -1;
    this.sortedVisible = 0;
  }

  requestContextRestore() {
    this.contextLossExtension?.restoreContext();
  }

  /** Standard single-instant Frame upload (used for landing frame, keyframe-delta, streamed, objects). */
  setFrame(frame) {
    this.isTemporal = false;
    this.temporalKey = null;
    this.uploadedChunkOffsets = [];
    this.temporalCache = null;
    this.temporalRanges = [];

    if (frame.count > 0) this.ensureCapacity(frame.count);

    if (frame.count === 0) {
      this.frame = frame;
      this.frameSerial += 1;
      this.sortedForFrame = -1;
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    const count = frame.count;
    packGeometryAndColorRange(
      this.geometryData,
      this.colourData,
      0,
      frame.centers,
      frame.scales,
      frame.rotations,
      frame.colors,
      count,
    );

    const gl = this.gl;
    uploadTextureRows(
      gl,
      this.geometryTexture,
      this.geometryLayout,
      this.geometryData,
      0,
      count * 3,
      gl.RGBA,
      gl.FLOAT,
      `WebGL2 could not upload geometry for ${count} live gaussians`,
      "The frame was not published; the file is fine, but this page does not have enough available GPU capacity.",
    );

    uploadTextureRows(
      gl,
      this.colourTexture,
      this.colourLayout,
      this.colourData,
      0,
      count,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      `WebGL2 could not upload colours for ${count} live gaussians`,
      "The colour state was not marked current; the file is fine, but this page does not have enough available GPU capacity.",
    );

    this.uploadSHFromFlat(frame.sh, frame.shCoefficients, frame.shDegree, count);

    this.frame = frame;
    this.frameSerial += 1;
    this.sortedForFrame = -1;
  }

  /**
   * High-speed GPU 4D temporal batch update.
   * Within the same chunk set, only updates the `u_time` scalar (0 bytes uploaded).
   * Across chunk boundaries, reuses matching leading static chunks without re-packing or re-uploading them.
   */
  setTemporalBatch(batch, time) {
    if (this.isTemporal && this.temporalKey === batch.key) {
      this.temporalTime = time;
      return;
    }

    if (this.temporalCache !== null) {
      this.setCachedTemporalBatch(batch, time);
      return;
    }

    const chunks = batch.chunks;
    let totalCount = 0;
    for (let c = 0; c < chunks.length; c++) totalCount += chunks[c].gaussians.count;

    if (totalCount === 0) {
      this.isTemporal = true;
      this.temporalKey = batch.key;
      this.temporalTime = time;
      this.temporalCutoff = batch.cutoff;
      this.temporalTotalCount = 0;
      this.liveCount = 0;
      this.uploadedChunkOffsets = [];
      this.frameSerial += 1;
      this.sortedForFrame = -1;
      return;
    }

    this.ensureCapacity(totalCount);
    if (!this.ensureTemporalCapacity(totalCount)) {
      throw new RendererCapabilityError(
        `WebGL2 could not allocate temporal GPU textures for ${totalCount} gaussians.`,
      );
    }

    // Determine longest matching prefix of already-resident chunks (e.g. persistent static root chunk).
    let prefixChunks = 0;
    let prefixCount = 0;
    const prevOffsets = this.isTemporal ? this.uploadedChunkOffsets : [];
    const maxPrefix = Math.min(prevOffsets.length, chunks.length);
    while (prefixChunks < maxPrefix && prevOffsets[prefixChunks] === chunks[prefixChunks].chunkOffset) {
      prefixCount += chunks[prefixChunks].gaussians.count;
      prefixChunks += 1;
    }

    const supportK = temporalSupport(batch.cutoff);
    let at = prefixCount;
    for (let c = prefixChunks; c < chunks.length; c++) {
      const g = chunks[c].gaussians;
      this.packTemporalChunk(g, batch.windows, supportK, at, 0, g.count);
      at += g.count;
    }

    if (prefixCount < totalCount) this.uploadTemporalRange(prefixCount, totalCount);

    this.uploadSHFromChunks(chunks, prefixChunks, prefixCount, totalCount, batch.shDegree);

    this.isTemporal = true;
    this.frame = null;
    this.temporalKey = batch.key;
    this.temporalTime = time;
    this.temporalCutoff = batch.cutoff;
    this.temporalTotalCount = totalCount;
    this.temporalRanges = [{ start: 0, end: totalCount }];
    this.uploadedChunkOffsets = chunks.map((ch) => ch.chunkOffset);
    this.frameSerial += 1;
    this.sortedForFrame = -1;
  }

  /** Prepare a bounded GPU cache once, while the scene is opening. */
  setTemporalLanding(batch, time, liveCount) {
    const coefficients = batch.shDegree * (batch.shDegree + 2);
    const shTexels = Math.ceil(3 * coefficients / 4);
    const peak = batch.maxBatchCount;
    const limit = Math.floor(this.maxTextureSize ** 2 / Math.max(3, shTexels));
    const capacity = Math.min(limit, peak + Math.min(MAX_TEMPORAL_CACHE_HEADROOM, Math.ceil(peak / 2)));
    if (capacity <= peak || !batch.chunks.some((chunk) => chunk.gaussians.count > 0)) return false;

    try {
      this.ensureCapacity(capacity, true);
      if (!this.ensureTemporalCapacity(capacity, true)) return false;
      if (shTexels > 0 && !this.ensureShTexture(capacity * shTexels, true)) return false;

      this.temporalCache = {
        capacity,
        slots: new Map(),
        active: new Set(),
        windows: batch.windows,
        supportK: temporalSupport(batch.cutoff),
        shTexels,
        preloadFailed: false,
      };
      this.activeShDegree = batch.shDegree;
      this.activeShCoeffs = coefficients;
      this.activeShTexels = shTexels;
      this.setTemporalBatch(batch, time);
      this.liveCount = liveCount;
      return true;
    } catch (error) {
      if (!(error instanceof RendererCapabilityError)) throw error;
      this.clear();
      return false;
    }
  }

  setCachedTemporalBatch(batch, time) {
    const cache = this.temporalCache;
    const chunks = batch.chunks.filter((chunk) => chunk.gaussians.count > 0);
    const active = new Set(chunks.map((chunk) => chunk.chunkOffset));
    let slots = chunks.map((chunk) => this.reserveTemporalSlot(chunk, active));
    if (slots.includes(null)) {
      // A discontinuous seek can leave free space split across several holes.
      // Rebuild the batch contiguously in that case.
      cache.slots.clear();
      slots = chunks.map((chunk) => this.reserveTemporalSlot(chunk, active));
      if (slots.includes(null)) {
        this.temporalCache = null;
        this.setTemporalBatch(batch, time);
        return;
      }
    }
    for (let i = 0; i < chunks.length; i++) {
      const slot = slots[i];
      this.uploadTemporalSlice(chunks[i], slot, slot.end - slot.start - slot.uploaded);
      // Mark active chunks as recently used.
      cache.slots.delete(chunks[i].chunkOffset);
      cache.slots.set(chunks[i].chunkOffset, slot);
    }
    cache.active = active;
    this.temporalRanges = slots;
    this.temporalTotalCount = slots.reduce((count, { start, end }) => count + end - start, 0);
    this.liveCount = 0;
    this.frame = null;
    this.isTemporal = true;
    this.temporalKey = batch.key;
    this.temporalTime = time;
    this.temporalCutoff = batch.cutoff;
    this.frameSerial += 1;
    this.sortedForFrame = -1;
  }

  /** Find a span without moving any cached chunks. Only unprotected spans may be reused. */
  reserveTemporalSlot(chunk, protectedOffsets) {
    const { slots, capacity } = this.temporalCache;
    const offset = chunk.chunkOffset;
    const existing = slots.get(offset);
    if (existing !== undefined) return existing;

    const count = chunk.gaussians.count;
    for (;;) {
      let start = 0;
      const ordered = [...slots.values()].sort((a, b) => a.start - b.start);
      for (const slot of ordered) {
        if (slot.start - start >= count) break;
        start = slot.end;
      }
      if (capacity - start >= count) {
        const slot = { start, end: start + count, uploaded: 0 };
        slots.set(offset, slot);
        return slot;
      }
      const oldest = [...slots.keys()].find((key) => !protectedOffsets.has(key));
      if (oldest === undefined) return null;
      slots.delete(oldest);
    }
  }

  prepareTemporalChunks(chunks) {
    const cache = this.temporalCache;
    if (cache === null || cache.preloadFailed) return;

    const protectedOffsets = new Set(cache.active);
    let budget = TEMPORAL_UPLOAD_SLICE;
    try {
      for (const chunk of chunks) {
        const count = chunk.gaussians.count;
        if (count === 0) continue;
        const slot = this.reserveTemporalSlot(chunk, protectedOffsets);
        if (slot === null) break;
        protectedOffsets.add(chunk.chunkOffset);
        const size = Math.min(budget, count - slot.uploaded);
        this.uploadTemporalSlice(chunk, slot, size);
        budget -= size;
        if (budget === 0) break;
      }
    } catch (error) {
      if (!(error instanceof RendererCapabilityError)) throw error;
      // Foreground upload retains authority to report actual failures.
      cache.preloadFailed = true;
    }
  }

  uploadTemporalSlice(chunk, slot, count) {
    if (count === 0) return;

    const { windows, supportK, shTexels } = this.temporalCache;
    const from = slot.uploaded;
    const start = slot.start + from;
    const end = start + count;
    this.packTemporalChunk(chunk.gaussians, windows, supportK, start, from, count);
    this.uploadTemporalRange(start, end);

    if (shTexels > 0) {
      const bytesPerGaussian = chunk.sh.coefficients * 3;
      packShRange(
        this.shData, start, chunk.sh.values, count, bytesPerGaussian, shTexels * 4, from,
      );
      const gl = this.gl;
      uploadTextureRows(
        gl, this.shTexture, this.shLayout, this.shData, start * shTexels, end * shTexels,
        gl.RGBA, gl.UNSIGNED_BYTE, "WebGL2 could not upload spherical harmonics",
        "The chunk was not published.",
      );
    }
    slot.uploaded += count;
  }

  packTemporalChunk(g, windows, supportK, start, from, count) {
    packGeometryAndColorRange(
      this.geometryData, this.colourData, start,
      g.positions, g.scales, g.rotations, g.colors, count, from,
    );

    const firstComponent = from * 3;
    const endComponent = (from + count) * 3;
    this.tPos.set(g.positions.subarray(firstComponent, endComponent), start * 3);
    this.tMot.set(g.motions.subarray(firstComponent, endComponent), start * 3);
    this.tMu.set(g.muT.subarray(from, from + count), start);

    const windowCount = windows ? windows.length >>> 1 : 0;
    for (let i = 0; i < count; i++) {
      const src = from + i;
      const dst = start + i;
      const t8 = dst * 8;
      const sigma = g.sigmaT[src];
      const finite = Number.isFinite(sigma);
      const wi = g.windowIndex?.[src] ?? -1;
      const hasWindow = wi >= 0 && wi < windowCount;
      this.tHalfLife[dst] = finite ? Math.max(0, supportK * sigma) : Infinity;
      // With no Window Table the SDK defines one empty [0, 0) window.
      this.tWinLo[dst] = hasWindow ? windows[wi * 2] : 0;
      this.tWinHi[dst] = hasWindow ? windows[wi * 2 + 1] : 0;
      this.temporalData[t8] = g.motions[src * 3];
      this.temporalData[t8 + 1] = g.motions[src * 3 + 1];
      this.temporalData[t8 + 2] = g.motions[src * 3 + 2];
      this.temporalData[t8 + 3] = g.muT[src];
      this.temporalData[t8 + 4] = finite ? (sigma > 0 ? 1 / sigma : 1e30) : 0;
    }
  }

  uploadTemporalRange(start, end) {
    const gl = this.gl;
    const failure = "The chunk was not published; this page may not have enough available GPU capacity.";
    uploadTextureRows(
      gl, this.geometryTexture, this.geometryLayout, this.geometryData, start * 3, end * 3,
      gl.RGBA, gl.FLOAT, "WebGL2 could not upload temporal geometry", failure,
    );
    uploadTextureRows(
      gl, this.colourTexture, this.colourLayout, this.colourData, start, end,
      gl.RGBA, gl.UNSIGNED_BYTE, "WebGL2 could not upload temporal colours", failure,
    );
    uploadTextureRows(
      gl, this.temporalTexture, this.temporalLayout, this.temporalData, start * 2, end * 2,
      gl.RGBA, gl.FLOAT, "WebGL2 could not upload temporal parameters", failure,
    );
  }

  ensureShTexture(totalTexels, exact = false) {
    const limit = this.maxTextureSize;
    if (totalTexels > limit * limit) return false;
    const gl = this.gl;
    if (this.shTexture === null || totalTexels > this.shCapacityTexels) {
      const targetTexels = Math.min(limit * limit, Math.max(totalTexels, exact ? 0 : this.shCapacityTexels * 2));
      const layout = layoutFor(targetTexels, limit);
      const tex = createTexture(gl);
      while (gl.getError() !== gl.NO_ERROR) {}
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, layout.width, layout.rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      if (gl.getError() !== gl.NO_ERROR) {
        gl.deleteTexture(tex);
        return false;
      }
      try {
        this.shData = new Uint8Array(layout.texels * 4);
      } catch {
        gl.deleteTexture(tex);
        return false;
      }
      if (this.shTexture !== null) gl.deleteTexture(this.shTexture);
      this.shTexture = tex;
      this.shLayout = layout;
      this.shCapacityTexels = layout.texels;
      // Reallocated texture requires full upload of prefix as well.
      this.shNeedsFullUpload = true;
    }
    return true;
  }

  uploadSHFromFlat(sh, coeffs, shDegree, count) {
    if (sh === null || coeffs <= 0 || shDegree <= 0) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }
    const bytesPerGaussian = 3 * coeffs;
    const texelsPerGaussian = Math.ceil(bytesPerGaussian / 4);
    const totalTexels = count * texelsPerGaussian;
    this.shNeedsFullUpload = false;
    if (!this.ensureShTexture(totalTexels)) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    packShRange(this.shData, 0, sh, count, bytesPerGaussian, texelsPerGaussian * 4);
    const gl = this.gl;
    const shRows = rowsFor(this.shLayout, totalTexels);
    gl.bindTexture(gl.TEXTURE_2D, this.shTexture);
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      shRows.width,
      shRows.rows,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      this.shData.subarray(0, shRows.rows * shRows.width * 4),
    );
    if (gl.getError() !== gl.NO_ERROR) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }
    this.activeShDegree = shDegree;
    this.activeShCoeffs = coeffs;
    this.activeShTexels = texelsPerGaussian;
  }

  uploadSHFromChunks(chunks, prefixChunks, prefixCount, totalCount, shDegree) {
    let firstSh = null;
    for (let c = 0; c < chunks.length; c++) {
      if (chunks[c].gaussians.count > 0 && chunks[c].sh && chunks[c].sh.degree > 0) {
        firstSh = chunks[c].sh;
        break;
      }
    }
    if (firstSh === null || shDegree <= 0) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    const coeffs = firstSh.coefficients;
    const bytesPerGaussian = 3 * coeffs;
    const texelsPerGaussian = Math.ceil(bytesPerGaussian / 4);
    const strideBytes = texelsPerGaussian * 4;
    const totalTexels = totalCount * texelsPerGaussian;

    this.shNeedsFullUpload = this.activeShDegree !== shDegree || this.activeShCoeffs !== coeffs;
    if (!this.ensureShTexture(totalTexels)) {
      this.activeShDegree = 0;
      this.activeShCoeffs = 0;
      this.activeShTexels = 0;
      return;
    }

    const startChunk = this.shNeedsFullUpload ? 0 : prefixChunks;
    const startCount = this.shNeedsFullUpload ? 0 : prefixCount;
    let at = startCount;
    for (let c = startChunk; c < chunks.length; c++) {
      const n = chunks[c].gaussians.count;
      if (n === 0) continue;
      packShRange(this.shData, at, chunks[c].sh.values, n, bytesPerGaussian, strideBytes);
      at += n;
    }

    if (startCount < totalCount) {
      const gl = this.gl;
      const firstTexel = startCount * texelsPerGaussian;
      const startRow = Math.floor(firstTexel / this.shLayout.width);
      const endRow = Math.max(startRow + 1, Math.ceil(totalTexels / this.shLayout.width));
      const rowCount = endRow - startRow;
      gl.bindTexture(gl.TEXTURE_2D, this.shTexture);
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        startRow,
        this.shLayout.width,
        rowCount,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        this.shData.subarray(startRow * this.shLayout.width * 4, endRow * this.shLayout.width * 4),
      );
      if (gl.getError() !== gl.NO_ERROR) {
        this.activeShDegree = 0;
        this.activeShCoeffs = 0;
        this.activeShTexels = 0;
        return;
      }
    }
    this.activeShDegree = shDegree;
    this.activeShCoeffs = coeffs;
    this.activeShTexels = texelsPerGaussian;
  }

  ensureTemporalCapacity(count, exact = false) {
    if (this.temporalTexture !== null && count <= this.temporalCapacity) return true;
    const limit = this.maxTextureSize;
    const target = Math.min(Math.floor((limit * limit) / 2), Math.max(count, TEXTURE_WIDTH, exact ? 0 : this.temporalCapacity * 2));
    if (count > target) return false;
    const layout = layoutFor(target * 2, limit);
    const gl = this.gl;
    const tex = createTexture(gl);
    while (gl.getError() !== gl.NO_ERROR) {}
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, layout.width, layout.rows, 0, gl.RGBA, gl.FLOAT, null);
    if (gl.getError() !== gl.NO_ERROR) {
      gl.deleteTexture(tex);
      return false;
    }
    let temporalData, tPos, tMot, tMu, tHalfLife, tWinLo, tWinHi;
    try {
      temporalData = new Float32Array(layout.texels * 4);
      tPos = new Float32Array(target * 3);
      tMot = new Float32Array(target * 3);
      tMu = new Float32Array(target);
      tHalfLife = new Float32Array(target);
      tWinLo = new Float64Array(target);
      tWinHi = new Float64Array(target);
    } catch {
      gl.deleteTexture(tex);
      return false;
    }
    if (this.temporalTexture !== null) gl.deleteTexture(this.temporalTexture);
    this.temporalTexture = tex;
    this.temporalLayout = layout;
    this.temporalData = temporalData;
    this.temporalCapacity = target;
    this.tPos = tPos;
    this.tMot = tMot;
    this.tMu = tMu;
    this.tHalfLife = tHalfLife;
    this.tWinLo = tWinLo;
    this.tWinHi = tWinHi;
    this.uploadedChunkOffsets = [];
    return true;
  }

  draw(camera) {
    const gl = this.gl;
    const requestedWidth = Math.max(1, Math.round(this.canvas.clientWidth * devicePixelRatio));
    const requestedHeight = Math.max(1, Math.round(this.canvas.clientHeight * devicePixelRatio));
    const scale = Math.min(
      1,
      this.maxViewportDims[0] / requestedWidth,
      this.maxViewportDims[1] / requestedHeight,
    );
    const width = Math.max(1, Math.floor(requestedWidth * scale));
    const height = Math.max(1, Math.floor(requestedHeight * scale));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0.06, 0.07, 0.09, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (!this.isTemporal && (this.frame === null || this.frame.count === 0)) return;
    if (this.isTemporal && this.temporalTotalCount === 0) return;

    const aspect = width / height;
    const view = camera.view();
    const eye = camera.eye();
    const near = Math.max(camera.distance * 0.005, 1e-5);
    const visible = this.isTemporal
      ? this.sortTemporalBackToFront(view, near, camera.version)
      : this.sortBackToFront(this.frame, view, near, camera.version);
    if (visible === 0) return;

    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.geometryTexture);
    gl.uniform1i(this.uniforms.geometry, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.colourTexture);
    gl.uniform1i(this.uniforms.colour, 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.shTexture ?? this.colourTexture);
    gl.uniform1i(this.uniforms.sh, 2);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.temporalTexture ?? this.geometryTexture);
    gl.uniform1i(this.uniforms.temporal, 3);
    gl.uniform1i(this.uniforms.isTemporal, this.isTemporal ? 1 : 0);
    gl.uniform1f(this.uniforms.time, this.temporalTime);
    gl.uniform1f(this.uniforms.cutoff, this.temporalCutoff);
    gl.uniform1i(this.uniforms.shDegree, this.activeShDegree);
    gl.uniform1i(this.uniforms.shCoeffs, this.activeShCoeffs);
    gl.uniform1i(this.uniforms.shTexels, this.activeShTexels);
    gl.uniformMatrix4fv(this.uniforms.view, false, view);
    gl.uniformMatrix4fv(this.uniforms.projection, false, camera.projection(aspect));
    gl.uniform3f(this.uniforms.eye, eye[0], eye[1], eye[2]);
    const focal = camera.focal(height);
    gl.uniform2f(this.uniforms.focal, focal, focal);
    gl.uniform2f(this.uniforms.viewport, width, height);
    gl.uniform1f(this.uniforms.near, near);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, visible);
    gl.bindVertexArray(null);
  }

  dispose() {
    const gl = this.gl;
    gl.deleteProgram(this.program);
    gl.deleteVertexArray(this.vao);
    gl.deleteBuffer(this.cornerBuffer);
    gl.deleteBuffer(this.indexBuffer);
    gl.deleteTexture(this.geometryTexture);
    gl.deleteTexture(this.colourTexture);
    if (this.shTexture !== null) {
      gl.deleteTexture(this.shTexture);
      this.shTexture = null;
    }
    if (this.temporalTexture !== null) {
      gl.deleteTexture(this.temporalTexture);
      this.temporalTexture = null;
    }
    this.frame = null;
    this.isTemporal = false;
  }

  /** Fast O(N) temporal cull + 16-bit counting sort directly on flat arrays. */
  sortTemporalBackToFront(view, near, cameraVersion) {
    const t = this.temporalTime;
    if (
      this.sortedForFrame === this.frameSerial &&
      this.sortedForCamera === cameraVersion &&
      this.sortedForTime === t
    ) {
      return this.sortedVisible;
    }

    const tPos = this.tPos;
    const tMot = this.tMot;
    const tMu = this.tMu;
    const tHalf = this.tHalfLife;
    const tLo = this.tWinLo;
    const tHi = this.tWinHi;
    const depths = this.depths;
    const visIndices = this.visIndices;

    const v2 = view[2], v6 = view[6], v10 = view[10], v14 = view[14];

    let live = 0;
    let visible = 0;
    let minDepth = Infinity;
    let maxDepth = -Infinity;

    for (const { start, end } of this.temporalRanges) {
      for (let i = start; i < end; i++) {
        if (!(tLo[i] <= t && t < tHi[i])) continue;
        const dt = t - tMu[i];
        const half = tHalf[i];
        if (dt > half || dt < -half) continue;
        const c3 = i * 3;
        const x = tPos[c3] + tMot[c3] * dt;
        const y = tPos[c3 + 1] + tMot[c3 + 1] * dt;
        const z = tPos[c3 + 2] + tMot[c3 + 2] * dt;
        live += 1;

        const vz = v2 * x + v6 * y + v10 * z + v14;
        if (!(vz < -near)) continue;

        depths[visible] = vz;
        visIndices[visible] = i;
        if (vz < minDepth) minDepth = vz;
        if (vz > maxDepth) maxDepth = vz;
        visible += 1;
      }
    }

    this.liveCount = live;
    this.finishBucketSortAndUpload(visible, minDepth, maxDepth);

    this.sortedForFrame = this.frameSerial;
    this.sortedForCamera = cameraVersion;
    this.sortedForTime = t;
    this.sortedVisible = visible;
    return visible;
  }

  /** Back-to-front O(N) 16-bit counting sort for single-instant Frame mode. */
  sortBackToFront(frame, view, near, cameraVersion) {
    if (
      this.sortedForFrame === this.frameSerial &&
      this.sortedForCamera === cameraVersion
    ) {
      return this.sortedVisible;
    }

    const centers = frame.centers;
    const count = frame.count;
    const depths = this.depths;
    const visIndices = this.visIndices;

    const v2 = view[2], v6 = view[6], v10 = view[10], v14 = view[14];

    let visible = 0;
    let minDepth = Infinity;
    let maxDepth = -Infinity;

    for (let i = 0; i < count; i++) {
      const c3 = i * 3;
      const x = centers[c3];
      const y = centers[c3 + 1];
      const z = centers[c3 + 2];
      const vz = v2 * x + v6 * y + v10 * z + v14;
      if (!(vz < -near)) continue;

      depths[visible] = vz;
      visIndices[visible] = i;
      if (vz < minDepth) minDepth = vz;
      if (vz > maxDepth) maxDepth = vz;
      visible += 1;
    }

    this.finishBucketSortAndUpload(visible, minDepth, maxDepth);

    this.sortedForFrame = this.frameSerial;
    this.sortedForCamera = cameraVersion;
    this.sortedVisible = visible;
    return visible;
  }

  finishBucketSortAndUpload(visible, minDepth, maxDepth) {
    const order = this.order;
    const visIndices = this.visIndices;
    const depths = this.depths;

    if (visible > 1) {
      const range = maxDepth - minDepth;
      if (range <= 1e-9) {
        order.set(visIndices.subarray(0, visible));
      } else {
        const counts = this.bucketCounts;
        const keys = this.bucketKeys;
        counts.fill(0);
        const scale = (SORT_BUCKETS - 1) / range;
        for (let k = 0; k < visible; k++) {
          let b = ((depths[k] - minDepth) * scale) | 0;
          if (b < 0) b = 0;
          else if (b >= SORT_BUCKETS) b = SORT_BUCKETS - 1;
          keys[k] = b;
          counts[b] += 1;
        }
        let acc = 0;
        for (let b = 0; b < SORT_BUCKETS; b++) {
          const c = counts[b];
          counts[b] = acc;
          acc += c;
        }
        for (let k = 0; k < visible; k++) {
          const b = keys[k];
          order[counts[b]++] = visIndices[k];
        }
      }
    } else if (visible === 1) {
      order[0] = visIndices[0];
    }

    const gl = this.gl;
    while (gl.getError() !== gl.NO_ERROR) {}
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, order.subarray(0, visible), gl.DYNAMIC_DRAW);
    const uploadError = gl.getError();
    if (uploadError !== gl.NO_ERROR) {
      const why =
        uploadError === gl.OUT_OF_MEMORY
          ? "the device reported OUT_OF_MEMORY"
          : `WebGL reported error 0x${uploadError.toString(16)}`;
      throw new RendererCapabilityError(
        `WebGL2 could not upload sort indices for ${visible} visible gaussians: ${why}. ` +
          "The file is fine, but this page does not have enough available GPU capacity.",
      );
    }
  }

  ensureCapacity(count, exact = false) {
    if (count <= this.capacity) return;
    const limit = this.maxTextureSize;
    const supported = Math.floor((limit * limit) / 3);
    if (count > supported) {
      throw new RendererCapabilityError(
        `this scene has ${count} gaussians alive at one instant, and this device's WebGL2 ` +
          `MAX_TEXTURE_SIZE of ${limit} holds at most ${supported} of them (three texels ` +
          `each) in the one texture this viewer draws from. The file is fine; the page will ` +
          `not draw it. A renderer that tiles its data across several textures would.`,
      );
    }
    let capacity = Math.min(supported, Math.max(count, TEXTURE_WIDTH, exact ? 0 : this.capacity * 2));
    const gl = this.gl;
    let allocation = allocateCapacity(gl, capacity, limit);
    if ((allocation.error !== gl.NO_ERROR || allocation.stagingError) && capacity !== count) {
      capacity = count;
      allocation = allocateCapacity(gl, capacity, limit);
    }
    if (allocation.stagingError) {
      throw new RendererCapabilityError(
        `This browser could not allocate CPU staging memory for ${capacity} live gaussians: ` +
          `${allocation.stagingError.message}. The candidate GPU textures were released; ` +
          "the file is fine, but this page does not have enough available memory.",
      );
    }
    if (allocation.error !== gl.NO_ERROR) {
      const why =
        allocation.error === gl.OUT_OF_MEMORY
          ? "the device reported OUT_OF_MEMORY"
          : `WebGL reported error 0x${allocation.error.toString(16)}`;
      throw new RendererCapabilityError(
        `WebGL2 could not allocate textures for ${capacity} live gaussians: ${why}. ` +
          "The file is fine; this device does not have enough available GPU capacity.",
      );
    }

    gl.deleteTexture(this.geometryTexture);
    gl.deleteTexture(this.colourTexture);
    this.geometryTexture = allocation.geometryTexture;
    this.colourTexture = allocation.colourTexture;
    this.geometryLayout = allocation.geometryLayout;
    this.colourLayout = allocation.colourLayout;
    this.geometryData = allocation.geometryData;
    this.colourData = allocation.colourData;
    this.depths = allocation.depths;
    this.order = allocation.order;
    this.visIndices = allocation.visIndices;
    this.bucketKeys = allocation.bucketKeys;
    this.capacity = capacity;
    this.uploadedChunkOffsets = [];
    this.sortedForFrame = -1;
  }
}

function temporalSupport(cutoff) {
  return cutoff > 0 && cutoff < 1 ? Math.sqrt(-2 * Math.log(cutoff)) : 100;
}

function packGeometryAndColorRange(geometry, colours, dstOffset, centers, scales, rotations, fcolors, count, sourceOffset = 0) {
  for (let i = 0; i < count; i++) {
    const dst = dstOffset + i;
    const at = dst * 12;
    const c3 = (sourceOffset + i) * 3;
    const c4 = (sourceOffset + i) * 4;
    const d4 = dst * 4;

    geometry[at] = centers[c3];
    geometry[at + 1] = centers[c3 + 1];
    geometry[at + 2] = centers[c3 + 2];
    geometry[at + 3] = fcolors[c4 + 3];

    const qx = rotations[c4];
    const qy = rotations[c4 + 1];
    const qz = rotations[c4 + 2];
    const qw = rotations[c4 + 3];
    const r00 = 1 - 2 * (qy * qy + qz * qz);
    const r10 = 2 * (qx * qy + qw * qz);
    const r20 = 2 * (qx * qz - qw * qy);
    const r01 = 2 * (qx * qy - qw * qz);
    const r11 = 1 - 2 * (qx * qx + qz * qz);
    const r21 = 2 * (qy * qz + qw * qx);
    const r02 = 2 * (qx * qz + qw * qy);
    const r12 = 2 * (qy * qz - qw * qx);
    const r22 = 1 - 2 * (qx * qx + qy * qy);

    const sx = scales[c3];
    const sy = scales[c3 + 1];
    const sz = scales[c3 + 2];

    const m00 = r00 * sx, m10 = r10 * sx, m20 = r20 * sx;
    const m01 = r01 * sy, m11 = r11 * sy, m21 = r21 * sy;
    const m02 = r02 * sz, m12 = r12 * sz, m22 = r22 * sz;

    geometry[at + 4] = m00 * m00 + m01 * m01 + m02 * m02;
    geometry[at + 5] = m00 * m10 + m01 * m11 + m02 * m12;
    geometry[at + 6] = m00 * m20 + m01 * m21 + m02 * m22;
    geometry[at + 7] = 0;
    geometry[at + 8] = m10 * m10 + m11 * m11 + m12 * m12;
    geometry[at + 9] = m10 * m20 + m11 * m21 + m12 * m22;
    geometry[at + 10] = m20 * m20 + m21 * m21 + m22 * m22;
    geometry[at + 11] = 0;

    const cr = fcolors[c4];
    const cg = fcolors[c4 + 1];
    const cb = fcolors[c4 + 2];
    colours[d4] = cr <= 0 ? 0 : cr >= 1 ? 255 : (cr * 255 + 0.5) | 0;
    colours[d4 + 1] = cg <= 0 ? 0 : cg >= 1 ? 255 : (cg * 255 + 0.5) | 0;
    colours[d4 + 2] = cb <= 0 ? 0 : cb >= 1 ? 255 : (cb * 255 + 0.5) | 0;
    colours[d4 + 3] = 255;
  }
}

function packShRange(dst, dstGaussianOffset, src, count, bytesPerGaussian, strideBytes, sourceOffset = 0) {
  if (strideBytes === bytesPerGaussian) {
    dst.set(src.subarray(sourceOffset * bytesPerGaussian, (sourceOffset + count) * bytesPerGaussian), dstGaussianOffset * strideBytes);
  } else {
    for (let i = 0; i < count; i++) {
      const sOff = (sourceOffset + i) * bytesPerGaussian;
      const dOff = (dstGaussianOffset + i) * strideBytes;
      for (let b = 0; b < bytesPerGaussian; b++) {
        dst[dOff + b] = src[sOff + b];
      }
    }
  }
}

function uploadTextureRows(gl, texture, layout, data, firstTexel, lastTexel, format, type, errPrefix, errSuffix) {
  const startRow = Math.floor(firstTexel / layout.width);
  const endRow = Math.max(startRow + 1, Math.ceil(lastTexel / layout.width));
  const rowCount = endRow - startRow;
  while (gl.getError() !== gl.NO_ERROR) {}
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texSubImage2D(
    gl.TEXTURE_2D,
    0,
    0,
    startRow,
    layout.width,
    rowCount,
    format,
    type,
    data.subarray(startRow * layout.width * 4, endRow * layout.width * 4),
  );
  const uploadError = gl.getError();
  if (uploadError !== gl.NO_ERROR) {
    const why =
      uploadError === gl.OUT_OF_MEMORY
        ? "the device reported OUT_OF_MEMORY"
        : `WebGL reported error 0x${uploadError.toString(16)}`;
    throw new RendererCapabilityError(`${errPrefix}: ${why}. ${errSuffix}`);
  }
}

function allocateCapacity(gl, capacity, limit) {
  const geometryLayout = layoutFor(capacity * 3, limit);
  const colourLayout = layoutFor(capacity, limit);
  const geometryTexture = createTexture(gl);
  const colourTexture = createTexture(gl);
  while (gl.getError() !== gl.NO_ERROR) {}
  gl.bindTexture(gl.TEXTURE_2D, geometryTexture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, geometryLayout.width, geometryLayout.rows, 0, gl.RGBA, gl.FLOAT, null);
  let error = gl.getError();
  gl.bindTexture(gl.TEXTURE_2D, colourTexture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, colourLayout.width, colourLayout.rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  const colourError = gl.getError();
  if (error === gl.NO_ERROR) error = colourError;
  if (error !== gl.NO_ERROR) {
    gl.deleteTexture(geometryTexture);
    gl.deleteTexture(colourTexture);
    return { error };
  }
  let geometryData, colourData, depths, order, visIndices, bucketKeys;
  try {
    geometryData = new Float32Array(geometryLayout.texels * 4);
    colourData = new Uint8Array(colourLayout.texels * 4);
    depths = new Float32Array(capacity);
    order = new Uint32Array(capacity);
    visIndices = new Uint32Array(capacity);
    bucketKeys = new Uint16Array(capacity);
  } catch (stagingError) {
    gl.deleteTexture(geometryTexture);
    gl.deleteTexture(colourTexture);
    return { error: gl.NO_ERROR, stagingError };
  }
  return {
    error,
    stagingError: null,
    geometryTexture,
    colourTexture,
    geometryLayout,
    colourLayout,
    geometryData,
    colourData,
    depths,
    order,
    visIndices,
    bucketKeys,
  };
}

function layoutFor(texels, limit) {
  const narrow = Math.min(TEXTURE_WIDTH, limit);
  const width = Math.ceil(texels / narrow) > limit ? limit : narrow;
  const rows = Math.max(1, Math.ceil(texels / width));
  return { width, rows, texels: width * rows };
}

function rowsFor(layout, texels) {
  return { width: layout.width, rows: Math.max(1, Math.ceil(texels / layout.width)) };
}

function createTexture(gl) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return texture;
}

function linkProgram(gl, vertexSource, fragmentSource) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, vertexSource));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`the viewer's shader program did not link: ${gl.getProgramInfoLog(program)}`);
  }
  return program;
}

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(`the viewer's shader did not compile: ${gl.getShaderInfoLog(shader)}`);
  }
  return shader;
}
