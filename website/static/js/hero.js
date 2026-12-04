















(() => {
  'use strict';
  const W = 1920, H = 1080, MARGIN = 260, CELL = 4;
  const GW = Math.floor((W + 2 * MARGIN) / CELL) + 1, GH = Math.floor((H + 2 * MARGIN) / CELL) + 1;
  const WEB_C = [W / 2, H / 2 - 20];
   
  const TITLE = 'Aligning Imagination to Action', FONT = 'Arial, "Helvetica Neue", Helvetica, sans-serif', SIZE = 112, BASELINE = 515;
  const HOLE = TITLE.indexOf('Action') + 4;
  const NWAVE = 384;   

   
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(r) {
    let u = 0;
    while (u === 0) u = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  }

   
  function waves(r, list) {
    const out = new Float32Array(4 * NWAVE);
    let i = 0;
    for (const [m, corr, amp] of list) {
      const a = amp * Math.sqrt(2 / m);
      for (let k = 0; k < m; k++, i++) {
        out[4 * i] = normal(r) / corr;
        out[4 * i + 1] = normal(r) / corr;
        out[4 * i + 2] = r() * 2 * Math.PI;
        out[4 * i + 3] = a;
      }
    }
    return out;
  }
  function lambda1(wv, x, y) {   
    let hxx = 0, hyy = 0, hxy = 0;
    for (let i = 0; i < wv.length; i += 4) {
      const kx = wv[i], ky = wv[i + 1], c = -wv[i + 3] * Math.cos(kx * x + ky * y + wv[i + 2]);
      hxx += c * kx * kx; hyy += c * ky * ky; hxy += c * kx * ky;
    }
    return (hxx + hyy) / 2 + Math.sqrt(((hxx - hyy) / 2) ** 2 + hxy * hxy);
  }
  function gradMax(wv, r, n) {
    let m = 0;
    for (let s = 0; s < n; s++) {
      const x = -MARGIN + r() * (W + 2 * MARGIN), y = -MARGIN + r() * (H + 2 * MARGIN);
      let gx = 0, gy = 0;
      for (let i = 0; i < wv.length; i += 4) {
        const v = -wv[i + 3] * Math.sin(wv[i] * x + wv[i + 1] * y + wv[i + 2]);
        gx += v * wv[i]; gy += v * wv[i + 1];
      }
      m = Math.max(m, Math.abs(gx), Math.abs(gy));
    }
    return m;
  }

   
  function glyphs(r, densityScale, baseline = BASELINE, auraFrac = 0) {
    const probe = document.createElement('canvas').getContext('2d');
    probe.font = `bold ${SIZE}px ${FONT}`;
    const m = probe.measureText(TITLE);
    const asc = Math.ceil(m.actualBoundingBoxAscent) + 6, desc = Math.ceil(m.actualBoundingBoxDescent) + 6;
    const width = m.width, x0 = W / 2 - width / 2 - 6, y0 = baseline - asc;
    const K = 2;   
    const cw = Math.ceil((width + 12) * K), ch = Math.ceil((asc + desc) * K);
    const cv = document.createElement('canvas');
    cv.width = cw; cv.height = ch;
    const c = cv.getContext('2d', { willReadFrequently: true });
    c.font = `bold ${SIZE * K}px ${FONT}`;
    c.textAlign = 'center';
    c.textBaseline = 'alphabetic';
    c.fillStyle = '#fff';
    c.fillText(TITLE, (width / 2 + 6) * K, asc * K);
    const a = c.getImageData(0, 0, cw, ch).data;
    let area = 0;
    for (let i = 3; i < a.length; i += 4) area += a[i] / 255;
    area /= K * K;   
     
    const n = Math.round(2.0 * area * densityScale);
    const tx = new Float32Array(n), ty = new Float32Array(n);
    for (let i = 0; i < n;) {
      const px = Math.floor(r() * cw), py = Math.floor(r() * ch);
      if (r() * 255 < a[4 * (py * cw + px) + 3]) {
        tx[i] = x0 + (px + r()) / K;
        ty[i] = y0 + (py + r()) / K;
        i++;
      }
    }
     
    const ox = (probe.measureText(TITLE.slice(0, HOLE)).width + probe.measureText(TITLE.slice(0, HOLE + 1)).width) / 2 -
      width / 2 + W / 2;
    const xh = probe.measureText('x').actualBoundingBoxAscent;
    let sx = Math.round((ox - x0) * K), sy = Math.round((baseline - xh / 2 - y0) * K);
    const empty = (x, y) => x >= 0 && y >= 0 && x < cw && y < ch && a[4 * (y * cw + x) + 3] < 128;
    const seen = new Uint8Array(cw * ch);
    const stack = [[sx, sy]];
    let minx = 1e9, maxx = -1e9, miny = 1e9, maxy = -1e9, count = 0;
    while (stack.length && count < cw * ch) {
      const [x, y] = stack.pop();
      if (!empty(x, y) || seen[y * cw + x]) continue;
      seen[y * cw + x] = 1; count++;
      minx = Math.min(minx, x); maxx = Math.max(maxx, x); miny = Math.min(miny, y); maxy = Math.max(maxy, y);
      stack.push([x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]);
    }
    const leaked = minx === 0 || miny === 0 || maxx === cw - 1 || maxy === ch - 1;
    const hole = leaked ? [ox, baseline - xh / 2, xh * 0.22, xh * 0.3] :
      [x0 + (minx + maxx + 1) / 2 / K, y0 + (miny + maxy + 1) / 2 / K, (maxx - minx + 1) / 2 / K, (maxy - miny + 1) / 2 / K];
     
    const na = Math.round(auraFrac * n);
    const ax = new Float32Array(na), ay = new Float32Array(na), anx = new Float32Array(na), any = new Float32Array(na);
    const cov = (x, y) => (x < 0 || y < 0 || x >= cw || y >= ch ? 0 : a[4 * (y * cw + x) + 3] / 255);
    for (let i = 0, tries = 0; i < na && tries < 50 * na + 1000; tries++) {
      const px = 1 + Math.floor(r() * (cw - 2)), py = 1 + Math.floor(r() * (ch - 2)), v = cov(px, py);
      if (v <= 0.15 || v >= 0.85) continue;
      const gx = cov(px + 1, py) - cov(px - 1, py), gy = cov(px, py + 1) - cov(px, py - 1), g = Math.hypot(gx, gy);
      if (g < 1e-3) continue;
      ax[i] = x0 + (px + r()) / K; ay[i] = y0 + (py + r()) / K; anx[i] = -gx / g; any[i] = -gy / g;
      i++;
    }
    return { tx, ty, n, hole, ax, ay, anx, any, na };
  }

   
  const FULL_VS = `#version 300 es
    void main() { vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, 0.0, 1.0); }`;
  const HEAD = '#version 300 es\nprecision highp float;\nprecision highp int;\n';

  const FIELD_FS = HEAD + `
    uniform highp sampler2D uWaves; uniform float uMargin, uCell, uD, uSc; uniform int uMode;
    out vec4 o;
    vec2 grad(int row, vec2 x) {
      vec2 g = vec2(0.0);
      for (int i = 0; i < ${NWAVE}; i++) { vec4 w = texelFetch(uWaves, ivec2(i, row), 0); g -= w.w * w.xy * sin(dot(w.xy, x) + w.z); }
      return g;
    }
    void main() {
      vec2 x = floor(gl_FragCoord.xy) * uCell - uMargin;
      if (uMode == 0) o = vec4(uD * grad(0, x), uD * grad(1, x));
      else { vec2 g = grad(2, x); o = vec4(uSc * g.y, -uSc * g.x, 0.0, 1.0); }
    }`;

  const PART_VS = HEAD + `
    layout(location = 0) in vec4 aA;   
    layout(location = 1) in vec4 aB;   
    layout(location = 2) in vec4 aT;   
    layout(location = 3) in vec2 aU;   
    uniform sampler2D uField, uCurl;
    uniform vec2 uGrid, uC, uCamC, uOff, uView, uWs;
    uniform float uMargin, uCell, uT, uDf, uMixC, uMixS, uFade, uZ, uR;
    uniform bool uTitle;
    out vec2 vW;
    out vec2 vF;
    const float PI = 3.14159265;
    float ease(float u) { u = clamp(u, 0.0, 1.0); return u < 0.5 ? 4.0 * u * u * u : 1.0 - pow(2.0 - 2.0 * u, 3.0) / 2.0; }
    void main() {
      float a = aA.z * uT, ca = cos(a), sa = sin(a);
      vec2 q = uC + vec2(aA.x * ca - aA.y * sa, aA.x * sa + aA.y * ca);
      vec2 uv = ((q + uMargin) / uCell + 0.5) / uGrid;
      vec4 f = texture(uField, uv);
      vec2 p = q + aA.w * (texture(uCurl, uv).xy - uDf * (uMixC * f.xy + uMixS * f.zw));
      float ww = aB.x * (0.72 + 0.28 * sin(2.0 * PI * aB.y * uT + aB.z)) * uFade;
      vec2 w = vec2(ww, 0.0);
      if (uTitle) {
        float u = (uT - 0.8 - aT.z) / 1.4, e = ease(u);
        vec2 d = aT.xy - p;
        p += d * e + vec2(-d.y, d.x) * aT.w * sin(PI * clamp(u, 0.0, 1.0));
        w = vec2(ww * (1.0 - e), 0.8 * e * (0.88 + 0.12 * sin(2.0 * PI * aU.x * uT + aU.y)));
      }
      float k = clamp(log(max(uZ, 1.0)) / log(8.0), 0.0, 1.0);
      vec2 s = uCamC + (vec2(960.0, 540.0) - uCamC) * k;
      vec2 dev = (s + (p - uCamC) * uZ) * uR + uOff;
      vW = w * uWs;
       
      vec2 corner = floor(dev - 0.5) + 1.0;
      vF = dev - 0.5 - floor(dev - 0.5);
      gl_Position = vec4(corner.x / uView.x * 2.0 - 1.0, 1.0 - corner.y / uView.y * 2.0, 0.0, 1.0);
      gl_PointSize = 2.0;
    }`;
  const PART_FS = HEAD + `in vec2 vW; in vec2 vF; out vec4 o;
    void main() {
      vec2 c = floor(gl_PointCoord * 2.0);
      o = vec4(vW * (c.x < 0.5 ? 1.0 - vF.x : vF.x) * (c.y < 0.5 ? 1.0 - vF.y : vF.y), 0.0, 0.0);
    }`;

   
  const DOWN_FS = HEAD + `
    uniform sampler2D uSrc; uniform int uF; uniform bool uTone; uniform vec2 uGain; out vec4 o;
    void main() {
      ivec2 b = ivec2(gl_FragCoord.xy) * uF, lim = textureSize(uSrc, 0) - 1;
      vec2 s = vec2(0.0);
      for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
        if (x >= uF || y >= uF) continue;
        vec2 v = texelFetch(uSrc, min(b + ivec2(x, y), lim), 0).rg;
        s += uTone ? 1.0 - exp(-uGain * v) : v;
      }
      o = vec4(s / float(uF * uF), 0.0, 1.0);
    }`;
  const BLUR_FS = HEAD + `
    uniform sampler2D uSrc; uniform vec2 uDir, uSigma; uniform int uRad; out vec4 o;
    void main() {
      vec2 uv = gl_FragCoord.xy / vec2(textureSize(uSrc, 0));
      vec2 inv = 1.0 / (2.0 * uSigma * uSigma), acc = texture(uSrc, uv).rg, ws = vec2(1.0);
      for (int i = 1; i <= 40; i++) {
        if (i > uRad) break;
        float fi = float(i);
        vec2 w = exp(-fi * fi * inv);
        acc += w * (texture(uSrc, uv + uDir * fi).rg + texture(uSrc, uv - uDir * fi).rg);
        ws += 2.0 * w;
      }
      o = vec4(acc / ws, 0.0, 1.0);
    }`;
  const COMP_FS = HEAD + `
    uniform sampler2D uAcc, uGlow, uHaze;
    uniform vec2 uView, uOff, uCamC, uGain; uniform float uR, uZ, uPeek; uniform vec4 uHole;
    out vec4 o;
    const vec3 NAVY = vec3(17.0, 25.0, 43.0), YELLOW = vec3(248.0, 212.0, 88.0);   
    const vec3 WHITE = vec3(255.0, 253.0, 248.0), WARM = vec3(255.0, 251.0, 240.0);
    void main() {
      vec2 L = 1.0 - exp(-uGain * texelFetch(uAcc, ivec2(gl_FragCoord.xy), 0).rg);
      vec2 uv = gl_FragCoord.xy / uView;
      vec2 g = texture(uGlow, uv).rg, h = texture(uHaze, uv).rg;
      float ew = 0.85 * L.r + 0.5 * g.r + 0.9 * h.r, et = 0.95 * L.g + 0.3 * g.g + 0.2 * h.g;
      vec3 c = NAVY + (YELLOW - NAVY) * clamp(ew, 0.0, 1.0);
      c += (vec3(255.0) - c) * clamp(ew - 1.0, 0.0, 1.0) * 0.7;
      c += (WHITE - c) * clamp(et, 0.0, 1.0);
      c += (WARM - c) * clamp((et - 1.0) / 0.5, 0.0, 1.0);
      vec2 d = (vec2(gl_FragCoord.x, uView.y - gl_FragCoord.y) - uOff) / uR;   
      vec2 q = (d - vec2(960.0, 540.0)) / vec2(960.0, 540.0);
      c *= 1.0 - 0.18 * dot(q, q);
      float k = clamp(log(max(uZ, 1.0)) / log(8.0), 0.0, 1.0);
      vec2 s = uCamC + (vec2(960.0, 540.0) - uCamC) * k;
      float rho = length((uCamC + (d - s) / uZ - uHole.xy) / uHole.zw);
      float e = 1.0 / (uR * uZ * min(uHole.z, uHole.w));
      float a = 1.0 - clamp((1.0 - rho) / e + 0.5, 0.0, 1.0) * uPeek;
      o = vec4(c / 255.0 * a, a);
    }`;

  function shader(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(gl, vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, shader(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const nm = gl.getActiveUniform(p, i).name; u[nm] = gl.getUniformLocation(p, nm); }
    return { p, u };
  }
  function target(gl, w, h, fmt, filter) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!ok) throw new Error('framebuffer incomplete');
    return { tex, fb, w, h };
  }

   
  class Renderer {
    constructor(canvas) {
      const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, depth: false,
        stencil: false, powerPreference: 'high-performance' });
      if (!gl || !gl.getExtension('EXT_color_buffer_float')) throw new Error('WebGL2 with float targets is unavailable');
      this.gl = gl;
      this.canvas = canvas;
      this.vao = gl.createVertexArray();
      this.density = 0;
    }

    pass(prog, dst, setup) {
      const gl = this.gl;
      gl.useProgram(prog.p);
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst ? dst.fb : null);
      gl.viewport(0, 0, dst ? dst.w : this.canvas.width, dst ? dst.h : this.canvas.height);
      setup(prog.u);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    tex(unit, t) { const gl = this.gl; gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); return unit; }
  }

  class Hero extends Renderer {
    constructor(canvas) {
      super(canvas);
      const gl = this.gl;
      this.progs = {
        field: program(gl, FULL_VS, FIELD_FS), part: program(gl, PART_VS, PART_FS), down: program(gl, FULL_VS, DOWN_FS),
        blur: program(gl, FULL_VS, BLUR_FS), comp: program(gl, FULL_VS, COMP_FS),
      };
      this.buildFields();
    }

    buildFields() {
      const gl = this.gl, r = rng(3);
      const phi0 = waves(r, [[192, 210, 1.0], [192, 75, 0.45]]);
      const phi1 = waves(r, [[192, 210, 1.0], [192, 75, 0.45]]);
      const psi = waves(r, [[NWAVE, 170, 1.0]]);
      const lam = [];
      for (let s = 0; s < 4000; s++) lam.push(lambda1(phi0, -MARGIN + r() * (W + 2 * MARGIN), -MARGIN + r() * (H + 2 * MARGIN)));
      lam.sort((x, y) => x - y);
      const D = 1 / lam[Math.floor(0.82 * lam.length)];   
      const sc = 55 / gradMax(psi, r, 8000);               
      const data = new Float32Array(4 * NWAVE * 3);
      data.set(phi0, 0); data.set(phi1, 4 * NWAVE); data.set(psi, 8 * NWAVE);
      const wt = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, wt);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, NWAVE, 3, 0, gl.RGBA, gl.FLOAT, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      this.field = target(gl, GW, GH, gl.RGBA16F, gl.LINEAR);
      this.curl = target(gl, GW, GH, gl.RG16F, gl.LINEAR);
      const P = this.progs.field;
      gl.useProgram(P.p);
      gl.bindVertexArray(this.vao);
      gl.disable(gl.BLEND);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, wt);
      gl.uniform1i(P.u.uWaves, 0);
      gl.uniform1f(P.u.uMargin, MARGIN); gl.uniform1f(P.u.uCell, CELL); gl.uniform1f(P.u.uD, D); gl.uniform1f(P.u.uSc, sc);
      for (const [t, mode] of [[this.field, 0], [this.curl, 1]]) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
        gl.viewport(0, 0, GW, GH);
        gl.uniform1i(P.u.uMode, mode);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteTexture(wt);
    }

    

    buildParticles(density) {
      const gl = this.gl, r = rng(7);
      const g = glyphs(r, density);
      this.hole = g.hole;
      const nDust = Math.round(380000 * density) - g.n, nCore = Math.round(70000 * density);
      const home = (out, o, core) => {   
        let x, y;
        if (core) { x = WEB_C[0] + 230 * normal(r); y = WEB_C[1] + 230 * normal(r); }
        else { x = -MARGIN + r() * (W + 2 * MARGIN); y = -MARGIN + r() * (H + 2 * MARGIN); }
        const dx = x - WEB_C[0], dy = y - WEB_C[1], r2 = dx * dx + dy * dy, u = r();
        out[o] = dx; out[o + 1] = dy;
        out[o + 2] = 0.05 * (0.4 + 1.8 * Math.exp(-r2 / (2 * 380 * 380)));
        out[o + 3] = 1 - 0.6 * Math.exp(-r2 / (2 * 260 * 260));
        out[o + 4] = 0.25 + 0.75 * u * u;
        out[o + 5] = 0.15 + 0.45 * r();
        out[o + 6] = r() * 2 * Math.PI;
      };
      const web = new Float32Array(8 * (nDust + nCore));
      for (let i = 0; i < nDust + nCore; i++) home(web, 8 * i, i >= nDust);
      let xmin = Infinity, xmax = -Infinity;
      for (let i = 0; i < g.n; i++) { xmin = Math.min(xmin, g.tx[i]); xmax = Math.max(xmax, g.tx[i]); }
      const title = new Float32Array(16 * g.n);
      for (let i = 0, o = 0; i < g.n; i++, o += 16) {
        home(title, o, false);
        const xn = (g.tx[i] - xmin) / (xmax - xmin);
        title[o + 8] = g.tx[i]; title[o + 9] = g.ty[i];
        title[o + 10] = 0.7 * xn + 0.25 * r(); title[o + 11] = -0.2 + 0.4 * r();
        title[o + 12] = 0.3 + 0.6 * r(); title[o + 13] = 0.3 + 0.6 * r();
      }
      for (const b of [this.webBuf, this.titleBuf]) if (b) gl.deleteBuffer(b);
      this.webBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.webBuf);
      gl.bufferData(gl.ARRAY_BUFFER, web, gl.STATIC_DRAW);
      this.titleBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.titleBuf);
      gl.bufferData(gl.ARRAY_BUFFER, title, gl.STATIC_DRAW);
      this.nWeb = nDust + nCore;
      this.nTitle = g.n;
      this.density = density;
    }

     
    resize(w, h, r, offX, offY) {
      const gl = this.gl;
      this.canvas.width = w; this.canvas.height = h;
      this.r = r; this.off = [offX, offY];
      const density = Math.min(3.5, Math.max(1, r * r));   
      if (!this.density || Math.abs(density / this.density - 1) > 0.15) this.buildParticles(density);
      this.wscale = Math.max(r * r, 1) / this.density * Math.min(1, r * r);
      for (const t of [this.acc, this.half0, this.half1, this.small0, this.small1]) {
        if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb); }
      }
      const hw = Math.ceil(w / 2), hh = Math.ceil(h / 2), sw = Math.ceil(w / 8), sh = Math.ceil(h / 8);
      this.acc = target(gl, w, h, gl.RG16F, gl.NEAREST);
      this.half0 = target(gl, hw, hh, gl.RG16F, gl.LINEAR);
      this.half1 = target(gl, hw, hh, gl.RG16F, gl.LINEAR);
      this.small0 = target(gl, sw, sh, gl.RG16F, gl.LINEAR);
      this.small1 = target(gl, sw, sh, gl.RG16F, gl.LINEAR);
    }

    bindParticles(buf, title) {
      const gl = this.gl, stride = (title ? 16 : 8) * 4;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 16);
      if (title) {
        gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 32);
        gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, stride, 48);
      } else {
        gl.disableVertexAttribArray(2); gl.disableVertexAttribArray(3);
      }
    }

    blur(src, tmp, sigma) {   
      const gl = this.gl, rad = Math.min(40, Math.ceil(3 * Math.max(sigma[0], sigma[1])));
      for (const [s, d, dir] of [[src, tmp, [1 / src.w, 0]], [tmp, src, [0, 1 / src.h]]]) {
        this.pass(this.progs.blur, d, (u) => {
          gl.uniform1i(u.uSrc, this.tex(0, s.tex));
          gl.uniform2f(u.uDir, dir[0], dir[1]);
          gl.uniform2f(u.uSigma, sigma[0], sigma[1]);
          gl.uniform1i(u.uRad, rad);
        });
      }
    }

    


    render(t, z, peek) {
      if (!this.acc) return;   
      const gl = this.gl, P = this.progs.part, r = this.r;
      const ease = (x) => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
      gl.bindVertexArray(this.vao);
       
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.acc.fb);
      gl.viewport(0, 0, this.acc.w, this.acc.h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(P.p);
      const u = P.u;
      gl.uniform1i(u.uField, this.tex(0, this.field.tex));
      gl.uniform1i(u.uCurl, this.tex(1, this.curl.tex));
      gl.uniform2f(u.uGrid, GW, GH); gl.uniform2f(u.uC, WEB_C[0], WEB_C[1]);
      gl.uniform1f(u.uMargin, MARGIN); gl.uniform1f(u.uCell, CELL); gl.uniform1f(u.uT, t);
      gl.uniform1f(u.uDf, 0.45 + 0.75 * ease(t / 3.2));
      gl.uniform1f(u.uMixC, Math.cos(0.16 * t)); gl.uniform1f(u.uMixS, Math.sin(0.16 * t));
      gl.uniform1f(u.uFade, ease(t / 0.8));
      const cam = [this.hole[0], this.hole[1]];
      gl.uniform2f(u.uCamC, cam[0], cam[1]);
      gl.uniform1f(u.uZ, z);
      gl.uniform1f(u.uR, r); gl.uniform2f(u.uOff, this.off[0], this.off[1]);
      gl.uniform2f(u.uView, this.acc.w, this.acc.h);
      const ws = this.wscale;
      gl.uniform2f(u.uWs, ws * Math.pow(z, 0.45), 0);
      gl.uniform1i(u.uTitle, 0);
      this.bindParticles(this.webBuf, false);
      gl.drawArrays(gl.POINTS, 0, this.nWeb);
      gl.uniform2f(u.uWs, ws * Math.pow(z, 0.45), ws * Math.min(Math.pow(z, 0.8), 9));
      gl.uniform1i(u.uTitle, 1);
      this.bindParticles(this.titleBuf, true);
      gl.drawArrays(gl.POINTS, 0, this.nTitle);
      gl.disable(gl.BLEND);
       
      this.pass(this.progs.down, this.half0, (v) => {
        gl.uniform1i(v.uSrc, this.tex(0, this.acc.tex)); gl.uniform1i(v.uF, 2); gl.uniform1i(v.uTone, 1);
        gl.uniform2f(v.uGain, 1.4, 1.3);
      });
      this.pass(this.progs.down, this.small0, (v) => {
        gl.uniform1i(v.uSrc, this.tex(0, this.half0.tex)); gl.uniform1i(v.uF, 4); gl.uniform1i(v.uTone, 0);
      });
      this.blur(this.half0, this.half1, [Math.max(0.5, 0.8 * r), Math.max(0.5, 0.5 * r)]);
       
      this.blur(this.small0, this.small1, [Math.max(0.5, 3.5 * r), Math.max(0.5, 0.75 * r)]);
       
      this.pass(this.progs.comp, null, (v) => {
        gl.uniform1i(v.uAcc, this.tex(0, this.acc.tex));
        gl.uniform1i(v.uGlow, this.tex(1, this.half0.tex));
        gl.uniform1i(v.uHaze, this.tex(2, this.small0.tex));
        gl.uniform2f(v.uView, this.canvas.width, this.canvas.height);
        gl.uniform2f(v.uOff, this.off[0], this.off[1]);
        gl.uniform2f(v.uCamC, cam[0], cam[1]);
        gl.uniform2f(v.uGain, 1.4, 1.3);
        gl.uniform1f(v.uR, r); gl.uniform1f(v.uZ, z); gl.uniform1f(v.uPeek, peek);
        gl.uniform4f(v.uHole, this.hole[0], this.hole[1], this.hole[2], this.hole[3]);
      });
    }
  }

  




  const HZ = 735, FOCAL = 1150, END_BASELINE = 450;
   
   
  const SKY_C = [960, HZ + 2600], SKY_SPIN = 0.005, SKY_ARC = 0.8;
  const END_VS = HEAD + `
    layout(location = 0) in vec4 aA;
    layout(location = 1) in vec4 aB;
    uniform int uKind;   
    uniform float uT, uGlide, uHz, uF, uZ, uR;
    uniform vec2 uCamC, uOff, uView;
    uniform vec4 uWs, uSky, uBand;   
    out vec3 vW;
    out vec2 vF;
    const float PI = 3.14159265;
    void main() {
      vec2 p; float w; vec3 ch; float ws;
      if (uKind == 0) {
        if (aB.y > 0.5) {   
          p = aA.xy + uBand.xy * (mod(aB.z + uBand.z * uT, uBand.w) - aB.z);
        } else {            
          vec2 d = aA.xy - uSky.xy;
          float th = mod(atan(d.x, -d.y) + uSky.z * uT + 0.5 * uSky.w, uSky.w) - 0.5 * uSky.w;
          p = uSky.xy + length(d) * vec2(sin(th), -cos(th));
        }
        w = aA.z * (0.6 + 0.4 * sin(2.0 * PI * aA.w * uT + aB.x)) * clamp((uHz - 10.0 - p.y) / 70.0, 0.0, 1.0);
        ch = vec3(1.0, 0.0, 0.0); ws = uWs.x;
      } else if (uKind == 1) {
        float dz = aA.y - uGlide;
        float yw = 0.12 * sin(0.55 * aA.x + 1.8 * aA.y - 1.1 * uT) + 0.07 * sin(-0.9 * aA.x + 1.1 * aA.y - 0.8 * uT);
        p = vec2(960.0 + uF * aA.x / dz, uHz + uF * (1.0 - yw) / dz);
        float crest = (yw / 0.19 + 1.0) / 2.0;
        w = 0.85 * aA.z * (exp(-dz / 30.0) + 0.08) * (0.45 + 0.9 * pow(max(crest, 0.0), 1.5));
        ch = vec3(0.0, 1.0, 0.0); ws = uWs.y;
      } else if (uKind == 2) {
        float a = 2.0 * PI * aA.z * uT + aA.w;
        p = aA.xy + 0.6 * vec2(cos(a), sin(a));
        w = 0.75 * (0.9 + 0.1 * sin(2.0 * PI * aB.x * uT + aB.y));
        ch = vec3(0.0, 0.0, 1.0); ws = uWs.z;
      } else {
        float u = fract(aB.x + aB.y * uT);
        p = aA.xy + aA.zw * aB.z * u - vec2(0.0, 4.0 * u);
        w = 0.35 * (1.0 - u) * (1.0 - u);
        ch = vec3(0.0, 0.0, 1.0); ws = uWs.z;
      }
      float k = clamp(log(max(uZ, 1.0)) / log(8.0), 0.0, 1.0);
      vec2 s = uCamC + (vec2(960.0, 540.0) - uCamC) * k;
      vec2 dev = (s + (p - uCamC) * uZ) * uR + uOff;
      vW = ch * w * ws;
      vec2 corner = floor(dev - 0.5) + 1.0;
      vF = dev - 0.5 - floor(dev - 0.5);
      gl_Position = vec4(corner.x / uView.x * 2.0 - 1.0, 1.0 - corner.y / uView.y * 2.0, 0.0, 1.0);
      gl_PointSize = 2.0;
    }`;
  const END_PFS = HEAD + `in vec3 vW; in vec2 vF; out vec4 o;
    void main() {
      vec2 c = floor(gl_PointCoord * 2.0);
      o = vec4(vW * (c.x < 0.5 ? 1.0 - vF.x : vF.x) * (c.y < 0.5 ? 1.0 - vF.y : vF.y), 0.0);
    }`;
  const END_DOWN_FS = HEAD + `
    uniform sampler2D uSrc; uniform int uF; uniform bool uTone; uniform vec3 uGain; out vec4 o;
    void main() {
      ivec2 b = ivec2(gl_FragCoord.xy) * uF, lim = textureSize(uSrc, 0) - 1;
      vec3 s = vec3(0.0);
      for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
        if (x >= uF || y >= uF) continue;
        vec3 v = texelFetch(uSrc, min(b + ivec2(x, y), lim), 0).rgb;
        s += uTone ? 1.0 - exp(-uGain * v) : v;
      }
      o = vec4(s / float(uF * uF), 1.0);
    }`;
  const END_BLUR_FS = HEAD + `
    uniform sampler2D uSrc; uniform vec2 uDir; uniform vec3 uSigma; uniform int uRad; out vec4 o;
    void main() {
      vec2 uv = gl_FragCoord.xy / vec2(textureSize(uSrc, 0));
      vec3 inv = 1.0 / (2.0 * uSigma * uSigma), acc = texture(uSrc, uv).rgb, ws = vec3(1.0);
      for (int i = 1; i <= 40; i++) {
        if (i > uRad) break;
        float fi = float(i);
        vec3 w = exp(-fi * fi * inv);
        acc += w * (texture(uSrc, uv + uDir * fi).rgb + texture(uSrc, uv - uDir * fi).rgb);
        ws += 2.0 * w;
      }
      o = vec4(acc / ws, 1.0);
    }`;
  const END_COMP_FS = HEAD + `
    uniform sampler2D uAcc, uGlow, uHaze;
    uniform vec2 uView, uOff, uCamC; uniform vec3 uGain; uniform float uR, uZ, uOpen, uHz; uniform vec4 uHole;
    out vec4 o;
    const vec3 YELLOW = vec3(248.0, 212.0, 88.0), WHITE = vec3(255.0, 253.0, 248.0), WARM = vec3(255.0, 251.0, 240.0);   
    const vec3 CHAMPAGNE = vec3(234.0, 214.0, 168.0);
    vec3 sky(float y) {   
      vec3 top = vec3(5.0, 8.0, 19.0), mid = vec3(21.0, 30.0, 57.0), low = vec3(8.0, 12.0, 27.0);
      vec3 g = y < uHz ? top + (mid - top) * pow(clamp(y / uHz, 0.0, 1.0), 1.8)
                       : mid + (low - mid) * pow(clamp((y - uHz) / (1080.0 - uHz), 0.0, 1.0), 0.5);
      return g + YELLOW * 0.05 * exp(-pow((y - uHz + 8.0) / 52.0, 2.0));
    }
    vec3 tint(vec3 base, float e, vec3 col, float hotAt, float span) {
      vec3 c = base + (col - base) * clamp(e, 0.0, 1.0);
      return c + (WARM - c) * clamp((e - hotAt) / span, 0.0, 1.0);
    }
    void main() {
      vec3 L = 1.0 - exp(-uGain * texelFetch(uAcc, ivec2(gl_FragCoord.xy), 0).rgb);
      vec2 uv = gl_FragCoord.xy / uView;
      vec3 g = texture(uGlow, uv).rgb, h = texture(uHaze, uv).rgb;
      float es = 0.95 * L.r + 0.3 * g.r + 0.1 * h.r;    
      float ea = 0.85 * L.g + 0.5 * g.g + 0.9 * h.g;    
      float et = 0.95 * L.b + 0.3 * g.b + 0.2 * h.b;    
      vec2 d = (vec2(gl_FragCoord.x, uView.y - gl_FragCoord.y) - uOff) / uR;
      float k = clamp(log(max(uZ, 1.0)) / log(8.0), 0.0, 1.0);
      vec2 s = uCamC + (vec2(960.0, 540.0) - uCamC) * k;
      vec2 wpt = uCamC + (d - s) / uZ;
      vec3 c = sky(wpt.y);
      c = tint(c, es, WHITE, 1.0, 0.8);
      c = tint(c, ea, CHAMPAGNE, 1.0, 0.8);
      c = tint(c, et, WHITE, 1.0, 0.5);
      vec2 q = (d - vec2(960.0, 540.0)) / vec2(960.0, 540.0);
      c *= 1.0 - 0.18 * dot(q, q);
      float rho = length((wpt - uHole.xy) / uHole.zw);
      float e = 1.0 / (uR * uZ * min(uHole.z, uHole.w));
      float a = 1.0 - clamp((1.0 - rho) / e + 0.5, 0.0, 1.0) * uOpen;
      o = vec4(c / 255.0 * a, a);
    }`;

  class EndScene extends Renderer {
    constructor(canvas) {
      super(canvas);
      const gl = this.gl;
      this.progs = {
        part: program(gl, END_VS, END_PFS), down: program(gl, FULL_VS, END_DOWN_FS),
        blur: program(gl, FULL_VS, END_BLUR_FS), comp: program(gl, FULL_VS, END_COMP_FS),
      };
    }

    buildParticles(density) {
      const gl = this.gl, r = rng(5);
      const buf = (data) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; };
      for (const b of this.bufs || []) gl.deleteBuffer(b.buf);
       
       
       
       
      const nField = Math.round(0.7 * 130000 * density);
      const p0 = [-150, HZ - 330], p1 = [W + 150, -220];
      const len = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
      const dir = [(p1[0] - p0[0]) / len, (p1[1] - p0[1]) / len], nrm = [-dir[1], dir[0]];
      const ext = 0.12 * len, bandLen = len + 2 * ext;   
      const nBand = Math.round(0.3 * 130000 * density * bandLen / len), nSky = nField + nBand;
      const rIn = SKY_C[1] - HZ, rOut = rIn + 1000;   
      const stars = new Float32Array(8 * nSky);
      for (let i = 0; i < nSky; i++) {
        let x, y, band = 0, s = 0;
        if (i < nField) {
          const th = (r() - 0.5) * SKY_ARC, rad = Math.sqrt(rIn * rIn + r() * (rOut * rOut - rIn * rIn));
          x = SKY_C[0] + rad * Math.sin(th); y = SKY_C[1] - rad * Math.cos(th);
        } else {
          s = r() * bandLen;
          const t = (s - ext) / len, clump = 0.5 + 0.5 * Math.sin(2 * Math.PI * (2.3 * t + 0.2)) * Math.sin(2 * Math.PI * (5.1 * t + 0.7));
          const off = normal(r) * 100 * (0.45 + clump);
          x = p0[0] + dir[0] * (s - ext) + nrm[0] * off; y = p0[1] + dir[1] * (s - ext) + nrm[1] * off;
          band = 1;
        }
        const o = 8 * i;
        stars[o] = x; stars[o + 1] = y;
        stars[o + 2] = 0.1 + 1.9 * Math.pow(r(), 6); stars[o + 3] = 0.4 + 1.2 * r(); stars[o + 4] = r() * 2 * Math.PI;
        stars[o + 5] = band; stars[o + 6] = s;
      }
       
      const reach = Math.abs((SKY_C[0] - p0[0]) * nrm[0] + (SKY_C[1] - p0[1]) * nrm[1]);
      this.band = [dir[0], dir[1], SKY_SPIN * reach, bandLen];
       
      const nSea = Math.round(380000 * density);
      const sea = new Float32Array(8 * nSea);
      for (let i = 0; i < nSea; i++) {
        const far = r() < 0.28, d = far ? 50 + r() * 210 : 4.2 + r() * (50 + 0.35 * 10 - 4.2);
        const u = r(), o = 8 * i;
        sea[o] = (r() * 2 - 1) * (W / 2 + 140) / FOCAL * d; sea[o + 1] = d; sea[o + 2] = 0.35 + 0.65 * u * u;
      }
       
      const g = glyphs(r, density, END_BASELINE, 0.12);
      this.hole = g.hole;
      const title = new Float32Array(8 * g.n);
      for (let i = 0, o = 0; i < g.n; i++, o += 8) {
        title[o] = g.tx[i]; title[o + 1] = g.ty[i];
        title[o + 2] = 0.3 + 0.5 * r(); title[o + 3] = r() * 2 * Math.PI; title[o + 4] = 0.2 + 0.5 * r(); title[o + 5] = r() * 2 * Math.PI;
      }
      const dust = new Float32Array(8 * g.na);
      for (let i = 0, o = 0; i < g.na; i++, o += 8) {
        dust[o] = g.ax[i]; dust[o + 1] = g.ay[i]; dust[o + 2] = g.anx[i]; dust[o + 3] = g.any[i];
        dust[o + 4] = r(); dust[o + 5] = 0.22 + 0.2 * r(); dust[o + 6] = 6 + 12 * r();
      }
      this.bufs = [{ buf: buf(stars), n: nSky, kind: 0 }, { buf: buf(sea), n: nSea, kind: 1 },
        { buf: buf(title), n: g.n, kind: 2 }, { buf: buf(dust), n: g.na, kind: 3 }];
      this.density = density;
    }

    resize(w, h, r, offX, offY) {
      const gl = this.gl;
      this.canvas.width = w; this.canvas.height = h;
      this.r = r; this.off = [offX, offY];
      const density = Math.min(2.5, Math.max(1, r * r));
      if (!this.density || Math.abs(density / this.density - 1) > 0.15) this.buildParticles(density);
      this.wscale = Math.max(r * r, 1) / this.density * Math.min(1, r * r);
      for (const t of [this.acc, this.half0, this.half1, this.small0, this.small1]) {
        if (t) { gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb); }
      }
      const hw = Math.ceil(w / 2), hh = Math.ceil(h / 2), sw = Math.ceil(w / 8), sh = Math.ceil(h / 8);
      this.acc = target(gl, w, h, gl.RGBA16F, gl.NEAREST);
      this.half0 = target(gl, hw, hh, gl.RGBA16F, gl.LINEAR);
      this.half1 = target(gl, hw, hh, gl.RGBA16F, gl.LINEAR);
      this.small0 = target(gl, sw, sh, gl.RGBA16F, gl.LINEAR);
      this.small1 = target(gl, sw, sh, gl.RGBA16F, gl.LINEAR);
    }

    blur3(src, tmp, sigma) {
      const gl = this.gl, rad = Math.min(40, Math.ceil(3 * Math.max(...sigma)));
      for (const [a, b, dir] of [[src, tmp, [1 / src.w, 0]], [tmp, src, [0, 1 / src.h]]]) {
        this.pass(this.progs.blur, b, (u) => {
          gl.uniform1i(u.uSrc, this.tex(0, a.tex));
          gl.uniform2f(u.uDir, dir[0], dir[1]);
          gl.uniform3f(u.uSigma, sigma[0], sigma[1], sigma[2]);
          gl.uniform1i(u.uRad, rad);
        });
      }
    }

    

    render(t, z, open) {
      if (!this.acc) return;   
      const gl = this.gl, P = this.progs.part, r = this.r, cam = [this.hole[0], this.hole[1]];
      gl.bindVertexArray(this.vao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.acc.fb);
      gl.viewport(0, 0, this.acc.w, this.acc.h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(P.p);
      const u = P.u;
      gl.uniform1f(u.uT, t); gl.uniform1f(u.uGlide, 3.5 * (1 - Math.exp(-t / 10)));
      gl.uniform1f(u.uHz, HZ); gl.uniform1f(u.uF, FOCAL);
      gl.uniform2f(u.uCamC, cam[0], cam[1]);
      gl.uniform1f(u.uZ, z);
      gl.uniform1f(u.uR, r); gl.uniform2f(u.uOff, this.off[0], this.off[1]); gl.uniform2f(u.uView, this.acc.w, this.acc.h);
      const ws = this.wscale;
      gl.uniform4f(u.uWs, ws * Math.pow(z, 0.45), ws * Math.pow(z, 0.45), ws * Math.min(Math.pow(z, 0.8), 9), 0);
      gl.uniform4f(u.uSky, SKY_C[0], SKY_C[1], SKY_SPIN, SKY_ARC);
      gl.uniform4f(u.uBand, this.band[0], this.band[1], this.band[2], this.band[3]);
      for (const b of this.bufs) {
        gl.uniform1i(u.uKind, b.kind);
        gl.bindBuffer(gl.ARRAY_BUFFER, b.buf);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 32, 0);
        gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 16);
        gl.disableVertexAttribArray(2); gl.disableVertexAttribArray(3);
        gl.drawArrays(gl.POINTS, 0, b.n);
      }
      gl.disable(gl.BLEND);
      this.pass(this.progs.down, this.half0, (v) => {
        gl.uniform1i(v.uSrc, this.tex(0, this.acc.tex)); gl.uniform1i(v.uF, 2); gl.uniform1i(v.uTone, 1);
        gl.uniform3f(v.uGain, 1.4, 1.4, 1.3);
      });
      this.pass(this.progs.down, this.small0, (v) => {
        gl.uniform1i(v.uSrc, this.tex(0, this.half0.tex)); gl.uniform1i(v.uF, 4); gl.uniform1i(v.uTone, 0);
      });
      const hr = (x) => Math.max(0.5, x * r);
      this.blur3(this.half0, this.half1, [hr(0.5), hr(0.8), hr(0.5)]);        
      this.blur3(this.small0, this.small1, [hr(0.75), hr(3.5), hr(0.75)]);    
      this.pass(this.progs.comp, null, (v) => {
        gl.uniform1i(v.uAcc, this.tex(0, this.acc.tex));
        gl.uniform1i(v.uGlow, this.tex(1, this.half0.tex));
        gl.uniform1i(v.uHaze, this.tex(2, this.small0.tex));
        gl.uniform2f(v.uView, this.canvas.width, this.canvas.height);
        gl.uniform2f(v.uOff, this.off[0], this.off[1]);
        gl.uniform2f(v.uCamC, cam[0], cam[1]);
        gl.uniform3f(v.uGain, 1.4, 1.4, 1.3);
        gl.uniform1f(v.uR, r); gl.uniform1f(v.uZ, z); gl.uniform1f(v.uOpen, open); gl.uniform1f(v.uHz, HZ);
        gl.uniform4f(v.uHole, this.hole[0], this.hole[1], this.hole[2], this.hole[3]);
      });
    }
  }

   
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const root = document.documentElement;
  const clamp = (x) => Math.min(1, Math.max(0, x));
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
  const hero = document.querySelector('.hero');
  if (!hero) return;
  const pin = hero.querySelector('.hero-pin');
  const box = hero.querySelector('.stage-box');
  const stages = [...hero.querySelectorAll('.stage')];
  const over = hero.querySelector('.stage.over');
  const canvas = hero.querySelector('.hero-gl');
  const sub = hero.querySelector('.hero-sub');
  const wall = hero.querySelector('.wall');
  const meta = hero.querySelector('.hero-meta');
  const metaIn = hero.querySelector('.meta-in');
  const cue = hero.querySelector('.scroll-cue');
  const wallCap = hero.querySelector('.wall-caption');
  const endEl = document.querySelector('.ending');
  const endBox = endEl.querySelector('.end-box');
  const endStage = endEl.querySelector('.stage');
  const endCanvas = endEl.querySelector('.end-gl');
  const endWall = endEl.querySelector('.end-wall');
  const endPin = endEl.querySelector('.end-pin');
  const endNote = endEl.querySelector('.end-note');
  const SW = 1920, SH = 1080, SPAN = 1700;   
  let gl = null;
  try { gl = new Hero(canvas); } catch (e) { console.warn('title page drawn as a picture:', e.message); }
  if (!gl) root.classList.add('no-gl');
  const still = !gl || reduce;   
  root.classList.toggle('still', still);
  let compact = false;
  let endGl = null, endLayout = null;   

  function sizeCanvas(renderer, el, s, tx, ty) {   
    const cw = el.clientWidth, ch = el.clientHeight;
    if (!cw || !ch) return;   
    let k = Math.min(2, window.devicePixelRatio || 1);
    if (cw * ch * k * k > 6e6) k = Math.sqrt(6e6 / (cw * ch));
    renderer.resize(Math.round(cw * k), Math.round(ch * k), s * k, tx * k, ty * k);
  }
  function layout() {
    const vw = innerWidth, vh = innerHeight;
    compact = still || vw / vh < 1.15 || vw < 760;
    root.classList.toggle('compact', compact);
    let s, ty;
    if (compact) {   
      s = vw / SPAN;
      ty = -230 * s;
      box.style.setProperty('--crop-h', `${570 * s}px`);
    } else {         
      s = Math.min(Math.max(vw / SW, vh / SH), vw / SPAN);
      ty = (vh - SH * s) / 2;
    }
    const tx = (vw - SW * s) / 2;
    stages.forEach((st) => { st.style.transform = `translate(${tx}px, ${ty}px) scale(${s})`; });
    pin.style.setProperty('--s', s);
    pin.style.setProperty('--ty', `${ty}px`);
    meta.style.setProperty('--k', 1);
    if (!compact) {   
      for (let k = 1; k > 0.69; k -= 0.05) {
        meta.style.setProperty('--k', k.toFixed(2));
        if (meta.offsetTop + meta.offsetHeight <= vh - 70) break;
      }
    }
    if (gl) sizeCanvas(gl, box, s, tx, ty);
     
    const ety = compact ? -250 * s : ty;
    endBox.style.setProperty('--end-h', `${750 * s}px`);
    endStage.style.transform = `translate(${tx}px, ${ety}px) scale(${s})`;
    endPin.style.setProperty('--s', s);
    endPin.style.setProperty('--ty', `${ety}px`);
    endLayout = { s, tx, ty: ety };
    if (endGl) sizeCanvas(endGl, endBox, s, tx, ety);
    kick();
    endKick();
  }

  let t0 = 0;   
  let raf = 0, heroOn = true, wallReady = false, metaShown = false;
  const Z = (u) => Math.exp(Math.log(90) * Math.pow(u, 2.4));   
  function showMeta() {
    if (metaShown) return;
    metaShown = true;
    metaIn.classList.add('in');
    cue.classList.add('in');
  }
  function loadWall() {
    if (wallReady) return;
    wallReady = true;
    wall.preload = 'auto';
    wall.load();
  }
  function tick(now) {
    raf = 0;
    if (!t0) t0 = now;
    const t = still ? 4.0 : (now - t0) / 1000;
    if (t > 3.0) sub.classList.add('in');
    if (t > 3.4) showMeta();
    const r = hero.getBoundingClientRect();
    const p = compact ? 0 : clamp(-r.top / (hero.offsetHeight - innerHeight));
    meta.style.opacity = 1 - smooth(0.0, 0.05, p);
    over.style.setProperty('--fade', 1 - smooth(0.03, 0.09, p));
    cue.style.visibility = p > 0.01 ? 'hidden' : '';
    wallCap.style.opacity = smooth(0.72, 0.84, p);
    const peek = smooth(0.03, 0.11, p);
    const u = clamp((p - 0.12) / 0.46);
    if (!compact) {
      if (t > 2.5 || p > 0) loadWall();
      if (peek > 0.001) { if (wall.paused) { const q = wall.play(); if (q && q.catch) q.catch(() => {}); } }
      else if (!wall.paused) wall.pause();
      wall.style.transform = `scale(${1 + 0.25 * (1 - smooth(0.12, 0.72, p))})`;   
    }
    if (gl) gl.render(t, Z(u), peek);
    if (!still && heroOn && !document.hidden) raf = requestAnimationFrame(tick);
  }
  function kick() { if (!raf) raf = requestAnimationFrame(tick); }
  if (still) { sub.classList.add('in'); showMeta(); }
  new IntersectionObserver((es) => es.forEach((e) => { heroOn = e.isIntersecting; if (heroOn) kick(); }), { threshold: 0 }).observe(hero);
  document.addEventListener('visibilitychange', kick);
  addEventListener('scroll', kick, { passive: true });
  addEventListener('resize', layout);
  addEventListener('load', layout);
  layout();
  requestAnimationFrame(layout);
  document.querySelectorAll('a.btn.soon').forEach((a) => a.addEventListener('click', (e) => e.preventDefault()));

   
  let endT0 = 0, endRaf = 0, endOn = false;
  const ZOUT = (u) => Math.exp(Math.log(90) * Math.pow(1 - u, 2.4));
  function endTick(now) {
    endRaf = 0;
    if (!endGl) return;
    if (!endT0) endT0 = now;
    const t = still ? 12.0 : (now - endT0) / 1000;
    const q = compact ? 1 : clamp(-endEl.getBoundingClientRect().top / (endEl.offsetHeight - innerHeight));
    const u = clamp((q - 0.05) / 0.55);
    const open = 1 - smooth(0.62, 0.8, q);
    endNote.style.opacity = compact ? 1 : smooth(0.66, 0.82, q);   
    if (!compact) {
      if (open > 0.001) { if (endWall.paused) { endWall.preload = 'auto'; const p = endWall.play(); if (p && p.catch) p.catch(() => {}); } }
      else if (!endWall.paused) endWall.pause();
      endWall.style.transform = `scale(${1 + 0.25 * smooth(0, 1, u)})`;
    }
    endGl.render(t, ZOUT(u), compact ? 0 : open);
    if (!still && endOn && !document.hidden) endRaf = requestAnimationFrame(endTick);
  }
  function endKick() { if (endGl && !endRaf) endRaf = requestAnimationFrame(endTick); }
  if (gl && !reduce) {
    new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting && !endGl) {
        try { endGl = new EndScene(endCanvas); } catch (err) { endEl.classList.add('no-gl'); return; }
        sizeCanvas(endGl, endBox, endLayout.s, endLayout.tx, endLayout.ty);
        endKick();
      }
    }), { rootMargin: '100% 0px' }).observe(endEl);
    new IntersectionObserver((es) => es.forEach((e) => { endOn = e.isIntersecting; if (endOn) endKick(); }), { threshold: 0 }).observe(endEl);
    addEventListener('scroll', endKick, { passive: true });
    document.addEventListener('visibilitychange', endKick);
  }
})();
