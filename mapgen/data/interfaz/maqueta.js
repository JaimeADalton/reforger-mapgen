/* La maqueta: el mapa en relieve, dibujado con WebGL. Recibe los apuntes de la obra (mapgen/vivo.py) y los va levantando: el terreno se talla, los ríos corren,
   los caminos se abren a lápiz y luego a tinta, las casas brotan pueblo a pueblo y el bosque se extiende. Las coordenadas son metros: x hacia el este, z hacia el norte. */
const N = 513, TELA = 2048;
const corto = matchMedia("(prefers-reduced-motion: reduce)");
const suave = t => t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);

const PALETA = { // bajo, medio, alto y roca de cada clima; luego los cultivos y el prado
  templado: [[.47, .58, .35], [.54, .60, .38], [.60, .56, .42], [.55, .52, .48], ["#cdb867", "#93a955", "#a08056", "#b7a34f", "#7f9a4c", "#8fae5e"]],
  arido: [[.81, .69, .48], [.77, .60, .41], [.67, .47, .33], [.58, .42, .33], ["#c2ab5e", "#8f9d50", "#a57e50", "#b59a4c", "#78924a", "#b3a262"]],
  montana: [[.60, .60, .38], [.58, .55, .37], [.60, .56, .47], [.55, .53, .51], ["#cbb45f", "#8fa355", "#a28056", "#b7a251", "#7c954b", "#9aa860"]],
  tropical: [[.36, .53, .29], [.31, .47, .26], [.38, .46, .30], [.46, .42, .37], ["#8fb457", "#6fa050", "#9a7650", "#a9b257", "#5f9048", "#7fae5c"]],
  sabana: [[.77, .67, .41], [.72, .60, .37], [.62, .50, .34], [.52, .45, .40], ["#cfb660", "#9aa552", "#a87a4c", "#bda04c", "#86984c", "#b9ab60"]],
  mediterraneo: [[.66, .64, .42], [.62, .58, .38], [.66, .58, .44], [.67, .63, .56], ["#cfb766", "#99a458", "#a97f56", "#b9a251", "#83954f", "#a5ab62"]],
  artico: [[.58, .57, .44], [.52, .50, .42], [.62, .60, .57], [.50, .49, .49], ["#b9ae6e", "#8d9b5e", "#93795a", "#a99b5c", "#7d8d55", "#98a268"]],
  costero: [[.52, .62, .42], [.50, .57, .38], [.55, .55, .42], [.50, .49, .47], ["#cbb768", "#90a758", "#9d7f58", "#b5a353", "#7d984e", "#8dac60"]],
  urbano: [[.52, .58, .40], [.54, .56, .40], [.56, .54, .42], [.52, .50, .46], ["#c9b566", "#90a457", "#9c7e57", "#b3a052", "#7d954d", "#8ea85f"]],
};
const TEJADO = { templado: [[.66, .33, .23], [.55, .30, .24], [.46, .38, .34]], arido: [[.80, .68, .50], [.74, .61, .44], [.84, .74, .58]], montana: [[.72, .60, .44], [.64, .52, .40], [.78, .67, .50]], tropical: [[.62, .52, .36], [.58, .36, .26], [.52, .47, .40]], sabana: [[.66, .54, .36], [.60, .40, .28], [.56, .50, .42]], mediterraneo: [[.76, .42, .27], [.70, .38, .25], [.80, .50, .33]], artico: [[.48, .24, .21], [.30, .34, .38], [.42, .35, .30]], costero: [[.62, .32, .24], [.36, .38, .41], [.52, .36, .30]], urbano: [[.60, .32, .25], [.44, .43, .43], [.56, .50, .45]] };
const COPA = { verano: [[.17, .29, .20], [.27, .42, .20], [.33, .50, .24]], primavera: [[.19, .32, .21], [.38, .54, .25], [.36, .53, .26]], "otoño": [[.19, .30, .20], [.53, .41, .19], [.40, .50, .22]], invierno: [[.20, .30, .24], [.42, .38, .31], [.33, .46, .26]] };
const VIA = [ // ancho en metros, mínimo en puntos, tinta y borde: asfalto, calle, tierra, pista forestal, sendero
  [7.2, 3.1, "#4a4744", "#efe9dc"], [4.8, 2.2, "#6b645c", "#e9e1d2"], [4.2, 2, "#b99462", "#7d6340"], [3.6, 1.6, "#a4814f", ""], [1.6, 1.1, "#8a6b43", ""]];
export const BANDO = { US: "#2f5fa6", URSS: "#b2352c", FIA: "#4d7d33" };

const TERRENO_V = `#version 300 es
precision highp float; uniform highp sampler2D hA,hB; uniform float mez,ex,lado,fondo; uniform mat4 vp; in vec3 p; out vec2 uv; out float alt,met; out float abajo;
float H(vec2 q){q=(q*${N - 1}.+.5)/${N}.;return mix(texture(hA,q).r,texture(hB,q).r,mez);}
void main(){uv=p.xy;alt=H(uv);float y=max(alt,0.)*ex/lado;if(p.z>.5)y=fondo;abajo=p.z;met=p.z>.5?fondo*lado/ex:max(alt,0.);gl_Position=vp*vec4(uv.x-.5,y,.5-uv.y,1.);}`;
const TERRENO_F = `#version 300 es
precision highp float; precision highp sampler2D; uniform highp sampler2D hA,hB; uniform sampler2D tela,plano,nieve; uniform float mez,ex,lado,alto,verPlano,verNieve,ahora,paso,canto; uniform vec3 c0,c1,c2,c3; in vec2 uv; in float alt,met,abajo; out vec4 o;
float H(vec2 q){q=(q*${N - 1}.+.5)/${N}.;return mix(texture(hA,q).r,texture(hB,q).r,mez);}
float az(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float ru(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(az(i),az(i+vec2(1,0)),f.x),mix(az(i+vec2(0,1)),az(i+vec2(1,1)),f.x),f.y);}
void main(){
 if(canto>.5){float h=H(uv);vec3 c;if(met>h+.01)c=mix(vec3(.45,.66,.73),vec3(.17,.35,.47),clamp((-met)/30.,0.,1.));else{float d=(h-met);float b=ru(vec2(d*.045+ru(uv*9.)*1.6,1.));c=mix(vec3(.45,.36,.28),vec3(.60,.50,.39),smoothstep(.35,.65,b));c=mix(vec3(.24,.21,.15),c,smoothstep(0.,lado*.0022,d));}
  o=vec4(c*(abs(uv.x-.5)>abs(uv.y-.5)?.80:.95),1.);return;}
 float e=1.2/${N}.;float a=H(uv-vec2(e,0)),b=H(uv+vec2(e,0)),c=H(uv-vec2(0,e)),d=H(uv+vec2(0,e));vec2 g=vec2(b-a,d-c)/(2.*e*lado);vec3 L=normalize(vec3(-.58,.74,-.42));
 vec3 n=normalize(vec3(-g.x*ex,1.,g.y*ex));float luz=.40+.80*max(dot(n,L),0.);float r=ru(uv*lado/70.)*.5+ru(uv*lado/23.)*.5;float t=clamp(alt/alto,0.,1.);
 vec3 k=t<.45?mix(c0,c1,t/.45):mix(c1,c2,(t-.45)/.55);k=mix(k,c3,smoothstep(.52,.95,length(g)));k*=.93+.14*r;
 if(verNieve>0.)k=mix(k,vec3(.94,.96,.98),texture(nieve,uv).r*verNieve);
 float q=alt/paso,w=max(.00001,fwidth(q));if(alt>1.&&w<.5)k*=1.-.17*(1.-min(abs(fract(q-.5)-.5)/w,1.));
 vec4 T=texture(tela,uv);k=k*(1.-T.a)+T.rgb;k*=luz;
 if(alt<0.){float p=clamp(-alt/26.,0.,1.);vec3 m=mix(vec3(.53,.74,.78),vec3(.15,.34,.48),pow(p,.6));float o2=ru(uv*lado/16.+vec2(ahora*.5,ahora*.3))*.5+ru(uv*lado/7.-vec2(ahora*.4,-ahora*.6))*.5;m*=.93+.14*o2;m+=.22*smoothstep(-1.1,-.1,alt)*(.5+.5*sin(ahora*1.2+alt*5.));k=m*(1.-T.a)+T.rgb;}
 if(verPlano>0.){vec3 P=texture(plano,uv).rgb*(.86+.12*min(luz,1.1));float sin1=max(smoothstep(.0,.012,uv.x-.275*2048./lado),smoothstep(0.,.012,uv.y-.056)),sin2=smoothstep(.0185,.026,distance(uv,vec2(.9775,.9717)));k=mix(k,P,verPlano*sin1*sin2);} // la escala y la aguja del plano no se tienden sobre el terreno
 o=vec4(k,1.);}`;
const CASA_V = `#version 300 es
precision highp float; uniform highp sampler2D hA,hB; uniform float mez,ex,lado,ahora,gordo; uniform mat4 vp; uniform vec3 tj[3]; in vec4 v; in vec3 nr; in vec4 a; in vec4 b; out vec3 col;
float H(vec2 q){q=(q*${N - 1}.+.5)/${N}.;return mix(texture(hA,q).r,texture(hB,q).r,mez);}
void main(){float t=clamp((ahora-b.w)/.55,0.,1.);float g=t<=0.?0.:1.+2.2*pow(t-1.,3.)+1.2*pow(t-1.,2.);vec2 q=a.xy/lado;float y=max(H(q),0.)*ex/lado;float c=cos(a.z),s=sin(a.z);vec2 l=v.xz*b.xy*gordo;vec2 m=a.xy+vec2(c*l.x-s*l.y,s*l.x+c*l.y);
 gl_Position=vp*vec4(m.x/lado-.5,y+v.y*b.z*gordo*1.25*g/lado-(g<=0.?9.:0.),.5-m.y/lado,1.);vec3 n=normalize(vec3(c*nr.x-s*nr.z,nr.y,-(s*nr.x+c*nr.z)));float luz=.46+.72*max(dot(n,normalize(vec3(-.58,.74,-.42))),0.);
 float h=fract(sin(dot(a.xy,vec2(12.98,78.23)))*43758.5);vec3 te=h<.45?tj[0]:h<.8?tj[1]:tj[2];vec3 pa=mix(vec3(.90,.86,.77),vec3(.80,.74,.64),h);int k=int(a.w+.5);if(k==1){te=vec3(.50,.46,.41);pa=vec3(.62,.56,.48);}else if(k==2){te=vec3(.30,.27,.25);pa=vec3(.40,.36,.33);}else if(k==3){te=vec3(.33,.36,.25);pa=vec3(.45,.46,.36);}else if(k==4){te=mix(te,vec3(.52,.55,.58),.6);}
 col=(v.w>.5?te:pa)*luz;}`;
const ARBOL_V = `#version 300 es
precision highp float; uniform highp sampler2D hA,hB; uniform float mez,ex,lado,ahora,talla; uniform mat4 vp; uniform vec3 cp[3]; in vec4 a; out vec3 col; flat out float cl; flat out float tm;
float H(vec2 q){q=(q*${N - 1}.+.5)/${N}.;return mix(texture(hA,q).r,texture(hB,q).r,mez);}
void main(){vec2 q=a.xy/lado;float h=H(q);float g=clamp((ahora-a.w)/.6,0.,1.);float e=2./${N}.;vec2 d=vec2(H(q+vec2(e,0))-H(q-vec2(e,0)),H(q+vec2(0,e))-H(q-vec2(0,e)))/(2.*e*lado);vec3 n=normalize(vec3(-d.x*ex,1.,d.y*ex));float luz=.42+.78*max(dot(n,normalize(vec3(-.58,.74,-.42))),0.);
 gl_Position=vp*vec4(q.x-.5,max(h,0.)*ex/lado+4./lado-(g<=0.?9.:0.),.5-q.y,1.);float z=fract(sin(dot(a.xy,vec2(39.3,11.1)))*4375.5);tm=max(1.7,talla*(.8+.5*z)/gl_Position.w)*g;gl_PointSize=tm;cl=a.z;int k=int(a.z+.5);col=cp[k]*(.82+.36*z)*luz;}`;
const ARBOL_F = `#version 300 es
precision highp float; in vec3 col; flat in float cl; flat in float tm; out vec4 o;
void main(){vec2 p=gl_PointCoord*2.-1.;float s=1.;if(tm>3.){if(cl<.5){if(abs(p.x)>(p.y+1.)*.42)discard;}else if(dot(p,p)>1.)discard;s=1.12-.34*(p.x*.5+p.y*.6);}o=vec4(col*s,1.);}`;
const LISO_F = `#version 300 es
precision highp float; in vec3 col; out vec4 o; void main(){o=vec4(col,1.);}`;

const b64 = t => Uint8Array.from(atob(t), c => c.charCodeAt());
const imagen = png => new Promise((si, no) => { const i = new Image(); i.onload = () => si(i); i.onerror = no; i.src = "data:image/png;base64," + png; });
async function puntos(png) { const i = await imagen(png), c = new OffscreenCanvas(i.width, i.height), x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(i, 0, 0); return { n: i.width, d: x.getImageData(0, 0, i.width, i.height).data }; }
const largo = p => { let s = 0; for (let i = 2; i < p.length; i += 2) s += Math.hypot(p[i] - p[i - 2], p[i + 1] - p[i - 1]); return s || 1; };

function por(a, b) { const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s; } return o; }

export class Maqueta {
  constructor(lienzo, rotulos) {
    this.c = lienzo; this.r = rotulos; const g = this.g = lienzo.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true }); this.vale = !!g;
    this.t0 = performance.now(); this.cam = { yaw: -.42, pitch: .62, d: 2.5, x: 0, z: 0 }; this.meta = null; this.gira = false; this.toca = 0; this.desv = [0, 0]; this.tapa = [0, 0]; this.mia = true; this.alVer = null;
    this.tela = new OffscreenCanvas(TELA, TELA); this.x = this.tela.getContext("2d"); this.limpia(4096, "templado", "verano");
    if (!g) return; this.monta(); this.mandos(); new ResizeObserver(() => { this.sucia = true; this.ajusta(0); }).observe(lienzo);
    lienzo.addEventListener("webglcontextlost", e => { e.preventDefault(); this.vale = false; }); lienzo.addEventListener("webglcontextrestored", () => { this.vale = true; this.monta(); this.sube();
      if (this.imagenPlano) this.textura(this.pl, this.imagenPlano, true);
      if (this.imagenNieve) this.textura(this.nv, this.imagenNieve, false);
      if (this.instancias) {
        g.bindBuffer(g.ARRAY_BUFFER, this.bArb);
        g.bufferData(g.ARRAY_BUFFER, this.instancias, g.DYNAMIC_DRAW);
      }
      this.sucia = this.telaSucia = true; });
    const pinta = () => { requestAnimationFrame(pinta); if (this.vale && lienzo.clientWidth && !document.hidden) this.cuadro(); }; pinta();
  }
  get ya() { return (performance.now() - this.t0) / 1000; }

  limpia(lado, clima, estacion, relief) {
    this.imagenPlano = this.imagenNieve = this.instancias = null;
    Object.assign(this, { lado, clima: PALETA[clima] ? clima : "templado", estacion: COPA[estacion] ? estacion : "verano", relief: relief || 200, rios: [], lagos: [], vias: new Map(), viejas: [], campo: null, nieva: 0, tren: null, presa: null, pueblos: [], bases: [], aros: [], hayPlano: 0, planoDesde: 0, casas: [], nCasas: 0, nArb: 0, telaHasta: 0, telaSucia: true, sucia: true, hayRelieve: false });
    this.ex = Math.min(3, Math.max(1, .095 * lado / Math.max(this.relief, 1))); this.alto = this.relief; this.act = new Float32Array(N * N).fill(.5); this.des = this.act.slice(); this.mt = 0; this.md = 0; this.lab = []; if (this.r) this.r.replaceChildren(); if (this.vale && this.pt) this.sube();
  }

  /* ── datos ── */
  alturas(q, dur, crudo) {
    const u = new Uint16Array(b64(q.h).buffer), n = q.n, k = (q.max - q.min) / 65535, f = crudo ? Math.min(1, this.relief * 1.06 / Math.max(q.max, 1)) : 1, /* a medio tallar, el terreno se enseña con su altura: encogerlo si se pasa de lo pedido, sí; estirarlo hasta lo pedido saca picos que no existen */ H = new Float32Array(N * N);
    for (let j = 0; j < N; j++) { const y = j * (n - 1) / (N - 1), y0 = Math.min(y | 0, n - 2), fy = y - y0; for (let i = 0; i < N; i++) { const x = i * (n - 1) / (N - 1), x0 = Math.min(x | 0, n - 2), fx = x - x0, p = y0 * n + x0; const v = (u[p] * (1 - fx) + u[p + 1] * fx) * (1 - fy) + (u[p + n] * (1 - fx) + u[p + n + 1] * fx) * fy, h = q.min + v * k; H[j * N + i] = crudo && h < .02 ? -7 : h * f; } }
    const m = this.md ? suave((this.ya - this.mt) / this.md) : 1; for (let i = 0; i < H.length; i++) this.act[i] += (this.des[i] - this.act[i]) * m; if (!this.hayRelieve) this.act.fill(.5);
    this.des = H; this.hayRelieve = true; this.mt = this.ya; this.md = corto.matches ? 0 : dur; this.sucia = true; let a = 0; for (const h of H) if (h > a) a = h; this.alto = Math.max(a, 30); this.sube();
  }
  sube() { const g = this.g; if (!g || !this.hA) return; for (const [t, d] of [[this.hA, this.act], [this.hB, this.des]]) { g.bindTexture(g.TEXTURE_2D, t); g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, false); g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); g.texImage2D(g.TEXTURE_2D, 0, g.R16F, N, N, 0, g.RED, g.FLOAT, d); } }

  /** Un apunte de la obra. Devuelve cuántos segundos pide para lucirse. */
  async apunta(q) {
    const t = this.ya, P = corto.matches ? 0 : 1, anima = s => { this.telaHasta = Math.max(this.telaHasta, this.ya + s * P + .1); this.telaSucia = true; };
    switch (q.k) {
      case "mapa": this.limpia(q.lado, q.entorno, q.estacion, q.relief); return .1;
      case "erosion": this.alturas(q, .3, true); return .16;
      case "relieve": this.alturas(q, .9); return .7;
      case "aguas": this.rios = q.rios.map((r, i) => ({ ...r, l: largo(r.p), t: t + i * .12 * P })); this.lagos = q.lagos.map(p => ({ p, t })); anima(2.4); return 1.6;
      case "presa": this.presa = q.p; anima(.5); return .4;
      case "tren": this.tren = { p: q.p, l: largo(q.p), t }; anima(1.6); return 1.1;
      case "pueblos": this.pueblos = q.l.map((p, i) => ({ p, t: t + i * .06 })); anima(1.2); return .5;
      case "vias": {
        for (const i of q.menos) { const v = this.vias.get(i); if (v) { this.vias.delete(i); if (this.viejas.length < 400) this.viejas.push({ ...v, m: t }); } }
        const n = q.mas.length, r = Math.min(1.4, n * .05); q.mas.forEach((v, j) => this.vias.set(v.i, { ...v, l: largo(v.p), lapiz: q.tanteo, t: t + (n > 1 ? j / n * r : 0) * P })); anima(r + 1.1); return Math.min(1.6, .25 + r * .8);
      }
      case "casas": {
        for (const [x, z] of q.menos) this.casas = this.casas.filter(c => Math.hypot(c[0] - x, c[1] - z) > 1.2);
        const o = this.pueblos.map(k => k.p), cerca = c => { let b = 0, m = 1e9; o.forEach((k, i) => { const d = Math.hypot(c[0] - k[0], c[1] - k[1]); if (d < m) m = d, b = i; }); return b * 1e5 + m; }, L = q.mas.map(c => [cerca(c), c]).sort((a, b) => a[0] - b[0]), r = Math.min(3.2, L.length * .012) * P;
        L.forEach(([, c], j) => this.casas.push([...c, t + j / L.length * r])); this.cargaCasas(); this.vivoHasta = t + r + .7; return Math.min(2.4, .3 + r * .7);
      }
      case "campos": { const { n, d } = await puntos(q.png), c = new OffscreenCanvas(n, n), x = c.getContext("2d"), I = x.createImageData(n, n), K = PALETA[this.clima][4].map(h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16))); for (let i = 0; i < n * n; i++) { const v = d[i * 4]; if (v) { const k = K[(v - 1) % 6]; I.data[i * 4] = k[0]; I.data[i * 4 + 1] = k[1]; I.data[i * 4 + 2] = k[2]; I.data[i * 4 + 3] = v === 6 ? 120 : 225; } } x.putImageData(I, 0, 0); this.campo = { c, t: this.ya }; anima(1.8); return 1.2; }
      case "nieve": { const i = await imagen(q.png); this.imagenNieve = i; this.textura(this.nv, i, false); this.nieva = this.ya; this.vivoHasta = this.ya + 1.6; return .8; }
      case "arboles": { await this.bosque(q.png, t); return .7; }
      case "bases": this.bases = q.p.map((p, i) => ({ p, b: q.l[i]?.bando, t: t + i * .1 })); this.rotula(q.l.map(b => ({ x: b.x, z: b.z, t: b.tipo, c: BANDO[b.bando] || "#555" }))); anima(1.2); return .5;
      case "reparo": q.p.forEach((p, i) => this.aros.push({ p, t: t + i * .05 * P })); anima(q.p.length * .05 + 1.6); return Math.min(1.6, .4 + q.p.length * .05);
    }
    return 0;
  }
  async bosque(png, t) {
    const { n, d } = await puntos(png), P = [], k = this.lado / n, antes = this.verde || new Uint8Array(0), va = new Uint8Array(n * n); let s = 7; const az = () => (s = (s * 16807) % 2147483647) / 2147483647, tope = 90000; let hay = 0; for (let i = 0; i < n * n; i++) if (d[i * 4] + d[i * 4 + 1] + d[i * 4 + 2]) hay++;
    const cabe = Math.min(1, tope / Math.max(hay, 1)), viejo = antes.length === n * n && this.nArb > 0;
    for (let i = 0; i < n * n; i++) { const a = d[i * 4], b = d[i * 4 + 1], c = d[i * 4 + 2], q = az(), u = az(), v = az(); if (a + b + c && q < cabe) { va[i] = 1; const m = q / cabe * (a + b + c); P.push(((i % n) + u) * k, ((i / n | 0) + v) * k, m < a ? 0 : m < a + b ? 1 : 2, viejo && antes[i] ? -9 : t + (corto.matches ? 0 : 1.7) * v); } }
    this.verde = va; const g = this.g; this.nArb = P.length / 4; this.instancias = new Float32Array(P); g.bindBuffer(g.ARRAY_BUFFER, this.bArb); g.bufferData(g.ARRAY_BUFFER, this.instancias, g.DYNAMIC_DRAW); this.vivoHasta = this.ya + 2.4;
  }
  cargaCasas() { const g = this.g, A = new Float32Array(this.casas.length * 8); this.casas.forEach((c, i) => A.set([c[0], c[1], c[2], c[6], c[3], c[4], c[5], c[7]], i * 8)); this.nCasas = this.casas.length; g.bindBuffer(g.ARRAY_BUFFER, this.bCasa); g.bufferData(g.ARRAY_BUFFER, A, g.DYNAMIC_DRAW); this.sucia = true; }
  /** El plano terminado, tendido sobre el relieve. */
  tiende(img, ya) { this.imagenPlano = img; this.textura(this.pl, img, true); this.hayPlano = 1; this.planoDesde = ya || corto.matches ? -9 : this.ya; this.vivoHasta = this.ya + 2.2; this.sucia = true; }
  rotula(L) { if (!this.r) return; this.r.replaceChildren(...L.map(q => { const s = document.createElement("span"); s.textContent = window.MapgenLocale.tr(q.t); s.style.setProperty("--b", q.c); return s; })); this.lab = L; }

  /* ── la hoja que se tiende sobre el terreno: agua, caminos, campos y recintos ── */
  pintaTela() {
    const x = this.x, L = this.lado, k = TELA / L, t = this.ya, q = (a, d) => corto.matches ? 1 : suave((t - a) / d), min = p => p / k;
    x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, TELA, TELA); x.setTransform(k, 0, 0, -k, 0, TELA); x.lineCap = x.lineJoin = "round"; x.imageSmoothingEnabled = true;
    const traza = (p, l, f) => { x.beginPath(); x.moveTo(p[0], p[1]); for (let i = 2; i < p.length; i += 2) x.lineTo(p[i], p[i + 1]); x.setLineDash(f >= 1 ? [] : [l * f, l * 2]); x.stroke(); };
    for (const { p, t: a } of this.pueblos) { const f = q(a, .9); x.globalAlpha = .20 * f; x.fillStyle = "#c9ab86"; x.beginPath(); x.arc(p[0], p[1], p[2] * (.4 + .75 * f), 0, 7); x.fill(); }
    if (this.campo) { x.globalAlpha = q(this.campo.t, 1.6); x.drawImage(this.campo.c, 0, 0, L, L); }
    x.globalAlpha = 1; for (const r of this.rios) { const f = q(r.t, 1.6); if (f <= 0) continue; x.strokeStyle = "#4f8daa"; x.lineWidth = Math.max(r.a * 1.25, min(3.4)); traza(r.p, r.l, f); x.strokeStyle = "#74abc2"; x.lineWidth = Math.max(r.a * .8, min(2)); traza(r.p, r.l, f); }
    x.globalAlpha = 1; x.fillStyle = "#74abc2"; for (const { p, t: a } of this.lagos) { x.globalAlpha = q(a, 1.2); x.beginPath(); for (let i = 0; i < p.length; i += 2) x[i ? "lineTo" : "moveTo"](p[i], p[i + 1]); x.fill(); }
    this.viejas = this.viejas.filter(v => t - v.m < .7); for (const v of this.viejas) { x.globalAlpha = 1 - q(v.m, .7); x.strokeStyle = v.lapiz ? "#f4efe3" : VIA[v.c][2]; x.lineWidth = min(1.6); traza(v.p, v.l, 1); } x.globalAlpha = 1;
    const V = [...this.vias.values()].sort((a, b) => b.c - a.c);
    for (const borde of [1, 0]) for (const v of V) { const [w, m, c, b] = VIA[v.c], f = q(v.t, .9); if (f <= 0) continue; if (v.lapiz) { if (borde) continue; x.strokeStyle = "rgba(250,246,236,.92)"; x.lineWidth = min(v.c < 2 ? 2.4 : 1.5); traza(v.p, v.l, f); continue; } if (borde && !b) continue; x.strokeStyle = borde ? b : c; x.lineWidth = Math.max(w, min(m)) + (borde ? min(1.9) : 0); traza(v.p, v.l, f); }
    if (this.tren) { const f = q(this.tren.t, 1.5); x.strokeStyle = "#2e2c2c"; x.lineWidth = Math.max(4, min(3)); traza(this.tren.p, this.tren.l, f); if (f >= 1) { x.strokeStyle = "#e9e4d8"; x.lineWidth = min(1.4); x.beginPath(); const p = this.tren.p; x.moveTo(p[0], p[1]); for (let i = 2; i < p.length; i += 2) x.lineTo(p[i], p[i + 1]); x.setLineDash([min(5), min(5)]); x.lineCap = "butt"; x.stroke(); x.lineCap = "round"; } x.setLineDash([]); }
    if (this.presa) { x.strokeStyle = "#d9d5cb"; x.lineWidth = Math.max(9, min(5)); x.beginPath(); x.moveTo(this.presa[0], this.presa[1]); x.lineTo(this.presa[2], this.presa[3]); x.stroke(); }
    for (const b of this.bases) { const f = q(b.t, .8); if (f <= 0) continue; x.beginPath(); b.p.forEach(([a, c], i) => x[i ? "lineTo" : "moveTo"](a, c)); x.closePath(); x.globalAlpha = .26 * f; x.fillStyle = BANDO[b.b] || "#555"; x.fill(); x.globalAlpha = f; x.setLineDash([]); x.strokeStyle = "#f6f1e6"; x.lineWidth = min(4); x.stroke(); x.strokeStyle = BANDO[b.b] || "#555"; x.lineWidth = min(2.2); x.stroke(); }
    this.aros = this.aros.filter(a => t - a.t < 1.5); for (const { p, t: a } of this.aros) { const f = (t - a) / 1.5; if (f <= 0) continue; x.globalAlpha = 1 - f; x.strokeStyle = "#d81f7a"; x.lineWidth = min(4); x.beginPath(); x.arc(p[0], p[1], min(5) + min(34) * suave(f), 0, 7); x.stroke(); } x.globalAlpha = 1;
    this.textura(this.te, this.tela, true, true);
  }
  textura(t, img, voltea, mezcla) { const g = this.g; if (!g) return; g.bindTexture(g.TEXTURE_2D, t); g.pixelStorei(g.UNPACK_FLIP_Y_WEBGL, voltea); g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, !!mezcla); g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, img); g.generateMipmap(g.TEXTURE_2D); this.sucia = true; }

  /* ── WebGL ── */
  monta() {
    const g = this.g, prog = (v, f) => { const p = g.createProgram(); for (const [t, s] of [[g.VERTEX_SHADER, v], [g.FRAGMENT_SHADER, f]]) { const h = g.createShader(t); g.shaderSource(h, s); g.compileShader(h); if (!g.getShaderParameter(h, g.COMPILE_STATUS)) throw Error(g.getShaderInfoLog(h)); g.attachShader(p, h); } g.linkProgram(p); if (!g.getProgramParameter(p, g.LINK_STATUS)) throw Error(g.getProgramInfoLog(p)); const u = {}; for (let i = 0; i < g.getProgramParameter(p, g.ACTIVE_UNIFORMS); i++) { const n = g.getActiveUniform(p, i).name; u[n.replace("[0]", "")] = g.getUniformLocation(p, n); } return { p, u, a: n => g.getAttribLocation(p, n) }; };
    this.pt = prog(TERRENO_V, TERRENO_F); this.pc = prog(CASA_V, LISO_F); this.pa = prog(ARBOL_V, ARBOL_F);
    const tex = (f, px) => { const t = g.createTexture(); g.bindTexture(g.TEXTURE_2D, t); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, f); g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.LINEAR); if (px) g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, 1, 1, 0, g.RGBA, g.UNSIGNED_BYTE, new Uint8Array(4)); return t; }, an = g.getExtension("EXT_texture_filter_anisotropic");
    this.hA = tex(g.LINEAR); this.hB = tex(g.LINEAR); [this.te, this.pl, this.nv] = [0, 0, 0].map(() => { const t = tex(g.LINEAR_MIPMAP_LINEAR, true); g.generateMipmap(g.TEXTURE_2D); if (an) g.texParameterf(g.TEXTURE_2D, an.TEXTURE_MAX_ANISOTROPY_EXT, 8); return t; });
    // terreno
    const P = new Float32Array(N * N * 3), I = new Uint32Array((N - 1) * (N - 1) * 6); let k = 0; for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { P[k++] = i / (N - 1); P[k++] = j / (N - 1); P[k++] = 0; } k = 0; for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) { const a = j * N + i; I[k++] = a; I[k++] = a + 1; I[k++] = a + N; I[k++] = a + 1; I[k++] = a + N + 1; I[k++] = a + N; }
    const B = [], lado = (x0, y0, x1, y1) => { for (let i = 0; i < N - 1; i++) { const f = i / (N - 1), h = (i + 1) / (N - 1), a = [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f], b = [x0 + (x1 - x0) * h, y0 + (y1 - y0) * h]; B.push(...a, 0, ...a, 1, ...b, 0, ...b, 0, ...a, 1, ...b, 1); } }; lado(0, 0, 1, 0); lado(1, 0, 1, 1); lado(1, 1, 0, 1); lado(0, 1, 0, 0);
    const buf = d => { const b = g.createBuffer(); g.bindBuffer(g.ARRAY_BUFFER, b); if (d) g.bufferData(g.ARRAY_BUFFER, d, g.STATIC_DRAW); return b; }, vao = f => { const v = g.createVertexArray(); g.bindVertexArray(v); f(); g.bindVertexArray(null); return v; }, at = (p, n, m, paso, des, div) => { const l = p.a(n); g.enableVertexAttribArray(l); g.vertexAttribPointer(l, m, g.FLOAT, false, paso, des); if (div) g.vertexAttribDivisor(l, 1); };
    this.vT = vao(() => { buf(P); at(this.pt, "p", 3, 0, 0); g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, g.createBuffer()); g.bufferData(g.ELEMENT_ARRAY_BUFFER, I, g.STATIC_DRAW); }); this.nT = I.length; this.vB = vao(() => { buf(new Float32Array(B)); at(this.pt, "p", 3, 0, 0); }); this.nB = B.length / 3;
    // casa: cuatro paredes y un tejado a dos aguas
    const C = [], h = .62, tri = (a, b, c, n, t) => { for (const p of [a, b, c]) C.push(...p, t, ...n); }, cua = (a, b, c, d, n, t) => { tri(a, b, c, n, t); tri(a, c, d, n, t); }; cua([-1, 0, -1], [1, 0, -1], [1, h, -1], [-1, h, -1], [0, 0, -1], 0); cua([-1, 0, 1], [1, 0, 1], [1, h, 1], [-1, h, 1], [0, 0, 1], 0); for (const s of [-1, 1]) { cua([s, 0, -1], [s, 0, 1], [s, h, 1], [s, h, -1], [s, 0, 0], 0); tri([s, h, -1], [s, h, 1], [s, 1, 0], [s, 0, 0], 0); cua([-1.05, h - .02, s * 1.08], [1.05, h - .02, s * 1.08], [1.05, 1, 0], [-1.05, 1, 0], [0, .8, s * .6], 1); }
    this.bCasa = buf(); this.nC = C.length / 7; this.vC = vao(() => { buf(new Float32Array(C)); at(this.pc, "v", 4, 28, 0); at(this.pc, "nr", 3, 28, 16); g.bindBuffer(g.ARRAY_BUFFER, this.bCasa); at(this.pc, "a", 4, 32, 0, 1); at(this.pc, "b", 4, 32, 16, 1); });
    this.bArb = buf(); this.vA = vao(() => { g.bindBuffer(g.ARRAY_BUFFER, this.bArb); at(this.pa, "a", 4, 0, 0); }); this.sube(); if (this.casas.length) this.cargaCasas(); this.telaSucia = true;
  }
  matriz() {
    const { yaw, pitch, d, x, z } = this.cam, a = this.c.clientWidth / Math.max(this.c.clientHeight, 1), f = 1 / Math.tan(.26), n = .02, l = 12, P = new Float32Array([f / a, 0, 0, 0, 0, f, 0, 0, 0, 0, (l + n) / (n - l), -1, 0, 0, 2 * l * n / (n - l), 0]);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), e = [x + d * sy * cp, d * sp + .03, z + d * cy * cp], F = [-sy * cp, -sp, -cy * cp]; P[8] = this.desv[0]; P[9] = -this.desv[1]; const R = [cy, 0, -sy], U = [R[1] * F[2] - R[2] * F[1], R[2] * F[0] - R[0] * F[2], R[0] * F[1] - R[1] * F[0]];
    const V = new Float32Array([R[0], U[0], -F[0], 0, R[1], U[1], -F[1], 0, R[2], U[2], -F[2], 0, -(R[0] * e[0] + R[1] * e[1] + R[2] * e[2]), -(U[0] * e[0] + U[1] * e[1] + U[2] * e[2]), F[0] * e[0] + F[1] * e[1] + F[2] * e[2], 1]); return por(P, V);
  }
  cuadro() {
    const g = this.g, t = this.ya, c = this.c, dt = Math.min(.1, t - (this.ut || t)), giro = this.gira && !corto.matches && t > this.toca + 5 && !this.meta, morf = this.md && t < this.mt + this.md + .1;
    if (this.telaSucia || t < this.telaHasta) { if (t - (this.uTela || -1) > .045 || t >= this.telaHasta) { this.pintaTela(); this.uTela = t; if (t >= this.telaHasta) this.telaSucia = false; } }
    if (!(this.sucia || morf || giro || this.meta || t < (this.vivoHasta || 0) || t < this.telaHasta)) return; if (giro && !this.sucia && t - this.ut < .03) return; this.ut = t; this.sucia = false;
    if (giro) this.cam.yaw += dt * .055; for (const i of [0, 1]) { const q = this.tapa[i] - this.desv[i]; if (Math.abs(q) > .001) { this.desv[i] += corto.matches ? q : q * Math.min(1, Math.max(dt, .016) * 7); this.sucia = true; } } if (this.meta) { const m = this.meta, f = m.d ? suave((t - m.t) / m.d) : 1; for (const k in m.b) this.cam[k] = m.a[k] + (m.b[k] - m.a[k]) * f; if (f >= 1) this.meta = null; else this.sucia = true; }
    const r = Math.min(devicePixelRatio || 1, 2), w = Math.round(c.clientWidth * r), h = Math.round(c.clientHeight * r); if (c.width !== w || c.height !== h) c.width = w, c.height = h;
    g.viewport(0, 0, w, h); g.clearColor(0, 0, 0, 0); g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT); if (!this.hayRelieve) return; g.enable(g.DEPTH_TEST); const vp = this.vp = this.matriz(), K = PALETA[this.clima], mez = this.md ? suave((t - this.mt) / this.md) : 1;
    const comun = p => { g.useProgram(p.p); const u = p.u, s = (n, v) => u[n] && g.uniform1f(u[n], v); s("mez", mez); s("ex", this.ex); s("lado", this.lado); s("ahora", t); g.uniformMatrix4fv(u.vp, false, vp); [["hA", this.hA], ["hB", this.hB]].forEach(([n, x], i) => { g.activeTexture(g.TEXTURE0 + i); g.bindTexture(g.TEXTURE_2D, x); u[n] && g.uniform1i(u[n], i); }); return s; };
    const s = comun(this.pt), u = this.pt.u; [["tela", this.te], ["plano", this.pl], ["nieve", this.nv]].forEach(([n, x], i) => { g.activeTexture(g.TEXTURE2 + i); g.bindTexture(g.TEXTURE_2D, x); g.uniform1i(u[n], 2 + i); }); g.activeTexture(g.TEXTURE0); [0, 1, 2, 3].forEach(i => g.uniform3fv(u["c" + i], K[i]));
    const verP = this.hayPlano * (this.planoDesde < 0 ? 1 : suave((t - this.planoDesde) / 2)); s("fondo", -.045); s("alto", this.alto); s("verPlano", verP); s("verNieve", this.nieva ? suave((t - this.nieva) / 1.5) : 0); s("paso", this.alto < 120 ? 10 : this.alto < 420 ? 20 : 40);
    s("canto", 0); g.bindVertexArray(this.vT); g.drawElements(g.TRIANGLES, this.nT, g.UNSIGNED_INT, 0); s("canto", 1); g.bindVertexArray(this.vB); g.drawArrays(g.TRIANGLES, 0, this.nB);
    if (this.nCasas) { const e = comun(this.pc); e("gordo", 1 + 1.3 * suave((this.cam.d - .5) / 1.6) * this.lado / 4096); g.uniform3fv(this.pc.u.tj, (TEJADO[this.clima] || TEJADO.templado).flat()); g.bindVertexArray(this.vC); g.drawArraysInstanced(g.TRIANGLES, 0, this.nC, this.nCasas); }
    if (this.nArb) { const e = comun(this.pa); e("talla", h * 9.5 / this.lado / Math.tan(.26) * .5 * (1 + .5 * suave((this.cam.d - .5) / 1.6))); g.uniform3fv(this.pa.u.cp, COPA[this.estacion].flat()); g.bindVertexArray(this.vA); g.drawArrays(g.POINTS, 0, this.nArb); }
    g.bindVertexArray(null); if (this.r) this.ponRotulos(vp); if (this.alVer) this.alVer(this.cam);
  }
  altura(x, z) { const i = Math.max(0, Math.min(N - 1, Math.round(x / this.lado * (N - 1)))), j = Math.max(0, Math.min(N - 1, Math.round(z / this.lado * (N - 1)))); return this.des[j * N + i]; }
  /** Por qué lados del mapa se ve el mar, según el relieve que hay ya dibujado. */
  mares() { const L = { norte: i => (N - 1) * N + i, sur: i => i, este: i => i * N + N - 1, oeste: i => i * N }, o = []; for (const k in L) { let n = 0; for (let i = 0; i < N; i++) n += this.des[L[k](i)] < -1; if (n > N * .3) o.push(k); } return o; }
  ponRotulos(m) { const w = this.c.clientWidth, h = this.c.clientHeight, S = this.r.children, P = []; this.lab.forEach((q, i) => { const x = q.x / this.lado - .5, y = Math.max(this.altura(q.x, q.z), 0) * this.ex / this.lado + .035, z = .5 - q.z / this.lado, k = m[3] * x + m[7] * y + m[11] * z + m[15], a = (m[0] * x + m[4] * y + m[8] * z + m[12]) / k, b = (m[1] * x + m[5] * y + m[9] * z + m[13]) / k; let X = (a * .5 + .5) * w, Y = (.5 - b * .5) * h; const o = P.some(p => Math.abs(p[0] - X) < 46 && Math.abs(p[1] - Y) < 22); S[i].style.transform = `translate(-50%,-100%) translate(${X.toFixed(1)}px,${Y.toFixed(1)}px)`; S[i].style.visibility = k > 0 && !o ? "visible" : "hidden"; if (!o) P.push([X, Y]); }); }

  /* ── cámara ── */
  va(b, d = .9) { const a = { ...this.cam }; if (this.meta) b = { ...this.meta.b, ...b }; if ("yaw" in b) { let q = (b.yaw - a.yaw) % (2 * Math.PI); q = q > Math.PI ? q - 2 * Math.PI : q < -Math.PI ? q + 2 * Math.PI : q; b = { ...b, yaw: a.yaw + q }; } this.meta = { a, b, t: this.ya, d: corto.matches ? 0 : d }; this.sucia = true; }
  /** Qué parte del cuadro tapan los paneles, a la derecha y abajo, de 0 a 1: la maqueta se centra en lo que queda libre. */
  aparta(x, y) { if (Math.abs(x - this.tapa[0]) + Math.abs(y - this.tapa[1]) < .012) return; this.tapa = [x, y]; this.sucia = true; this.ajusta(.6); }
  ajusta(d) { if (this.mia) this.va({ d: this.lejos((this.meta?.b.pitch ?? this.cam.pitch) > 1.5) }, d); }
  lejos(cenital) { const h = Math.max(this.c.clientHeight, 1) / Math.max(this.c.clientWidth, 1) / (1 - this.tapa[0]), v = 1 / (1 - this.tapa[1]); return Math.min(5, cenital ? 1.98 * Math.max(v, h) : Math.max(1.95 * v, 2.65 * h)); }
  encuadra(cenital, d) { this.mia = true; this.va({ ...(cenital ? { yaw: 0, pitch: 1.5706 } : { yaw: -.42, pitch: .62 }), d: this.lejos(cenital), x: 0, z: 0 }, d); }
  mandos() {
    const c = this.c, D = new Map(); let pin = 0; const lim = () => { const k = this.cam; k.pitch = Math.min(1.5706, Math.max(.1, k.pitch)); k.d = Math.min(5, Math.max(.16, k.d)); k.x = Math.min(.6, Math.max(-.6, k.x)); k.z = Math.min(.6, Math.max(-.6, k.z)); this.toca = this.ya; this.meta = null; this.mia = false; this.sucia = true; };
    const mueve = (x, y) => { const k = this.cam, e = k.d * .52 / c.clientHeight, s = Math.sin(k.yaw), q = Math.cos(k.yaw), v = y / Math.max(Math.sin(k.pitch), .35); k.x -= (x * q + v * s) * e; k.z -= (-x * s + v * q) * e; };
    c.addEventListener("contextmenu", e => e.preventDefault());
    c.addEventListener("pointerdown", e => { c.setPointerCapture(e.pointerId); D.set(e.pointerId, [e.clientX, e.clientY]); pin = 0; c.classList.add("mueve"); });
    c.addEventListener("pointermove", e => { const p = D.get(e.pointerId); if (!p) return; const x = e.clientX - p[0], y = e.clientY - p[1]; D.set(e.pointerId, [e.clientX, e.clientY]); if (D.size === 2) { const [a, b] = [...D.values()], l = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pin) this.cam.d *= pin / l; pin = l; mueve(x / 2, y / 2); } else if (e.shiftKey || e.buttons & 6) mueve(x, y); else { this.cam.yaw -= x * .006; this.cam.pitch += y * .005; } lim(); });
    const fin = e => { D.delete(e.pointerId); if (!D.size) c.classList.remove("mueve"); }; c.addEventListener("pointerup", fin); c.addEventListener("pointercancel", fin);
    c.addEventListener("wheel", e => { e.preventDefault(); const r = c.getBoundingClientRect(), f = Math.exp(e.deltaY * .0011), a = 1 - Math.max(.16, this.cam.d * f) / this.cam.d; mueve(-(e.clientX - r.left - r.width / 2) * a, -(e.clientY - r.top - r.height / 2) * a); this.cam.d *= f; lim(); }, { passive: false });
    c.addEventListener("dblclick", () => this.encuadra(this.cam.pitch > 1.5));
    c.addEventListener("keydown", e => { const k = this.cam, t = { ArrowLeft: () => k.yaw -= .12, ArrowRight: () => k.yaw += .12, ArrowUp: () => k.pitch += .08, ArrowDown: () => k.pitch -= .08, "+": () => k.d *= .85, "-": () => k.d *= 1.18 }[e.key]; if (t) { e.preventDefault(); t(); lim(); } });
  }
}
