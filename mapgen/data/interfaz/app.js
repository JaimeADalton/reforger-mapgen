import { Maqueta, BANDO } from "/maqueta.js";
const language = window.MapgenLocale, { tr, translate, message } = language;
const isEnglish = () => language.lang === "en";
const fileFolder = j => j.salida || D.salida;
const localName = value => may(tr(value));
const $ = i => document.getElementById(i), LLAVE = document.querySelector("meta[name=llave]").content;
const H = t => String(t ?? "").replace(/[&<>"']/g, c => "&#" + c.charCodeAt() + ";"), may = t => t ? t[0].toUpperCase() + t.slice(1) : "", N = (n, d) => Number(n ?? 0).toLocaleString(language.locale, { maximumFractionDigits: d ?? 0 });
const bonito = n => n.replaceAll("_", " ").replace(/(\p{Ll})(?=\p{Lu})/gu, "$1 ").replace(/(\p{Lu})(?=\p{Lu}\p{Ll})/gu, "$1 ").replace(/ (De|Del|La|Y|Un|Al)(?= )/g, t => t.toLowerCase());
const espera = ms => new Promise(s => setTimeout(s, ms)), entre = (v, a, b) => Math.min(b, Math.max(a, v)), llano = t => String(t ?? "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
const dura = s => s < 60 ? s + " s" : Math.floor(s / 60) + " min " + String(s % 60).padStart(2, "0") + " s";
async function pide(u, d) { let r; try { r = await fetch(u, d === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json", "X-Llave": LLAVE }, body: JSON.stringify(d) }); } catch { throw Error(tr("El programa no responde. ¿Se ha cerrado su ventana?")); } if (!r.ok) throw Error(message((await r.json().catch(() => ({}))).error) || tr("No se pudo")); return r; }
const llama = async (u, d) => (await pide(u, d)).json();
let tAviso; const di = (t, bien) => { $("aviso").textContent = t || ""; $("aviso").classList.toggle("bien", !!bien); clearTimeout(tAviso); if (t) tAviso = setTimeout(() => di(""), 9000); };

/* Display strings are rebuilt on a language change. Never translate option keys. */
function controls() {
  const CARACTER = { auto: [tr("Que lo decida la semilla"), tr("Siete de cada diez veces sale una comarca corriente; las otras tres, un extremo.")], equilibrada: [tr("Equilibrada"), tr("Un poco de todo: un pueblo principal, varios menores y campo.")], ciudad: [tr("Ciudad"), tr("Una ciudad domina la comarca y el resto se queda pequeño.")], villas: [tr("Villas"), tr("Varios pueblos compactos de tamaño parecido y pocas casas sueltas.")], frondosa: [tr("Frondosa"), tr("Bosque hasta la puerta de casa y pueblos con mucho arbolado.")], "caseríos": [tr("Caseríos"), tr("Casas y granjas repartidas por todo el campo, con pueblos pequeños.")], huerta: [tr("Huerta"), tr("Mosaico de huertos y cultivos alrededor de los pueblos.")], obrera: [tr("Obrera"), tr("Barrios de trabajadores, talleres e industria.")], solitaria: [tr("Solitaria"), tr("Casi nadie: una aldea, pocos caminos y mucho paisaje.")], silenciosa: [tr("Silenciosa"), tr("Aldeas pequeñas y separadas, bosque y casi ningún militar.")], aldeas: [tr("Aldeas"), tr("Muchos pueblos muy pequeños, sin ninguno que mande.")], "densísima": [tr("Densísima"), tr("Una ciudad apretada, de bloques y calles cerradas.")], frente: [tr("Frente"), tr("Zona de guerra: ruinas, posiciones y mucha presencia militar.")] };
  const SI = { auto: tr("A veces"), si: tr("Sí"), no: tr("No") }, cuantas = n => ({ auto: tr("Las que toquen"), ...Object.fromEntries(Array.from({ length: n + 1 }, (_, i) => [String(i), String(i)])) });
  const contados = (a, b, t) => ({ ...(t ? { auto: t } : {}), ...Object.fromEntries(Array.from({ length: b - a + 1 }, (_, i) => [String(a + i), String(a + i)])) });
  const op = (k, t, o, mas) => ({ k, t, o, ...mas }), num = (k, t, min, max, mas) => ({ k, t, min, max, ...mas }), vez = (k, t, max = 3, mas) => num(k, t, 0, max, { paso: .1, factor: 1, ...mas });
  const TEMAS = [
    { id: "paisaje", t: tr("Paisaje"), c: "--sello", l: [] },
    { id: "relieve", t: tr("Relieve"), c: "--relieve", l: [
      op("silueta", tr("Forma del relieve"), { auto: tr("La del paisaje"), colinas: tr("Colinas"), llanura: tr("Llanura"), valle: tr("Un gran valle"), "dos valles": tr("Dos valles"), cerros: tr("Cerros sueltos"), piedemonte: tr("Al pie de la sierra"), mesas: tr("Mesas y escalones") }),
      num("relief", tr("Desnivel"), 20, 1200, { log: 1, u: "m", paso: 5 }), op("valles", tr("Valles mayores"), contados(1, 5, tr("Los del paisaje"))), op("montanas", tr("Montañas"), contados(1, 8, tr("Las del paisaje"))),
      op("acantilados", tr("Acantilados y cortados"), { auto: tr("Los que toquen"), no: tr("Ninguno"), pocos: tr("Pocos"), bastantes: tr("Bastantes"), muchos: tr("Muchos") }), num("crags", tr("Peñascos"), 0, 6, { u: tr("por km²"), d: 1, paso: .1 }),
      op("nieve", tr("Nieve"), { auto: tr("La que toque"), ninguna: tr("Ninguna"), poca: tr("Poca"), media: tr("Media"), mucha: tr("Mucha") })] },
    { id: "agua", t: tr("Agua"), c: "--agua", l: [
      op("sea_side", tr("Mar"), { n: tr("Norte"), o: tr("Oeste"), interior: tr("Sin mar"), e: tr("Este"), s: tr("Sur"), auto: tr("Donde toque"), isla: tr("Todo alrededor") }, { rosa: 1 }),
      vez("playas", tr("Anchura de las playas")), num("river", tr("Caudal del río"), .5, 5, { log: 1, d: 2, paso: .05, u: "×" }),
      op("rios", tr("Ríos"), contados(0, 8, tr("Los que toquen"))), op("encuentro", tr("Encuentro de ríos y valles"), { auto: tr("A su aire"), juntos: tr("Convergen en uno"), sueltos: tr("Cada uno por su lado") }), op("brazos", tr("Bifurcaciones"), contados(0, 5, tr("Las que toquen"))),
      op("lagos", tr("Lagos"), { auto: tr("Donde toque"), ...contados(1, 8), no: tr("Ninguno"), si: tr("Con lagos") }), op("presa", tr("Embalse con presa"), { auto: tr("A veces"), si: tr("Si hay un valle apto"), no: tr("No") })] },
    { id: "pueblos", t: tr("Pueblos"), c: "--pueblos", l: [
      num("nuclei_km2", tr("Pueblos"), .1, 3, { log: 1, d: 2, paso: .01, km2: 1, u: "" }), num("biggest", tr("Pueblo mayor"), 10, 1500, { log: 1, u: tr("casas"), paso: 1 }),
      num("rank_exp", tr("Reparto"), .2, 1.6, { d: 2, paso: .05, lados: [tr("Todos parecidos"), tr("Uno manda")] }),
      op("trazado", tr("Trazado de las calles"), { auto: tr("Según el sitio"), calle: tr("Calle mayor"), malla: tr("Cuadrícula"), "apiñado": tr("Apiñado"), escalonado: tr("Escalonado"), canal: tr("Junto al canal"), recintos: tr("Con recintos"), aldea: tr("Aldea"), disperso: tr("Disperso") }),
      num("separacion", tr("Distancia entre casas"), .4, 1.8, { paso: .05, factor: 1, lados: [tr("Apretadas"), tr("Holgadas")] }), vez("plazas", tr("Plazas, parques y mercados")), vez("arbolado", tr("Árboles entre las casas")),
      num("scattered", tr("Casas de campo"), 0, 30, { km2: 1, d: 1, paso: .1, raiz: 1, u: "" }), num("ways", tr("Carreteras y caminos"), 2, 16, { km2: 1, log: 1, d: 1, paso: .1, u: "km" }),
      op("limpiar_tableros", tr("Puentes de hormigón"), { auto: tr("Suelo original"), true: tr("Despejar la calzada") }, { manual: 1 })] },
    { id: "campo", t: tr("Campo"), c: "--verde", l: [
      num("forest", tr("Bosque"), 0, .85, { cien: 1, u: "%", d: 2, paso: .01 }), num("crops", tr("Cultivos"), 0, .7, { cien: 1, u: "%", d: 2, paso: .01 }), num("plots", tr("Huertas junto a los pueblos"), 0, 4, { d: 1, paso: .1, u: "×" }),
      op("lindes", tr("Cierre de las fincas"), { auto: tr("Según la región"), muro: tr("Muro"), seto: tr("Seto"), arboles: tr("Hileras de árboles"), mixto: tr("Muro y seto"), nada: tr("Abiertas") }),
      vez("granjas", tr("Granjas")), vez("cabanas", tr("Cabañas")), vez("ruinas", tr("Ruinas"), 4), vez("ermitas", tr("Ermitas"), 4), vez("miradores", tr("Miradores"), 4), vez("canteras", tr("Canteras y aserraderos"), 4)] },
    { id: "obras", t: tr("Obras"), c: "--obras", l: [
      op("industria", tr("Zona industrial"), SI), op("puertos", tr("Puertos civiles"), { auto: tr("Donde haya costa"), industrial: tr("Industrial"), escalonado: tr("Escalonado"), deportivo: tr("Deportivo"), ambos: tr("Industrial y deportivo"), no: tr("No") }),
      op("mercancias", tr("Ferrocarril"), { auto: tr("A veces"), si: tr("Con estación de mercancías"), no: tr("Sin estación") }), op("electricidad", tr("Subestación eléctrica"), { auto: tr("A veces"), "pequeña": tr("Pequeña"), mediana: tr("Mediana"), grande: tr("Grande"), no: tr("No") }),
      op("castillo", tr("Castillo en ruinas"), { auto: tr("A veces"), si: tr("Si hay un alto apto"), no: tr("No") })] },
    { id: "militar", t: tr("Militar"), c: "--militar", l: [
      op("bando", tr("Bando"), { "": tr("El que toque"), US: tr("Estados Unidos"), URSS: tr("Unión Soviética"), FIA: "FIA" }), num("militar", tr("Presencia militar"), 0, 2, { d: 2, paso: .05, u: "×" }), num("guerra", tr("Daños de guerra"), 0, 1, { cien: 1, u: "%", d: 2, paso: .05, guerra: 1 }),
      op("fob", tr("Bases FOB"), cuantas(3)), op("cop", tr("Bases COP"), cuantas(5)), op("op", tr("Puestos de observación"), cuantas(6)), op("atalayas", tr("Observatorios en cota"), cuantas(4)), op("controles", tr("Puestos de control"), cuantas(5)), op("campamentos", tr("Campamentos"), cuantas(5)),
      op("aeropuerto", tr("Aeropuerto militar"), { auto: tr("A veces"), pista: tr("Pista de avanzada"), "aeródromo": tr("Aeródromo"), base: tr("Base aérea"), no: tr("No") }), op("puerto_naval", tr("Puerto militar"), { auto: tr("A veces"), apostadero: tr("De lanchas"), base: tr("Base naval"), no: tr("No") }), op("isla_fortificada", tr("Isla fortificada"), { auto: tr("A veces"), si: tr("Si hay sitio en el mar"), no: tr("No") })] },
    { id: "ambiente", t: tr("Ambiente"), c: "--ambiente", l: [
      op("estacion", tr("Estación"), { auto: tr("La que toque"), primavera: tr("Primavera"), verano: tr("Verano"), "otoño": tr("Otoño"), invierno: tr("Invierno") }), op("hora", tr("Hora del día"), { auto: tr("La que toque"), amanecer: tr("Amanecer"), "mañana": tr("Mañana"), "mediodía": tr("Mediodía"), tarde: tr("Tarde"), ocaso: tr("Ocaso"), noche: tr("Noche") })] },
  ];
  const TODOS = Object.fromEntries(TEMAS.flatMap(t => t.l.map(m => [m.k, { ...m, tema: t }]))), SUELTO = { detail: tr("Objetos menudos"), caracter: tr("Carácter") };
  const IDEAS = [
    [tr("Frente en la nieve"), tr("Pueblos en ruinas entre pinos y ventisqueros"), { entorno: "artico", variante: "taiga nevada" }, { caracter: "frente", nieve: "mucha", guerra: .9 }],
    [tr("Puerto y acería"), tr("Muelles, grúas, tren y barrios obreros"), { entorno: "urbano", variante: "ciudad portuaria" }, { caracter: "obrera", puertos: "ambos", industria: "si", mercancias: "si", electricidad: "grande" }],
    [tr("Islas sin nadie"), tr("Un archipiélago casi vacío, con playas anchas"), { entorno: "costero", variante: "archipiélago" }, { caracter: "solitaria", playas: 2 }],
    [tr("Pueblos blancos"), tr("Villas apiñadas, ermitas y muros de piedra"), { entorno: "mediterraneo", variante: "colinas interiores" }, { caracter: "villas", "trazado": "apiñado", separacion: .7, ermitas: 3, lindes: "muro" }],
    [tr("Sierra de guerrilla"), tr("Campamentos y puestos de la FIA sobre dos valles"), { entorno: "montana", variante: "dos valles y un puerto" }, { caracter: "silenciosa", bando: "FIA", militar: 1.2, campamentos: "5", op: "5", ruinas: 2.5 }],
    [tr("Bocage de granjas"), tr("Setos, fincas pequeñas y caseríos"), { entorno: "templado", variante: "bocage costero" }, { caracter: "caseríos", lindes: "seto", granjas: 2.5 }],
    [tr("Base aérea en la sabana"), tr("Una pista larga y bases alrededor"), { entorno: "sabana", variante: "llanura de acacias" }, { aeropuerto: "base", militar: 1.4, fob: "2" }],
    [tr("Capital del valle"), tr("Una ciudad de bloques junto al río"), { entorno: "urbano", variante: "ciudad del río" }, { caracter: "densísima", river: 3.2, plazas: 2 }],
    [tr("Oasis entre mesas"), tr("Palmerales y adobe al pie de los escarpes"), { entorno: "arido", variante: "oasis" }, { silueta: "mesas", relief: 220, arbolado: 2 }],
    [tr("Tierra de lagos"), tr("Cinco lagos entre montañas y un río que se parte"), { entorno: "templado", variante: "media montaña" }, { lagos: "5", montanas: "4", rios: "5", brazos: "2" }],
    [tr("Costa brava"), tr("Acantilados cortados a pico y calas escondidas"), { entorno: "mediterraneo", variante: "calas" }, { acantilados: "muchos", montanas: "2", crags: 3 }],
    [tr("Tres valles"), tr("Los ríos de tres valles se juntan en uno solo"), { entorno: "montana", variante: "gran valle" }, { valles: "3", rios: "6", encuentro: "juntos" }],
    [tr("Castillos y embalse"), tr("Montaña alpina, agua retenida y ruinas en los altos"), { entorno: "montana", variante: "alpino" }, { castillo: "si", presa: "si", lagos: "si", ruinas: 3 }],
  ];
  const FORMA = { colinas: tr("de colinas"), valle: tr("de un gran valle"), "dos valles": tr("de dos valles"), llanura: tr("llano"), cerros: tr("de cerros sueltos"), piedemonte: tr("al pie de la sierra"), mesas: tr("de mesas"), suave: tr("de lomas suaves"), delta: tr("de delta"), fiordo: tr("de fiordo") }, MAR = { n: tr("mar al norte"), s: tr("mar al sur"), e: tr("mar al este"), o: tr("mar al oeste"), isla: tr("mar todo alrededor"), "": tr("sin mar") };
  const PASOS = [[tr("Relieve"), "--relieve"], [tr("Agua"), "--agua"], [tr("Caminos"), "--pueblos"], [tr("Pueblos"), "--pueblos"], [tr("Campo"), "--verde"], [tr("Repaso"), "--sello"], [tr("Guardado"), "--obras"]], TRAS = { terreno: 2, red: 3, pueblos: 4, campo: 5, escribe: 6 }, BASES = { FOB: [tr("una FOB"), tr("FOB")], COP: [tr("un COP"), tr("COP")], OP: [tr("un puesto de observación"), tr("puestos de observación")], control: [tr("un control"), tr("controles")], campamento: [tr("un campamento"), tr("campamentos")], industria: [tr("la zona industrial"), tr("zonas industriales")], "subestación": [tr("la subestación"), tr("subestaciones")], aeropuerto: [tr("el aeropuerto"), tr("aeropuertos")], puerto: [tr("el puerto militar"), tr("puertos militares")], "puerto industrial": [tr("el puerto industrial"), tr("puertos industriales")], "puerto deportivo": [tr("el puerto deportivo"), tr("puertos deportivos")], isla: [tr("la isla fortificada"), tr("islas fortificadas")], cuartel: [tr("el cuartel"), tr("cuarteles")], "mercancías": [tr("la estación de mercancías"), tr("estaciones de mercancías")] };
  const sigueAjustando = `<div class="fila"><button type="button" data-hace="boceto">${tr("Seguir ajustando otro mapa")}</button></div>`;
  return { CARACTER, TEMAS, TODOS, SUELTO, IDEAS, FORMA, MAR, PASOS, TRAS, BASES, sigueAjustando };
}
let { CARACTER, TEMAS, TODOS, SUELTO, IDEAS, FORMA, MAR, PASOS, TRAS, BASES, sigueAjustando } = controls();

/* ── el estado: lo que se pide y nada más. Deshacer es volver a una foto anterior ── */
let D, S = { entorno: "", variante: "", semilla: 1, tamano: 4096, solo_base: false, con_malla: true, nombre: "", f: {} }, V = null, tema = "paisaje", fotos = [], foto = -1;
const copia = x => JSON.parse(JSON.stringify(x)), azarSemilla = () => Math.floor(Math.random() * 1e5) + 1, dado = L => L[Math.floor(Math.random() * L.length)];
const errores = new Map();
const puestos = ["fob", "cop", "op", "controles", "campamentos", "atalayas", "aeropuerto", "puerto_naval", "isla_fortificada"];
const sinPuestos = (f, avisar = true) => {
  if (f.militar !== 0) return;
  const quitar = puestos.filter(k => k in f && !["auto","no","0"].includes(String(f[k])));
  quitar.forEach(k => delete f[k]);
  if (quitar.length && avisar) di(tr("Presencia militar nula. Se retiraron las instalaciones incompatibles."));
};
function marca(t, mensaje) {
  t.setCustomValidity(mensaje);
  t.setAttribute("aria-invalid", String(!!mensaje));
  if (mensaje) errores.set(t.id, { tema, mensaje, texto: t.value });
  else errores.delete(t.id);
  const nota = t.closest("fieldset")?.querySelector(".porque") || (t.id === "semilla" && $("errorSemilla"));
  if (nota) { nota.hidden = !mensaje; nota.textContent = mensaje; nota.classList.toggle("invalido", !!mensaje); }
  if (mensaje) di(mensaje);
}
function conservaErrores() {
  for (const [id, err] of errores) {
    const campo = $(id);
    if (!campo) continue;
    if (campo !== document.activeElement) campo.value = err.texto;
    campo.setCustomValidity(err.mensaje);
    campo.setAttribute("aria-invalid", "true");
    const nota = campo.closest("fieldset")?.querySelector(".porque") || (id === "semilla" && $("errorSemilla"));
    if (nota) { nota.hidden = false; nota.textContent = err.mensaje; nota.classList.add("invalido"); }
  }
}
function enfocaError() {
  if (!errores.size) return false;
  const [id, err] = errores.entries().next().value;
  if (id === "semilla") {
    $("pedir").classList.add("abierto");
    $("despliega").setAttribute("aria-expanded", "true");
    pintaPedir();
  } else {
    tema = err.tema; pintaTemas(); pintaPanel();
  }
  conservaErrores();
  const t = $(id);
  if (t) { t.focus(); t.scrollIntoView({block:"center"}); t.reportValidity(); }
  di(err.mensaje);
  return true;
}
function limpiaErrores() {
  errores.clear();
  marca($("semilla"), "");
}
function historial() {
  for (const b of document.querySelectorAll("[data-hace=deshacer]")) b.disabled = foto <= 0;
  for (const b of document.querySelectorAll("[data-hace=rehacer]")) b.disabled = foto >= fotos.length - 1;
}
let ultimaValida;
const guarda = () => {
  S.version = D.receta;
  const t = JSON.stringify(S);
  ultimaValida = copia(S);
  if (fotos[foto] !== t) {
    fotos = [...fotos.slice(0, foto + 1), t].slice(-120); foto = fotos.length - 1;
  }
  historial();
  try { localStorage.setItem("mapgen.taller", t); } catch {}
};
const salta = d => { const i = foto + d; if (i < 0 || i >= fotos.length) return; limpiaErrores(); foto = i; S = JSON.parse(fotos[i]); pintaTodo(); preve(0); };
const cambia = (f, territorio = true) => { f(); sinPuestos(S.f); if (territorio) S.traza = 0; pintaTodo(); preve(0); };
const guardaLocal = (clave, valor) => {
  try { localStorage.setItem(clave, valor); }
  catch { di(tr("El navegador no permite guardar esta preferencia.")); }
};
const recetas = () => {
  try {
    const lista = JSON.parse(localStorage.getItem("mapgen.recetas"));
    return Array.isArray(lista) ? lista.filter(r => r?.f && typeof r.n === "string" && D.entornos.some(e => e.clave === r.entorno)) : [];
  } catch { return []; }
};
const entorno = () => D.entornos.find(e => e.clave === S.entorno) || D.entornos[0];
const km2 = () => (S.tamano / 1000) ** 2;
const orden = (q = S) => ({ entorno: q.entorno, variante: q.variante, semilla: q.semilla, tamano: q.tamano, solo_base: q.solo_base, nombre: q.nombre, malla: q.con_malla && !D.sin_malla, fijar: q.f, traza: q.traza || 0 });

/* ── los mandos ── */
const vale = m => { const f = S.f[m.k]; if (typeof f === "number") return f; if (m.factor) return 1; if (m.guerra) return V?.guerra ?? 0; return V?.valores[m.k] ?? m.min; };
const aPos = (m, v) => { v = entre(v, m.min, m.max); return m.log ? Math.log(v / m.min) / Math.log(m.max / m.min) : m.raiz ? Math.sqrt((v - m.min) / (m.max - m.min)) : (v - m.min) / (m.max - m.min); };
const dePos = (m, p) => m.log ? m.min * (m.max / m.min) ** p : m.min + (m.max - m.min) * (m.raiz ? p * p : p);
const redondo = (m, v) => { const p = m.log && v > 200 ? m.paso * 5 : m.paso; return +entre(Math.round(v / p) * p, m.min, m.max).toFixed(3); };
const cara = (m, v) => m.cien ? v * 100 : m.km2 ? v * km2() : v, cifra = (m, v) => { const x = cara(m, v); return m.cien || m.km2 || !m.d ? Math.round(x) : +x.toFixed(m.d); };
const enTexto = (k, v) => { const m = TODOS[k]; if (k === "caracter") return CARACTER[v]?.[0] || v; if (k === "sea_side" && v === "") return tr("Sin mar"); if (typeof v === "string" && /^x[\d.]+$/.test(v)) return "×" + N(v.slice(1), 2) + tr(" sobre lo suyo"); if (!m) return typeof v === "number" ? N(v, 2) : v; if (m.o) return m.o[v] ?? v; v = +v; if (m.lados) return m.factor ? (v < 1 ? m.lados[0] : m.lados[1]).toLowerCase() + " (×" + N(v, 2) + ")" : N(v, 2); if (m.factor) return v ? "×" + N(v, 1) : tr("nada"); if (m.u === "×") return v ? "×" + N(v, 2) : tr("nada"); return (m.km2 && !m.u ? tr("unas ") : "") + N(cifra(m, v), m.d) + (m.u ? " " + m.u : ""); };
const rotulo = k => TODOS[k]?.t || SUELTO[k] || tr(k);
const radios = (n, L, x) => L.map(([v, t], i) => `<label><input type="radio" name="${n}" id="${n}_${i}" value="${H(v)}"${String(v) === String(x) ? " checked" : ""}><span>${H(t)}</span></label>`).join("");
const pintaMando = m => {
  const q = m.k in S.f, no = S.f.militar === 0 && puestos.includes(m.k) ? tr("Activa la presencia militar para pedir puestos.") : message(V?.no[m.k]), vuelve = `<button type="button" class="vuelve" data-vuelve="${m.k}" aria-label="${H(m.t)}: ${tr("volver a lo habitual")}" title="${tr("Volver a lo habitual")}">↺</button>`, base = `class="mando${q ? " tocado" : ""}" data-m="${m.k}"${no ? " disabled" : ""} style="--t:var(${TODOS[m.k].tema.c})"`;
  if (m.o) { const L = Object.entries(m.o).sort((a, b) => m.rosa ? 0 : (b[0] === "auto") - (a[0] === "auto")), x = S.f[m.k] ?? (m.k === "bando" ? "" : "auto");
    const especial = !L.some(([v]) => String(v) === String(x));
    if (especial) L.push([x, tr("Personalizado · ") + x]);
    const editable = especial && ["industria","nieve"].includes(m.k) ? `<label class="extra">${tr("Cantidad")} <input type="number" id="extra_${m.k}" value="${H(x)}" min="0" max="${m.k === "industria" ? 99 : 90}" step="1"></label>` : "";
    return `<fieldset ${base}><legend class="rot"><b>${H(m.t)}</b><span class="valor">${vuelve}</span></legend>${m.rosa ? `<div class="fichas rosa">${radios("m_" + m.k, L.slice(0, 5), x)}</div><div class="fichas">${radios("m_" + m.k, L.slice(5), x).replace(/m_sea_side_(\d)"/g, (_, i) => `m_sea_side_${+i + 5}"`)}</div>` : `<div class="fichas">${radios("m_" + m.k, L, x)}</div>`}${editable}<p class="nota porque">${H(no || "")}</p></fieldset>`; }
  return `<fieldset ${base}><div class="rot"><label for="r_${m.k}">${H(m.t)}</label><span class="valor">${m.factor || m.u === "×" || m.lados ? `<output id="v_${m.k}"></output>` : `<input id="v_${m.k}" type="number" step="${m.k === 'biggest' ? 1 : 'any'}" aria-label="${H(m.t)}${m.u ? tr(", en ") + H(m.u) : ""}">${m.u ? `<span>${H(m.u)}</span>` : ""}`}${vuelve}</span></div><div class="desliza"><input id="r_${m.k}" type="range" min="0" max="1000" step="1"></div>${m.lados ? `<div class="lados"><span>${m.lados[0]}</span><span>${m.lados[1]}</span></div>` : ""}<p class="nota porque"></p></fieldset>`;
};
const refresca = () => { // los valores de los mandos que ya están en pantalla, sin rehacerlos: así no se pierde lo que se está arrastrando
  for (const e of $("panel").querySelectorAll("[data-m]")) {
    const m = TODOS[e.dataset.m], q = m.k in S.f, no = S.f.militar === 0 && puestos.includes(m.k) ? tr("Activa la presencia militar para pedir puestos.") : message(V?.no[m.k]); e.classList.toggle("tocado", q); e.disabled = !!no; const p = e.querySelector(".porque"); if (m.o) { p.textContent = no || ""; p.hidden = !no; continue; }
    const v = vale(m), r = e.querySelector("[type=range]"), o = $("v_" + m.k); if (r !== document.activeElement || !r.matches(":active")) r.value = Math.round(aPos(m, v) * 1000); r.setAttribute("aria-valuetext", enTexto(m.k, v));
    if (o.tagName === "OUTPUT") o.textContent = m.factor ? (q ? (m.lados ? "×" + N(v, 2) : enTexto(m.k, v)) : tr("lo habitual")) : m.lados ? "" : enTexto(m.k, v); else if (!errores.has(o.id) && o !== document.activeElement) o.value = cifra(m, v);
    const b = m.factor ? [1, 1] : m.guerra ? null : V?.banda[m.k], d = e.querySelector(".desliza"); d.style.setProperty("--a", b ? aPos(m, b[0]) : 0); d.style.setProperty("--b", b ? aPos(m, b[1]) : 0);
    const fuera = q && b && !m.factor && !m.lados && (v < b[0] * .97 || v > b[1] * 1.03); const [n1, n2] = b ? b.map(q => (m.u === "×" ? "×" : "") + N(cifra(m, q), m.d)) : []; p.textContent = fuera ? `${tr("Aquí lo habitual")} ${n1 === n2 ? tr("es") : `${tr("va de")} ${n1}${tr(" a")}`} ${n2}${m.u && m.u !== "×" ? " " + m.u : ""}.` : ""; p.hidden = !fuera;
    const fueraEscala = !q && (v < m.min || v > m.max);
    e.classList.toggle("automatico", !q);
    r.disabled = !!fueraEscala;
    if (fueraEscala) {
      p.hidden = false;
      const limite = entre(v, m.min, m.max);
      p.textContent = tr("Valor automático ") + N(cara(m,v), 2) + tr(", fuera de la escala manual. ");
      const fijar = document.createElement("button");
      fijar.type = "button";
      fijar.className = "leve";
      fijar.textContent = tr("Fijar en ") + N(cara(m,limite), 2);
      fijar.onclick = () => { cambia(() => S.f[m.k] = limite); $("r_" + m.k).focus(); };
      p.append(fijar);
    }
  }
};
const cuenta = t => t.id === "paisaje" ? ("caracter" in S.f ? 1 : 0) : t.l.filter(m => m.k in S.f).length;
const pintaTemas = () => { $("apartado").value = tema; $("temas").innerHTML = TEMAS.map(t => { const n = cuenta(t); return `<button type="button" id="t_${t.id}" data-tema="${t.id}" aria-pressed="${t.id === tema}" style="--t:var(${t.c})">${t.t}${n ? `<small title="${n} ${n === 1 ? tr("cambiado") : tr("cambiados")}">${n}</small>` : ""}</button>`; }).join(""); };
const foticos = (L, x) => L.map(([v, t, f, s], i) => `<label><input type="radio" name="variante" id="variante_${i}" value="${H(v)}"${v === x ? " checked" : ""}>${f ? `<img src="/foto?n=${H(f)}" alt="" width="480" height="270" loading="lazy"><span>${H(t)}</span>` : `<span class="cual">${H(t)}<small>${H(s)}</small></span>`}</label>`).join("");
const foto_de = (e, v) => { const E = D.entornos.find(q => q.clave === e); return (E?.variantes.find(q => q.nombre === v) || E?.variantes[0])?.foto || ""; };
/* hasta dónde llega una sierra creíble según los kilómetros de lado: medido, con las laderas como las de verdad */
const CUMBRE = { 2048: 650, 3072: 950, 4096: 1050, 6144: 1100 };
const pintaPanel = () => { for (const m of [TODOS.relief, TEMAS.find(t => t.id === "relieve").l.find(m => m.k === "relief")]) m.max = CUMBRE[S.tamano] || 1200;
  const t = TEMAS.find(q => q.id === tema), p = $("panel"), y = p.dataset.t === tema ? p.scrollTop : 0, foco = document.activeElement?.id, atras = `<button type="button" class="leve" data-hace="deshacer" aria-label="${tr("Deshacer")}" title="${tr("Deshacer (Ctrl+Z)")}"${foto > 0 ? "" : " disabled"}>↶</button><button type="button" class="leve" data-hace="rehacer" aria-label="${tr("Rehacer")}" title="${tr("Rehacer (Ctrl+Y)")}"${foto < fotos.length - 1 ? "" : " disabled"}>↷</button>`;
  if (t.id === "paisaje") {
    const e = entorno(), c = S.f.caracter || "auto", R = recetas();
    p.innerHTML = `<div class="cab"><h2>${tr("Paisaje")}</h2><div>${atras}<button type="button" class="leve" data-hace="sorpresa">${tr("Sorpréndeme")}</button></div></div>
      <fieldset class="fichas tinta"><div>${radios("entorno", D.entornos.map(q => [q.clave, tr(q.nombre)]), S.entorno)}</div></fieldset>
      <div class="fotos">${foticos([["", tr("Cualquiera"), "", tr("lo elige la semilla")], ...e.variantes.map(v => [v.nombre, localName(v.nombre), v.foto])], S.variante)}</div>
      <fieldset class="mando${c !== "auto" ? " tocado" : ""}" style="--t:var(--sello)"><legend class="rot"><b>${tr("Carácter de la comarca")}</b><span class="valor"><button type="button" class="vuelve" data-vuelve="caracter" aria-label="${tr("Carácter: que lo decida la semilla")}">↺</button></span></legend><div class="fichas">${radios("caracter", ["auto", ...D.caracteres].filter(k => !e.sin.includes(k)).map(k => [k, k === "auto" ? tr("Al azar") : CARACTER[k][0]]), c)}</div><p class="nota" style="margin-top:7px">${H(CARACTER[c][1])}</p></fieldset>
      <div class="mando"><div class="rot"><b>${tr("Ideas para empezar")}</b></div><div class="fotos">${IDEAS.map(([n, d, q], i) => `<button type="button" data-idea="${i}"><img src="/foto?n=${H(foto_de(q.entorno, q.variante))}" alt="" width="480" height="270" loading="lazy"><span>${H(n)}<small>${H(d)}</small></span></button>`).join("")}</div></div>
      <div class="mando"><div class="rot"><b>${tr("Tus recetas")}</b></div>${R.length ? `<div class="fila" style="margin-bottom:9px">${R.map((r, i) => `<span class="cambio"><button type="button" style="width:auto;color:inherit" data-receta="${i}">${H(r.n)}</button><button type="button" data-olvida="${i}" aria-label="${tr("Olvidar")} ${H(r.n)}">×</button></span>`).join("")}</div>` : ""}<div class="semilla"><label for="receta">${tr("Guarda estos ajustes, sin la semilla, para usarlos otro día")}</label><input id="receta" type="text" maxlength="40" placeholder="${tr("Nombre de la receta")}"><button type="button" data-hace="receta">${tr("Guardar")}</button></div></div>`;
  } else p.innerHTML = `<div class="cab"><h2>${t.t}</h2><div>${atras}<button type="button" class="leve" data-hace="variar" title="${tr("Cambia al azar los ajustes de este apartado")}">${tr("Variar")}</button><button type="button" class="leve" data-hace="limpiar"${cuenta(t) ? "" : " disabled"}>${tr("Restablecer")}</button></div></div>${t.l.map(pintaMando).join("")}` + (t.id === "ambiente" ? `<div class="mando"><div class="rot"><label for="nombre">${tr("Nombre del mapa")}</label></div><input id="nombre" type="text" maxlength="60" placeholder="${tr("Se pone solo")}" value="${H(S.nombre)}"></div><label class="si_no"><input type="checkbox" id="solo_base"${S.solo_base ? " checked" : ""}><span>${tr("Sin dependencias")}<br><span class="nota">${tr("Solo piezas del juego base: nadie tendrá que descargar otros paquetes.")}</span></span></label>` : "");
  p.dataset.t = tema; p.scrollTop = y; if (foco && foco !== document.activeElement?.id) document.getElementById(foco)?.focus({ preventScroll: true }); refresca(); conservaErrores();
};
const pintaPedir = () => { if (!errores.has("semilla")) $("semilla").value = S.semilla; $("tamanos").innerHTML = radios("tamano", D.tamanos.map(n => [n, n / 1024]), S.tamano); $("malla").checked = S.con_malla && !D.sin_malla; $("malla").disabled = !!D.sin_malla; $("de_malla").innerHTML = `${tr("Calcular la malla para la IA")} <span class="nota">${H(message(D.sin_malla) || (D.minutos_malla[S.tamano] < 2 ? tr("un minuto más") : `${tr("unos ")}${D.minutos_malla[S.tamano]}${tr(" min más")}`))}</span>`; $("despliega").textContent = `${tr("Semilla")} ${S.semilla} · ${S.tamano/1024} km ${$("pedir").classList.contains("abierto") ? "▴" : "▾"}`; const m = D.minutos[S.tamano]; $("tarda").innerHTML = `${D.medido.includes(S.tamano) ? tr("En este equipo suele tardar") : tr("Calculo que tardará")} ${m < 3 ? tr("un par de minutos") : m < 60 ? `${tr("unos ")}${m} min` : `${tr("alrededor de")} ${N(m / 60, 1)} h`}.` + tr(" <span>Para repetir el mapa conserva la versión, la semilla, el trazado y los ajustes.</span>"); };
const pintaTodo = () => { pintaTemas(); pintaPanel(); pintaPedir(); pintaEste(); };

/* ── qué va a salir ── */

const pintaEste = () => {
  if (!V || vista.tipo !== "boceto") return $("este").replaceChildren(); const v = V.valores, C = Object.entries(S.f).filter(([k]) => !V.no[k]);
  const terrain = H(FORMA[V.forma] || (isEnglish() ? "varied terrain" : "variado"));
  const sea = vista.mar || (MAR[V.mar] ?? tr("sin mar"));
  const character = H((CARACTER[V.caracter] || [V.caracter])[0].toLowerCase());
  const headline = H(localName(V.variante)) + " · " + H(tr(V.de));
  const summary = isEnglish()
    ? `${headline}. <b>${may(character)}</b>${V.estacion ? " in " + H(tr(V.estacion)) : ""}, with ${terrain} and an elevation range of ${N(v.relief)} m. ${may(sea)}. Forest covers ${N(v.forest*100)}% of the land and crops cover ${N(v.crops*100)}%. The largest town has around ${N(v.biggest)} houses.`
    : `${headline}. Comarca <b>${character}</b>${V.estacion ? " en " + H(V.estacion) : ""} con relieve ${terrain} y ${N(v.relief)} m de desnivel. ${may(sea)}. Bosque en el ${N(v.forest*100)} % del terreno y cultivos en el ${N(v.crops*100)} %. El pueblo mayor ronda las ${N(v.biggest)} casas.`;
  const summit = isEnglish()
    ? `You requested ${N(v.relief)} m. The peak reaches ${N(vista.alto)} m to keep the slopes natural. Try a larger map or use the landscape’s default mountains.`
    : `Pides ${N(v.relief)} m y la cumbre se queda en ${N(vista.alto)} m para mantener unas laderas naturales. Con más kilómetros de lado o con las montañas que trae el paisaje suelen salir más altas.`;
  $("este").innerHTML = `<div><p>${summary}</p>` + (vista.alto && vista.alto < .85 * v.relief ? `<p class="ojo"><span>${summit}</span></p>` : "") + V.avisos.map(a => `<p class="ojo"><span>${H(message(a.t))}</span></p>`).join("") + "</div>" +
    (C.length ? `<ul aria-label="${tr("Lo que has cambiado")}">${C.map(([k, x]) => `<li class="cambio" style="--t:var(${TODOS[k]?.tema.c || "--sello"})">${H(rotulo(k))}: ${H(enTexto(k, x))}<button type="button" data-vuelve="${H(k)}" aria-label="${tr("Quitar ")}${H(rotulo(k))}">×</button></li>`).join("")}</ul>` : "");
};
let tPreve, nPreve = 0, terreno = "";
function aplicaPrevision(v) {
  v.de = entorno().nombre;
  if (V && v.terreno !== V.terreno) vista.mar = "";
  V = v; guarda(); refresca(); conservaErrores(); pintaEste();
  $("recupera").hidden = true;
  if (vista.tipo === "boceto") boceto();
}
function errorPrevision(error) {
  V = null; clearTimeout(tBoceto);
  if (vista.tipo === "boceto") {
    ++turno; vista.dibujado = false; $("este").replaceChildren();
    titula(tr("Sin previsión"), tr("Se conserva la última vista válida"));
  }
  $("recupera").hidden = false; di(error.message);
}
const preve = (ms = 140) => {
  clearTimeout(tPreve); clearTimeout(tBoceto);
  const n = ++nPreve;
  tPreve = setTimeout(async () => {
    try {
      const v = await llama("/prevision", orden());
      if (n === nPreve) aplicaPrevision(v);
    } catch (e) { if (n === nPreve) errorPrevision(e); }
  }, ms);
};
$("recupera").onclick = () => {
  limpiaErrores(); S = copia(ultimaValida); pintaTodo(); preve(0);
};
$("despliega").onclick = () => {
  const abierto = $("pedir").classList.toggle("abierto");
  $("despliega").setAttribute("aria-expanded", abierto);
  pintaPedir();
};
$("apartado").onchange = e => {
  tema = e.target.value; pintaTemas(); pintaPanel();
  if (innerWidth <= 820) $("taller").scrollIntoView({block:"start"});
};

/* ── la mesa: qué se está viendo ── */
let M, vista = { tipo: "boceto" }, turno = 0, tBoceto;
const titula = (a, b) => { $("que").textContent = a; $("estado").textContent = b || ""; };
/** Lee los apuntes de la obra según se escriben y se los pasa a la maqueta a un ritmo que se pueda mirar. */
async function proyecta(url, yo, alVer, sigue) {
  const C = []; let fin = false; const lee = async () => { let i = 0; while (yo === turno) { const r = await fetch(url + (sigue ? "&desde=" + i : "")); if (!r.ok) { fin = true; if (r.status !== 404) throw Error(tr("No se puede leer la obra")); return; } const t = await r.text(); if (t) { i = +r.headers.get("X-Sigue") || i; const L = t.split("\n").filter(Boolean).map(x => JSON.parse(x)), m = L.findLastIndex(q => q.k === "mapa"); if (m >= 0) { C.length = 0; C.push(...L.slice(m)); } else C.push(...L); } if (!sigue || C.some(q => ["fin", "basta", "fallo"].includes(q.k))) { fin = true; return; } if (!sigue(false)) { fin = true; return; } await espera(sigue(true)); } }, p = lee(); p.catch(() => fin = true);
  while (yo === turno) { const q = C.shift(); if (!q) { if (fin) break; await espera(50); continue; } let s = 0; try { s = await M.apunta(q); } catch (e) { console.warn("apunte", q.k, e); } if (yo !== turno) return false; alVer(q); if (s) await espera(s * 1000 * Math.min(1, 16 / Math.max(C.length, 1))); }
  await p; return yo === turno;
}
const acomoda = () => { const r = $("mesa").getBoundingClientRect(), t = (i, f) => { const e = $(i); return e.offsetHeight && getComputedStyle(e).position === "absolute" ? entre(f(e.getBoundingClientRect()), 0, .6) : 0; }, y = q => (r.bottom - q.top) / r.height; M.aparta(t("ficha", q => (r.right - q.left) / r.width), Math.max(t("este", y), t("obra", y)));
  const visibles = ["titulo","vistas"].map(id=>$(id).getBoundingClientRect().bottom - r.top);
  $("mesa").style.setProperty("--cabecera", Math.max(0,...visibles)+10+"px");
  $("mesa").style.setProperty("--derecha", $("ficha").hidden || innerWidth <= 820 ? "12px" : ($("ficha").offsetWidth+32)+"px");
};
const pon = (tipo, id, replay) => { comparador?.disconnect(); turno++; vista = { tipo, id, replay }; $("obra").hidden = tipo !== "obra"; $("ficha").hidden = tipo !== "mapa"; $("compara").hidden = true; $("este").hidden = tipo !== "boceto"; $("plegar").hidden = tipo !== "mapa"; $("plegar").setAttribute("aria-expanded","true"); $("plegar").textContent=tr("Ocultar ficha"); acomoda(); if (tipo !== "mapa") { $("plano").hidden = true; } return turno; };
function terrainResult(q) {
  vista.result = q; vista.alto = q.alto; const L = M.mares().map(tr); vista.mar = V.mar === "isla" ? tr("mar todo alrededor") : L.length > 3 ? tr("mar por los cuatro lados") : L.length ? tr("mar al ") + L.join(tr(", al ")).replace(/, (?=[^,]*$)/, tr(" y ")) : ""; pintaEste();
   $("estado").textContent = [`${tr("Boceto del relieve, sin caminos ni pueblos")}`, `${N(q.alto)}${tr(" m en lo más alto")}`, q.mar ? `${q.mar}${tr(" % de mar")}` : "", q.rios ? `${q.rios} ${q.rios === 1 ? tr("río") : tr("ríos")}` : "", q.lagos ? `${q.lagos} ${q.lagos === 1 ? tr("lago") : tr("lagos")}` : "", q.embalse ? `${tr("embalse de ")}${N(q.embalse)} ha` : ""].filter(Boolean).join(" · ");
}
const boceto = (ya) => { if (!V || !M.vale) return; if (!ya && V.terreno === terreno && vista.dibujado) return; clearTimeout(tBoceto); titula(localName(V.variante), tr("Boceto del relieve")); tBoceto = setTimeout(async () => {
  if (vista.tipo !== "boceto") return; terreno = V.terreno; const yo = ++turno; vista.dibujado = true; vista.mar = ""; vista.alto = 0; try { const { n } = await llama("/boceto", orden()); if (yo !== turno) return; await proyecta(`/obra?boceto=${n}`, yo, q => {
    if (q.k === "erosion") $("estado").textContent = `${tr("La lluvia talla el relieve: ")}${N(q.paso / q.de * 100)} %`; if (q.k === "fallo") di(message(q.que)); if (q.k === "fin") terrainResult(q); }, q => q ? 220 : true); } catch (e) { di(e.message); } }, ya ? 0 : 420); };
const verBoceto = () => { if (vista.tipo === "boceto" && vista.dibujado) return; pon("boceto"); M.encuadra(cenital()); pintaEste(); titula(V ? localName(V.variante) : "", tr("Boceto del relieve")); if (V) boceto(true); };


const narra = (q, o) => {
  const km = () => { let s = 0; for (const v of M.vias.values()) s += v.l; return N(s / 1000, 1); };
  if (q.k === "mapa") { o.paso = 0; o.parte = 0; o.c = {}; o.casas = 0; o.dice = tr("Se levanta la tierra en bruto"); }
  if (q.k === "erosion") { o.parte = q.paso / q.de; o.dice = `${tr("La lluvia talla los valles: pasada ")}${q.paso}${tr(" de ")}${q.de}`; } if (q.k === "relieve" && o.paso < 1) { o.paso = 1; o.parte = .3; o.dice = tr("El relieve queda firme"); }
  if (q.k === "aguas" && q.rios.length) { o.parte = .8; o.dice = `${q.rios.length === 1 ? tr("Un río busca") : q.rios.length + tr(" ríos y arroyos buscan")}${tr(" la salida")}${q.lagos.length ? `${tr(", y ")}${q.lagos.length === 1 ? tr("un lago se llena") : q.lagos.length + tr(" lagos se llenan")}` : ""}`; } if (q.k === "presa") o.dice = tr("Una presa cierra el valle");
  if (q.k === "pueblos") o.dice = q.l.length === 1 ? tr("Un pueblo elige sitio") : `${q.l.length}${tr(" pueblos eligen sitio")}`; if (q.k === "tren") o.dice = tr("Se tiende la vía del tren"); if (q.k === "vias") { o.dice = q.tanteo ? `${tr("La red se tantea a lápiz: ")}${km()} km` : `${tr("Los caminos pasan a tinta: ")}${km()} km`; o.parte = q.tanteo ? Math.min(.6, o.parte + .06) : .8; }
  if (q.k === "casas") { o.casas += q.mas.length - q.menos.length; o.dice = `${N(o.casas)}${tr(" edificios en pie")}`; o.parte = Math.min(.9, o.parte + .12); } if (q.k === "campos") { o.dice = tr("Se reparten las fincas"); o.parte = .3; } if (q.k === "nieve") o.dice = tr("Cuaja la nieve"); if (q.k === "arboles") { o.dice = `${N(q.n)}${tr(" árboles plantados")}`; o.parte = Math.max(o.parte, .5); }
  if (q.k === "bases" && q.l.length) { const c = {}; for (const b of q.l) c[b.tipo] = (c[b.tipo] || 0) + 1; o.dice = (q.l.length > 1 ? tr("Se despliegan ") : tr("Se despliega ")) + Object.entries(c).map(([k, n]) => n === 1 ? BASES[k]?.[0] || k : `${n} ${BASES[k]?.[1] || k}`).join(", ").replace(/, ([^,]*)$/, tr(" y $1")); }
  if (q.k === "reparo") { const L = Object.entries(q.fallos); o.dice = L.length ? `${tr("Repaso ")}${q.vez}: ${L.slice(0, 3).map(([k, n]) => `${tr(k)} (${n})`).join(", ")}` : tr("Repaso final: nada que corregir"); o.parte = Math.min(.92, .3 + .15 * q.vez); }
  if (q.k === "cuenta") o.c = q; if (q.k === "fase") { o.paso = TRAS[q.n] ?? o.paso; o.parte = .08; if (q.n === "escribe") o.dice = tr("Se escribe el proyecto para Workbench"); } if (q.k === "fin") { o.paso = 7; o.dice = tr("Mapa terminado"); }
};
const pintaObra = (o, pie = "") => { const c = o.c || {}; const O = $("obra"); if (O.pie !== pie) { O.pie = pie; O.innerHTML = `<div class="va"></div>${pie}`; } O.firstChild.innerHTML = `<p class="dice">${H(message(o.dice) || tr("Preparando la mesa"))}</p><div class="cuentas">${[["casas", tr("edificios")], ["km", tr("km de vía")], ["arboles", tr("árboles")], ["piezas", tr("piezas")]].filter(([k]) => c[k]).map(([k, t]) => `<div><b>${N(c[k], k === "km" ? 1 : 0)}</b><span>${t}</span></div>`).join("")}</div><ol>${PASOS.map(([t, k], i) => `<li class="${i < o.paso ? "ya_esta" : i === o.paso ? "ahora" : ""}" style="--t:var(${k});--p:${Math.round((o.parte || 0) * 100)}%"${i === o.paso ? ' aria-current="step"' : ""}>${t}</li>`).join("")}</ol>`; };

async function verObra(id) {
  const j = () => cola.find(q => q.id === id); if (!j()) return; if (vista.tipo === "obra" && vista.id === id) return; const yo = pon("obra", id), o = { paso: 0, parte: 0, c: {}, casas: 0, dice: j().estado === "espera" ? j().fase : "" }; M.limpia(j().tamano, j().entorno, "verano"); M.encuadra(cenital()); M.gira = $("girar").getAttribute("aria-pressed") === "true"; pintaObra(o, sigueAjustando); titulaObra(j());
  while (yo === turno && j()?.estado === "espera") { await espera(400); if (yo === turno && j()) { o.dice = j().fase; pintaObra(o, sigueAjustando); } } if (yo !== turno) return;
  try { if (!await proyecta(`/obra?cola=${id}`, yo, q => { narra(q, o); pintaObra(o, sigueAjustando); }, q => q ? 450 : ["espera", "en curso"].includes(j()?.estado))) return; } catch (e) { di(e.message); }
  while (yo === turno && j()?.estado === "en curso") await espera(300); if (yo !== turno || !j()) return; const f = j(); titulaObra(f); if (!["hecho","con defectos"].includes(f.estado)) { o.dice = f.error || f.fase; return pintaObra(o, sigueAjustando); }
  const k = fileFolder(f) + "/" + f.mapa; if (!M.vale) { await relee(); return abreMapa(k); } await tiendePlano(k, yo); o.paso = 7; o.dice = `${message(f.fase)}${tr(" en ")}${dura(f.lleva)}`; pintaObra(o, `<div class="fila"><button type="button" data-ficha="${H(k)}">${tr("Ver su ficha")}</button><button type="button" data-carpeta="${H(k)}">${tr("Abrir carpeta")}</button><button type="button" data-repite="${H(k)}">${tr("Verlo otra vez")}</button><button type="button" data-hace="boceto">${tr("Preparar otro")}</button></div>`);
}
const titulaObra = j => titula(bonito(j.mapa), j.estado === "en curso" ? [j.variacion > 1 ? `${tr("Intento ")}${j.variacion}${tr(": el anterior se interrumpió por un error")}` : tr("En marcha"), dura(j.lleva), queda(j)].filter(Boolean).join(" · ") : j.estado === "espera" ? tr("En cola") : message(j.fase));
const queda = j => { const m = D.minutos[j.tamano]; if (!m) return ""; const s = Math.max(m * 60 - j.lleva, j.parte > .2 ? j.lleva * (1 - j.parte) / j.parte : 0); return s > 75 ? `${tr("quedan unos ")}${Math.round(s / 60)} min${isEnglish() ? " left" : ""}` : tr("queda poco"); };
async function repite(id) { const m = mapas.find(q => q.id === id), yo = pon("obra", null, id), o = { paso: 0, parte: 0, c: {}, casas: 0 }, pie = `<div class="fila"><button type="button" data-ficha="${H(id)}">${tr("Volver a la ficha")}</button></div>`; titula(nombre(m), tr("Cómo se hizo")); M.encuadra(cenital()); M.gira = giraActiva(); try { if (!await proyecta("/obra?mapa=" + encodeURIComponent(id), yo, q => { narra(q, o); pintaObra(o, pie); })) return; await tiendePlano(id, yo); } catch (e) { di(e.message); } }
async function tiendePlano(id, yo, ya) { const i = new Image(); i.src = "/plano?id=" + encodeURIComponent(id); await i.decode(); if (yo === turno) M.tiende(i, ya); }
const cenital = () => document.querySelector("[name=vista]:checked")?.value === "plano";

/* ── el plano, plano: rueda para acercar, arrastrar para mover ── */
function visor(caja, imgs, eco) {
  const v = { k: 1, x: 0, y: 0 };
  const nat = () => imgs()[0]?.naturalWidth || 1;
  let anterior = null, ajustado = true;
  const pinta = (reflejar = true) => {
    for (const i of imgs()) i.style.transform = `translate(${v.x}px,${v.y}px) scale(${v.k})`;
    if (reflejar && eco) eco(v);
  };
  const encaja = () => {
    const w = caja.clientWidth, h = caja.clientHeight;
    if (!w || !h || nat() === 1) return;
    v.k = Math.min(w,h) / nat(); v.x = (w - nat()*v.k)/2; v.y = (h - nat()*v.k)/2;
    anterior = [w,h]; ajustado = true; pinta(false);
  };
  function redimensiona() {
    const w = caja.clientWidth, h = caja.clientHeight;
    if (!w || !h) return;
    if (ajustado || !anterior) return encaja();
    v.x += (w-anterior[0])/2; v.y += (h-anterior[1])/2;
    anterior = [w,h]; pinta(false);
  }
  function zoom(factor, x=caja.clientWidth/2, y=caja.clientHeight/2) {
    const k = entre(v.k * factor, Math.min(caja.clientWidth,caja.clientHeight)/nat()*.6, 4);
    v.x = x - (x-v.x)*k/v.k; v.y = y - (y-v.y)*k/v.k;
    v.k = k; ajustado = false; pinta();
  }
  caja.tabIndex = 0;
  caja.setAttribute("aria-label", tr("Plano. Flechas para desplazar, más y menos para ampliar o reducir, Inicio para encajar."));
  caja.addEventListener("keydown", e => {
    const d = e.shiftKey ? 100 : 32;
    const paso = { ArrowRight:[-d,0],ArrowLeft:[d,0],ArrowUp:[0,d],ArrowDown:[0,-d] }[e.key];
    if (paso) { v.x += paso[0]; v.y += paso[1]; ajustado = false; pinta(); }
    else if (["+","=","-"].includes(e.key)) zoom(e.key === "-" ? .8 : 1.25);
    else if (e.key === "Home" || e.key === "0") { encaja(); pinta(); }
    else return;
    e.preventDefault();
  });
  caja.addEventListener("wheel", e => {
    e.preventDefault(); const r = caja.getBoundingClientRect();
    zoom(Math.exp(-e.deltaY*.0015), e.clientX-r.left, e.clientY-r.top);
  }, {passive:false});
  caja.addEventListener("pointerdown", e => { caja.setPointerCapture(e.pointerId); caja.focus({preventScroll:true}); });
  caja.addEventListener("pointermove", e => {
    if (!caja.hasPointerCapture(e.pointerId)) return;
    v.x += e.movementX; v.y += e.movementY; ajustado=false; pinta();
  });
  caja.addEventListener("dblclick", () => { encaja(); pinta(); });
  return { v, encaja, redimensiona, pon(q) { Object.assign(v,q); ajustado=false; pinta(false); } };
}
let hojaVisor;
const reducido = matchMedia("(prefers-reduced-motion: reduce)");
const giraActiva = () => M.vale && !reducido.matches && !cenital() && $("girar").getAttribute("aria-pressed") === "true";
function controles3D() {
  const plano = document.querySelector("[name=vista][value=plano]");
  document.querySelector("[name=vista][value=maqueta]").disabled = !M.vale;
  if (!M.vale) plano.checked = true;
  $("girar").disabled = plano.checked || !M.vale || reducido.matches;
  let girar = true;
  try { girar = localStorage.getItem("mapgen.girar") !== "no"; } catch {}
  $("girar").setAttribute("aria-pressed", !$("girar").disabled && girar ? "true" : "false");
  M.gira = giraActiva();
  if (vista.tipo === "mapa") {
    $("plano").hidden = !plano.checked;
    if (plano.checked) hojaVisor.encaja();
  } else M.encuadra(plano.checked);
}
$("plegar").onclick = () => {
  const oculta = !$("ficha").hidden;
  $("ficha").hidden = oculta; $("plegar").setAttribute("aria-expanded", String(!oculta));
  $("plegar").textContent = oculta ? tr("Ver ficha") : tr("Ocultar ficha");
  acomoda();
};

/* ── mis mapas ── */
let mapas = [], sel = null, contra = null, cola = [], vistos = null, ultimo = null;
const nombre = m => m ? m.nombre : "", linea = (a, b) => b || b === 0 ? `<dt>${a}</dt><dd>${b}</dd>` : "";
const fechaMapa = (ts, hora = false) => ts ? new Date(ts * 1000).toLocaleString(language.locale, {dateStyle:"short", ...(hora ? {timeStyle:"medium"} : {})}) : "";
function pedidoMapa(k, v) {
  // Densidad solicitada y cantidades observadas son magnitudes diferentes.
  if (TODOS[k]?.km2 && Number.isFinite(+v)) {
    const unidad = k === "ways" ? tr("km de vía") : (k === "scattered" ? tr("casa") : tr("pueblo")) + (+v === 1 ? "" : "s");
    return N(v,5) + " " + unidad + "/km²";
  }
  return enTexto(k,v);
}
function resultadoPedido(p) {
  if (p.hecho == null) return tr("<small>Sin verificar</small>");
  const lagos = p.que === "lagos" && ["si","no"].includes(p.valor);
  const cifra = lagos ? N(p.van) + (p.van===1 ? tr(" lago") : tr(" lagos")) : p.van != null && !p.hecho ? N(p.van) + tr(" de ") + (p.valor === "ambos" ? 2 : H(p.valor)) : "";
  return '<b class="' + (p.hecho ? "si" : "no") + '">' + (cifra || (p.hecho ? tr("hecho") : tr("incumplido"))) + "</b>";
}
function accionesMalla(m) {
  if (m.estado_malla === "instalación pendiente") return `<button type="button" data-recuperar="${H(m.id)}">${tr("Recuperar copia anterior")}</button>`;
  if (m.malla || D.sin_malla || m.estado_malla === "por comprobar") return "";
  return `<button type="button" data-malla="${H(m.id)}"${tejiendo(m.id) ? " disabled" : ""}>${tejiendo(m.id) ? tr("Malla en marcha") : m.estado_malla === "ausente" ? tr("Calcular la malla para la IA") : tr("Reconstruir con copia de seguridad")}</button>`;
}
let revisionEnCurso = 0;
async function verificaMapa(m, recuperar = false) {
  const num = ++revisionEnCurso, id = m.id;
  const boton = $("verificarMapa");
  boton.disabled = true;
  boton.textContent = recuperar ? tr("Recuperando…") : tr("Comprobando archivos…");
  try {
    const revision = await llama(recuperar ? "/recuperar" : "/verificar", {id});
    if (num !== revisionEnCurso || !boton.isConnected) return;
    Object.assign(m, revision);
    $("datosMapa").innerHTML = datosDe(m).map(q => linea(...q)).join("");
    $("accionMalla").innerHTML = accionesMalla(m);
    const tarjeta = [...$("rejilla").querySelectorAll("[data-id]")].find(b => b.dataset.id === id);
    if (tarjeta) tarjeta.querySelector(".mallaFicha").textContent = estadoBreve(m);
  } catch (e) {
    if (boton.isConnected) di(tr("No se pudo completar la comprobación. ") + e.message);
  } finally { boton.disabled = false; boton.textContent = tr("Comprobar archivos"); }
}
async function contrastaAjustes(id, salida) {
  salida.textContent = tr("Comparando ajustes…");
  try {
    const {comparados, cambios} = await llama("/diferencias", {id});
    const lista = cambios.map(([k,a,b]) => linea(H(rotulo(k)),H(pedidoMapa(k,a))+" → "+H(pedidoMapa(k,b)))).join("");
    salida.innerHTML = `<p>${tr("Al repetir con esta versión cambiarían ")}${cambios.length}${tr(" de ")}${comparados}${tr(" ajustes comparables.")}</p><dl>${lista}</dl>`;
  } catch (e) { salida.textContent = e.message; }
}
let volverA = null;
function muestraResultado(id) {
  if (innerWidth > 820) return;
  volverA = id;
  $("mesa").focus({preventScroll:true});
  $("mesa").scrollIntoView({block:"start"});
}
function vuelveAlArchivo() {
  const b = [...$("rejilla").querySelectorAll("[data-id]")].find(t => t.dataset.id === volverA) || $("buscar");
  b.focus({preventScroll:true}); b.scrollIntoView({block:"center"});
}
const datosDe = m => { const r = m.resumen; return [[tr("Paisaje"), H(localName(m.variante))], [tr("Entorno"), H(tr(m.entorno_nombre))], [tr("Carácter"), H((CARACTER[m.caracter] || [tr("Sin carácter")])[0])], [tr("Semilla"), H(m.semilla)], [tr("Semilla efectiva"), m.semilla_efectiva !== m.semilla ? H(m.semilla_efectiva) : ""],
    [tr("Trazado"),m.version_receta ? H(m.traza) : tr("Sin registro")], [tr("Carpeta"),H(m.carpeta)], [tr("Fecha del informe"),fechaMapa(m.fecha,true)],
    [tr("Generador"),H(m.programa || tr("Versión histórica"))], [tr("Receta"),m.version_receta ? "v"+H(m.version_receta) : tr("Histórica")],
    [tr("Cartografía actual"),m.cartografia ? tr("Disponible") : tr("Sin registro")], [tr("Grabación de la obra"),m.obra ? tr("Disponible") : tr("Sin registro")], [tr("Tamaño"), N(m.tamano / 1024, 1) + tr(" km de lado")], [tr("Estación"), /^sin/i.test(m.estacion) ? "" : H(localName(m.estacion))], [tr("Edificios"), N(m.edificios)], [tr("Pueblos"), r.pueblos || ""], [tr("Carreteras y caminos"), N(m.km) + " km"], [tr("Puentes"), N(m.puentes)], [tr("Embalse"), r.embalse ? N(r.embalse) + " ha" : ""], [tr("Castillo"), r.castillo ? tr("Sí") : ""], [tr("Piezas"), N(m.piezas)], [tr("Defectos pendientes"), m.fallos == null ? tr("Sin dato") : m.fallos && m.defectos.length ? m.defectos.map(([k, x, z]) => H(`${tr(k)}${isEnglish() ? " at " : " en "}${N(x)}, ${N(z)}`)).join("<br>") : N(m.fallos)], [tr("Archivos"),H(localName(m.estado_archivos))], [tr("Última comprobación"),fechaMapa(m.ultima_revision,true)], [tr("Malla para la IA"),m.malla ? tr("Íntegra según sus índices") : H(localName(m.estado_malla))], [tr("Avisos del motor"),m.avisos_motor?.length ? N(m.avisos_motor.length) : ""], [tr("Dependencias"), m.paquetes.length ? m.paquetes.map(H).join("<br>") : tr("Ninguna")]]; };
function detalleMobiliario(m) {
  if (!m || !Array.isArray(m.revisar)) return "";
  const n = m.revisar.length;
  const pendientes = n ? ` · ${N(n)}${tr(" por revisar")}` : "";
  const ejemplos = m.revisar.map(q => {
    const angulo = q.motivo === "alineación" ? ` · ${N(Math.abs(q.desvio), 2)}${tr("° respecto a ")}${H(tr(q.referencia) || tr("su eje"))}`
      : q.motivo === "inclinación" ? ` · ${N(q.inclinacion, 2)}°` : "";
    return `<li><b>${H(localName(q.motivo))}</b>${angulo}<br>${H(q.modelo)} · ${H(tr(q.capa))}<br>X ${N(q.x, 2)} · Z ${N(q.z, 2)}</li>`;
  }).join("");
  return `<details><summary>${tr("Mobiliario urbano")}${pendientes}</summary>
    <dl>${linea(tr("Reubicaciones"), N(m.reubicadas))}${linea(tr("Ajustes en el sitio"), N(m.ajustadas))}${linea(tr("Piezas recuperadas"), N(m.recuperadas))}${m.sin_hueco ? linea(tr("Reservas sin hueco"), N(m.sin_hueco)) : ""}</dl>
    ${m.revertido ? tr("<p>Se conservó la distribución inicial al fallar la comprobación final.</p>") : ""}
    ${ejemplos ? `<p>${tr("Se conservan para revisión. La orientación y el espacio útil se comprueban por separado.")}</p><ul>${ejemplos}</ul>` : tr("<p>Sin avisos de mobiliario pendientes.</p>")}
  </details>`;
}

async function abreMapa(id, explicita = false, traducir = false) {
  const m = mapas.find(q => q.id === id); if (!m) return; if (!traducir && contra && contra !== id) { comparan(contra, id); if (explicita) muestraResultado(id); return; } contra = null; const yo = traducir ? turno : pon("mapa", id); sel = id; const r = m.resumen; titula(nombre(m), localName(m.variante)); pintaRejilla();
  const antigua = !m.version_receta || m.semilla !== m.semilla_efectiva;
  $("ficha").innerHTML = `<h2>${H(nombre(m))}</h2>
    <button class="volverArchivo leve" type="button" data-volver="1">${tr("Volver a la lista")}</button>
    ${antigua ? `<p class="nota">${tr("Receta histórica. Se utilizará la semilla efectiva ")}${H(m.semilla_efectiva)}${tr(". La versión actual puede generar diferencias.")}</p>` : ""}
    ${r.pedido.length ? `<ul class="pedido">${r.pedido.map(p => `<li><span>${H(rotulo(p.que))}: ${H(pedidoMapa(p.que, p.valor))}</span>${resultadoPedido(p)}</li>`).join("")}</ul>` : ""}
    <dl id="datosMapa">${datosDe(m).map(q => linea(...q)).join("")}</dl>
    <p class="nota">${tr("Las comprobaciones de navegación cubren archivos, enlaces e índices. Los recorridos de la IA se validan en partida.")}</p>
    ${m.avisos_motor?.length ? `<details><summary>${tr("Avisos de Workbench")} (${m.avisos_motor.length})</summary><ul>${m.avisos_motor.map(a=>`<li>${H([tr(a.tipo),tr(a.capa),a.bloque,a.coleccion,a.entidades].filter(Boolean).join(" · "))}</li>`).join("")}</ul></details>` : ""}
    ${detalleMobiliario(r.mobiliario)}
    <details><summary>${tr("Qué hay y qué no cupo")}</summary><dl>${Object.entries(r.instalaciones).map(([k, v]) => linea(H(localName(k)), v)).join("") || tr("<dt>Sin instalaciones</dt><dd></dd>")}${linea(tr("Casas de pueblo"), r.casas_pedidas ? `${N(r.casas_puestas)}${tr(" de ")}${N(r.casas_pedidas)}${tr(" previstas")}` : "")}${linea(tr("Retiradas al corregir"), N(r.retiradas))}${r.sin_sitio.map(([k, v]) => linea(H(localName(k)) + tr(" sin sitio"), N(v))).join("")}</dl></details>
    <details id="cambiosReceta"><summary>${tr("Qué cambiaría al repetir")}</summary><div></div></details>
    <div class="fila">
      <button type="button" data-usa="${H(id)}">${tr("Usar sus ajustes")}</button><button type="button" data-carpeta="${H(id)}">${tr("Abrir carpeta")}</button><button type="button" data-compara="${H(id)}">${tr("Comparar")}</button>
      ${m.obra ? `<button type="button" data-repite="${H(id)}">${tr("Ver cómo se hizo")}</button>` : ""}
      <button type="button" id="verificarMapa">${tr("Comprobar archivos")}</button>
      <button type="button" id="transitabilidad" title="${tr("Abre el diagnóstico y las paradas de inspección en otra pestaña")}">${tr("Transitabilidad ↗")}</button>
      <span id="accionMalla">${accionesMalla(m)}</span>
    </div>`;
  $("ficha").scrollTop = 0;
  $("verificarMapa").onclick = () => verificaMapa(m);
  $("transitabilidad").onclick = () => window.open("/transitabilidad?id=" + encodeURIComponent(id) + "&lang=" + language.lang, "_blank", "noopener");
  $("cambiosReceta").ontoggle = e => { if (e.target.open) contrastaAjustes(id, e.target.querySelector("div")); };
  if (traducir) {
    $("hoja").alt = tr("Plano de ") + nombre(m);
    if (!m.ultima_revision && m.estado_archivos !== "sin manifiesto") verificaMapa(m);
    return;
  }
  if (m.estado_archivos !== "sin manifiesto" || m.estado_malla !== "ausente") verificaMapa(m);
  if (explicita) muestraResultado(id);
  $("hoja").src = "/plano?id=" + encodeURIComponent(id); $("hoja").alt = tr("Plano de ") + nombre(m); $("plano").hidden = !cenital() && M.vale; controles3D(); if (!M.vale) return;
  M.limpia(m.tamano, m.entorno, m.estacion, 200); M.gira = giraActiva(); acomoda(); M.encuadra(false, 0); const lento = setTimeout(() => { if (yo === turno) $("estado").textContent = tr("Abriendo el mapa…"); }, 400), listo = () => { clearTimeout(lento); if (yo === turno) $("estado").textContent = localName(m.variante); }; try { const h = await llama("/relieve?id=" + encodeURIComponent(id)); listo(); if (yo !== turno) return; M.limpia(m.tamano, m.entorno, m.estacion, h.max - Math.max(h.min, 0)); M.alturas(h, 0); await tiendePlano(id, yo, true); if (yo === turno) M.rotula((r.sitios || []).map(b => ({ x: b.x, z: b.z, t: b.tipo, c: BANDO[b.bando] || "#555" }))); } catch (e) { listo(); if (yo === turno) { $("plano").hidden = false; document.querySelector("[name=vista][value=plano]").checked = true; controles3D(); } }
}
function comparan(a,b) {
  contra = null;
  const A = mapas.find(q => q.id===a), B = mapas.find(q => q.id===b);
  if (!A || !B) return;
  pon("compara"); vista.pair=[a,b]; sel=b; titula("", "");
  const c=$("compara"), L=datosDe(A), K=datosDe(B);
  for (const k of new Set([...Object.keys(A.fijado),...Object.keys(B.fijado)])) {
    for (const [m,tabla] of [[A,L],[B,K]]) tabla.push([H(rotulo(k)), k in m.fijado ? H(pedidoMapa(k,m.fijado[k])) : tr("Automático")]);
  }
  c.hidden=false;
  const lado = m => `<figure>
    <div class="hueco"><img src="/plano?id=${encodeURIComponent(m.id)}" alt="${tr("Plano de ")}${H(nombre(m))}" draggable="false"></div>
    <figcaption><h3>${H(nombre(m))}</h3><span class="nota">${H(m.carpeta)}</span></figcaption></figure>`;
  const filas=L.map(([t,v],i) => {
    const w=K[i][1], distinta=v!==w;
    if (!v && !w) return "";
    return `<tr class="${distinta?"diferente":"igual"}"><th scope="row">${distinta?"≠ ":""}${t}</th><td>${v||"—"}</td><td>${w||"—"}</td></tr>`;
  }).join("");
  c.innerHTML = `<div class="accionesCompara">
    <label><input id="diferencias" type="checkbox"> ${tr("Solo diferencias")}</label>
    <label><input id="escala" type="checkbox"> ${tr("Misma escala")}</label>
    <button type="button" id="cierra_compara" data-ficha="${H(b)}">${tr("Dejar de comparar")}</button>
    </div>` + lado(A) + lado(B) + `
    <div class="tablaMapas" tabindex="0" role="region" aria-label="${tr("Comparación de propiedades")}"><table>
      <thead><tr><th scope="col">${tr("Propiedad")}</th><th scope="col">${H(nombre(A))}</th><th scope="col">${H(nombre(B))}</th></tr></thead>
      <tbody>${filas}</tbody></table></div>`;
  const cajas = [...c.querySelectorAll(".hueco")], mapasAB=[A,B], zoom=[];
  const imagenes = cajas.map(h => h.querySelector("img"));
  let centro = null;
  const proyecta = () => {
    if (!centro || imagenes.some(im => !im.naturalWidth)) return;
    cajas.forEach((h,i) => {
      const lado = centro.escala * ($("escala").checked ? mapasAB[i].tamano : 1);
      zoom[i].pon({k:lado/imagenes[i].naturalWidth, x:h.clientWidth/2-centro.x*lado, y:h.clientHeight/2-centro.y*lado});
    });
  };
  cajas.forEach((h,i) => {
    zoom[i] = visor(h,()=>[imagenes[i]],v=>{
      const lado = imagenes[i].naturalWidth * v.k;
      if (!lado) return;
      centro = { x:(h.clientWidth/2-v.x)/lado, y:(h.clientHeight/2-v.y)/lado,
        escala:lado / ($("escala").checked ? mapasAB[i].tamano : 1) };
      proyecta();
    });
    h.addEventListener("dblclick",()=>ajustar());
  });
  const ajustaTamano = () => {
    if (centro) return proyecta();
    if (imagenes.some(im => !im.naturalWidth)) return;
    const escalas = cajas.map((h,i)=>Math.min(h.clientWidth,h.clientHeight)/($("escala").checked?mapasAB[i].tamano:1));
    centro = {x:.5, y:.5, escala:Math.min(...escalas)};
    proyecta();
    centro = null;
  };
  const ajustar = () => { centro=null; ajustaTamano(); };
  imagenes.forEach(im=>im.onload=ajustar);
  comparador?.disconnect();
  comparador = new ResizeObserver(ajustaTamano);
  cajas.forEach(h=>comparador.observe(h));
  $("diferencias").onchange = e=>c.classList.toggle("soloCambios",e.target.checked);
  c.classList.remove("soloCambios");
  $("escala").onchange=ajustar;
  ajustar(); pintaRejilla();
}
let comparador;
const estadoBreve = m => m.malla ? tr("con índices íntegros") : tr(m.estado_malla);
const pintaRejilla = () => { const c = $("filtro").value, b = llano($("buscar").value).split(/\s+/).filter(Boolean), L = mapas.filter(m => (!c || m.carpeta === c) && b.every(p => llano([m.nombre, m.carpeta, m.semilla_efectiva, m.variante, m.entorno_nombre, m.caracter, m.estacion, m.semilla, ...Object.keys(m.resumen.instalaciones), m.resumen.castillo ? "castillo" : "", m.resumen.embalse ? "embalse presa" : ""].flatMap(x => [x, translate(x)]).join(" ")).includes(p))); $("rejilla").innerHTML = (contra ? `<p class="nota">${tr("Elige con qué mapa comparar «")}${H(nombre(mapas.find(m => m.id === contra)))}${tr("». ")}<button type="button" class="leve" data-hace="nocompara">${tr("Dejarlo")}</button></p>` : "") + (L.map(m => `<button type="button" data-id="${H(m.id)}" aria-pressed="${m.id === sel || m.id === contra}"><img loading="lazy" width="280" height="280" alt="" src="/mini?id=${encodeURIComponent(m.id)}"><div>${H(nombre(m))}<small>${H(localName(m.variante))} · ${H(m.semilla)}<br>${N(m.tamano/1024,2)}${tr(" km · Malla ")}<span class="mallaFicha">${H(estadoBreve(m))}</span><br><span class="origen">${H(m.carpeta)} · ${fechaMapa(m.fecha)}</span>${m.estado_archivos === "faltan recursos" ? tr("<br>Faltan recursos") : ""}</small></div></button>`).join("") || `<p class="nota">${mapas.length ? tr("Ningún mapa coincide con la búsqueda.") : tr("Aquí aparecerán los mapas que generes.")}</p>`); };
const relee = async () => { mapas = await llama("/mapas"); $("cuantos").textContent = mapas.length || ""; pintaFiltro(); };
const pintaFiltro = () => { const C = [...new Set(mapas.map(m => m.carpeta))], q = $("filtro").value; $("filtro").innerHTML = `<option value="">${tr("Todas")}</option>` + C.map(c => `<option value="${H(c)}">${H(c === D.salida || c === D.output ? tr("Hechos aquí") + " · " + c : c)}</option>`).join(""); if (C.includes(q)) $("filtro").value = q; pintaRejilla(); };
async function usa(m) {
  const f = copia(m.fijado || {});
  sinPuestos(f);
  if (f.sea_side === "") f.sea_side = "interior";
  if (!D.tamanos.includes(m.tamano)) {
    di(tr("Este tamaño solo se puede repetir desde la consola. Se conservan tus ajustes."));
    return;
  }
  const propuesta = { entorno: m.entorno, variante: m.variante, semilla: m.semilla_efectiva ?? m.semilla,
    tamano: m.tamano, traza: m.traza || 0, solo_base: m.solo_base,
    con_malla: m.modo_malla === "auto" || !m.modo_malla ? S.con_malla : m.modo_malla === "si",
    nombre: "", f };
  clearTimeout(tPreve);
  const n = ++nPreve;
  try {
    const v = await llama("/prevision", orden(propuesta));
    if (n !== nPreve) return;
    limpiaErrores(); S = propuesta; V = null; seccion("nuevo"); pon("boceto"); pintaTodo();
    M.encuadra(cenital()); aplicaPrevision(v);
    if (!M.vale) titula(localName(v.variante), tr("Vista 3D no disponible"));
  } catch (e) {
    if (n === nPreve) di(tr("No he cambiado tus ajustes. ") + e.message);
  }
}
const seccion = s => { const a = s === "mios"; $("taller").hidden = a; $("archivo").hidden = !a; $("ir_mios").setAttribute("aria-pressed", a); $("ir_nuevo").setAttribute("aria-pressed", !a); };

/* ── la cola ── */
const llama_a = j => j.que === "malla" ? tr("Malla de ") + bonito(j.mapa.split("/")[1]) : bonito(j.mapa);
const tejiendo = id => cola.some(j => j.que === "malla" && j.mapa === id && ["espera", "en curso"].includes(j.estado));
const pintaCola = () => {
  const A = cola.filter(j => j.estado === "en curso" || j.estado === "espera"), en = A.find(j => j.estado === "en curso") || A[0], b = $("marcha"), otro = ultimo && cola.find(j => j.id === ultimo); b.hidden = !en && !otro;
  if (en) b.innerHTML = `<b>${H(llama_a(en))}</b><span>${A.length > 1 ? `${tr("y ")}${A.length - 1}${tr(" en cola")}` : Math.round(en.parte * 100) + " %"}</span><div class="barra"><i style="transform:scaleX(${en.parte})"></i></div>`; else if (otro) b.innerHTML = `<b>${H(llama_a(otro))}</b><span>${otro.estado === "hecho" && otro.que !== "malla" ? tr("terminado") : H(message(otro.fase))}</span>`;
  const L = [...A.sort((x, y) => (x.estado !== "en curso") - (y.estado !== "en curso") || x.id - y.id), ...cola.filter(j => !A.includes(j)).reverse().slice(0, 6)], x = L.map(j => `<div class="tarea"><b>${H(llama_a(j))}</b><span class="nota" data-lleva="${j.id}"></span>${j.estado === "en curso" ? `<div class="barra"><i data-parte="${j.id}"></i></div>` : ""}<p>${H(message(j.error || j.fase))}</p><div>${["hecho","con defectos"].includes(j.estado) ? `<button type="button" data-ficha="${H(j.que === "malla" ? j.mapa : fileFolder(j) + "/" + j.mapa)}">${tr("Ver el mapa")}</button>` : A.includes(j) ? `${j.que === "malla" ? "" : `<button type="button" data-obra="${j.id}">${tr("Ver la obra")}</button>`}<button type="button" data-quita="${j.id}">${j.estado === "espera" ? tr("Quitar de la cola") : tr("Cancelar")}</button>` : ""}</div></div>`).join("") || `<p class="nota">${tr("No hay ningún mapa en marcha.")}</p>`; if ($("cola").dataset.x !== x) { $("cola").dataset.x = x; $("cola").innerHTML = x; } for (const j of L) { const t = document.querySelector(`[data-lleva="${j.id}"]`), i = document.querySelector(`[data-parte="${j.id}"]`); if (t) t.textContent = j.lleva ? dura(j.lleva) : ""; if (i) i.style.transform = `scaleX(${j.parte})`; }
};
let tLate, version, mudo = 0; const late = async () => { clearTimeout(tLate); let viva = false; try { const e = await llama("/estado"); mudo = 0; if (version && e.version !== version) return location.reload(); version = e.version; cola = e.cola;
    const avisos = Object.entries(e.avisos_archivo || {});
    $("avisosArchivo").hidden = !avisos.length;
    $("avisosArchivo").textContent = avisos.map(([mapa, motivo]) => mapa + " · " + message(motivo)).join(" / ");
     viva = cola.some(j => j.estado === "en curso" || j.estado === "espera"); const F = cola.filter(j => ["hecho", "con defectos", "fallo"].includes(j.estado)); if (vistos) { const n = F.filter(j => !vistos.has(j.id)); if (n.length) { ultimo = n.at(-1).id; await relee(); if (vista.tipo === "mapa" && n.some(j => j.que === "malla" && j.mapa === vista.id)) abreMapa(vista.id); } } vistos = new Set(F.map(j => j.id)); pintaCola(); if (vista.tipo === "obra" && vista.id) { const j = cola.find(q => q.id === vista.id); if (j) titulaObra(j); } } catch (e) { if (mudo++) di(e.message); } tLate = setTimeout(late, viva ? 1000 : 4000); };

/* ── lo que se toca ── */
const HACE = {
  deshacer: () => salta(-1), rehacer: () => salta(1), boceto: () => { seccion("nuevo"); verBoceto(); }, nocompara: () => { contra = null; pintaRejilla(); },
  sorpresa: () => cambia(() => { const e = dado(D.entornos), v = dado(e.variantes); S.entorno = e.clave; S.variante = v.nombre; S.semilla = azarSemilla(); S.f = Math.random() < .5 ? {} : { caracter: dado(D.caracteres.filter(c => !e.sin.includes(c))) }; }),
  limpiar: () => cambia(() => TEMAS.find(t => t.id === tema).l.forEach(m => { errores.delete("v_" + m.k); errores.delete("extra_" + m.k); delete S.f[m.k]; })),
  variar: () => cambia(() => TEMAS.find(t => t.id === tema).l.forEach(m => { if (m.manual || message(V?.no[m.k])) return; delete S.f[m.k]; if (Math.random() < .35) return; if (m.o) { const v = dado(Object.keys(m.o)); if (v !== "auto" && v !== "") S.f[m.k] = v; } else if (m.factor) S.f[m.k] = redondo(m, m.lados ? .6 + Math.random() * .9 : dado([0, .5, 1.5, 2, 2.5])); else if (m.guerra) { if (Math.random() < .3) S.f[m.k] = redondo(m, Math.random()); } else { const b = V?.banda[m.k] || [m.min, m.max]; S.f[m.k] = redondo(m, entre(b[0] * .6 + Math.random() * (b[1] * 1.45 - b[0] * .6), m.min, m.max)); } })),
  receta: () => { const n = $("receta").value.trim(); if (!n) { $("receta").focus(); return; } const { entorno, variante, f, solo_base } = S; guardaLocal("mapgen.recetas", JSON.stringify([...recetas().filter(r => r.n !== n), { n, entorno, variante, f, solo_base }].slice(-40))); pintaPanel(); },
};
document.addEventListener("click", e => {
  const b = e.target.closest("button"), d = b?.dataset; if (!e.target.closest("#cola,#marcha")) { $("cola").hidden = true; $("marcha").setAttribute("aria-expanded", false); } if (!b) return;
  if (d.tema) { tema = d.tema; pintaTemas(); pintaPanel(); $("t_" + tema).focus(); } else if (d.hace) HACE[d.hace](); else if (d.vuelve) { errores.delete("v_" + d.vuelve); errores.delete("extra_" + d.vuelve); cambia(() => delete S.f[d.vuelve]); }
  else if (d.idea) cambia(() => { const [, , q, f] = IDEAS[d.idea]; Object.assign(S, q, { f: copia(f), semilla: azarSemilla() }); }); else if (d.receta) cambia(() => { const r = recetas()[d.receta]; Object.assign(S, { entorno: r.entorno, variante: r.variante, f: copia(r.f), solo_base: r.solo_base === true }); }); else if (d.olvida) { guardaLocal("mapgen.recetas", JSON.stringify(recetas().filter((_, i) => i !== +d.olvida))); pintaPanel(); }
  else if (d.quita) llama("/cancelar", { id: +d.quita }).then(late).catch(x => di(x.message)); else if (d.obra) { seccion("nuevo"); $("cola").hidden = true; verObra(+d.obra); } else if (d.ficha) { $("cola").hidden = true; seccion("mios"); abreMapa(d.ficha, true); } else if (d.carpeta) llama("/abrir", { id: d.carpeta }).catch(x => di(x.message)); else if (d.repite) repite(d.repite); else if (d.malla) { b.disabled = true; llama("/malla", { id: d.malla, idioma: language.files }).then(async () => { await late(); b.textContent = tr("Malla en marcha"); di(tr("La malla está en la cola"), true); }).catch(x => { b.disabled = false; di(x.message); }); } else if (d.usa) usa(mapas.find(m => m.id === d.usa)); else if (d.compara) { contra = d.compara; pintaRejilla(); $("rejilla").scrollTop = 0; } else if (d.id) abreMapa(d.id, true);
  else if (d.volver) vuelveAlArchivo();
  else if (d.recuperar) verificaMapa(mapas.find(m => m.id === d.recuperar), true);
});
$("panel").addEventListener("input", e => { const t = e.target; if (t.type === "range") { const m = TODOS[t.id.slice(2)]; S.traza = 0; errores.delete("v_" + m.k); S.f[m.k] = redondo(m, dePos(m, t.value / 1000)); sinPuestos(S.f); refresca(); conservaErrores(); pintaTemas(); preve(); } else if (t.id === "nombre") S.nombre = t.value; });
$("panel").addEventListener("change", e => {
  const t = e.target, n = t.name || ""; if (t.type === "range" || t.id === "nombre") { preve(0); if (t.type === "range") pintaPanel(); return; } if (t.id === "receta") return; if (t.id === "solo_base") return cambia(() => S.solo_base = t.checked);
  if (t.id.startsWith("extra_")) {
    const k = t.id.slice(6), valor = t.valueAsNumber;
    marca(t, Number.isInteger(valor) && valor >= 0 && valor <= +t.max ? "" : tr("Indica una cantidad entera entre 0 y ") + t.max + ".");
    if (!errores.has(t.id)) cambia(() => S.f[k] = String(valor));
    return;
  }
  if (t.id.startsWith("v_")) {
    const m = TODOS[t.id.slice(2)], x = t.valueAsNumber;
    const v = m.cien ? x / 100 : m.km2 ? x / km2() : x;
    if (!Number.isFinite(x) || v < m.min || v > m.max || m.k === "biggest" && !Number.isInteger(x)) {
      marca(t, m.k === "biggest" ? tr("El pueblo mayor requiere un número entero de casas.") :
        `${tr("Escribe un valor entre ")}${N(cara(m,m.min),2)}${tr(" y ")}${N(cara(m,m.max),2)}.`);
      return;
    }
    marca(t, "");
    return cambia(() => { S.f[m.k] = +v.toFixed(5); });
  }
  cambia(() => { if (n === "entorno") { S.entorno = t.value; S.variante = ""; if (entorno().sin.includes(S.f.caracter)) delete S.f.caracter; } else if (n === "variante") S.variante = t.value; else { const k = n.startsWith("m_") ? n.slice(2) : n; errores.delete("extra_" + k); if (t.value === "auto" || t.value === "") delete S.f[k]; else S.f[k] = t.value; } });
});
$("panel").addEventListener("keydown", e => { if (e.key === "Enter" && e.target.matches("input")) { e.preventDefault(); if (e.target.id === "receta") HACE.receta(); else e.target.blur(); } });
document.addEventListener("keydown", e => { if (!(e.ctrlKey || e.metaKey) || e.target.closest?.("input[type=text],input[type=number],input[type=search]")) return; const k = e.key.toLowerCase(); if (k === "z" || k === "y") { e.preventDefault(); salta(k === "y" || e.shiftKey ? 1 : -1); } });
$("semilla").addEventListener("change", () => {
  const t = $("semilla");
  marca(t, "");
  if (!t.validity.valid || !Number.isInteger(t.valueAsNumber)) {
    marca(t, tr("La semilla debe ser un entero de 0 a 2147483647.")); return;
  }
  di(""); cambia(() => S.semilla = t.valueAsNumber);
}); $("dado").onclick = () => { marca($("semilla"), ""); cambia(() => S.semilla = azarSemilla()); }; $("tamanos").addEventListener("change", e => cambia(() => S.tamano = +e.target.value)); $("malla").addEventListener("change", e => cambia(() => S.con_malla = e.target.checked, false));
$("taller").addEventListener("submit", async e => { e.preventDefault(); if (enfocaError() || !$("semilla").reportValidity()) return; const b = $("hacer"); b.disabled = true; try { const { id } = await llama("/generar", { ...orden(), idioma: language.files }), libre = !cola.some(j => j.estado === "en curso"); S.nombre = ""; if ($("nombre")) $("nombre").value = ""; await late(); if (libre) verObra(id); else di(tr("Puesto en la cola: empezará cuando termine el que está en marcha."), true); } catch (x) { di(x.message); } finally { b.disabled = false; } });
$("marcha").onclick = () => { const a = $("cola").hidden; $("cola").hidden = !a; $("marcha").setAttribute("aria-expanded", a); ultimo = null; };
$("ir_nuevo").onclick = () => { seccion("nuevo"); contra = null; const j = cola.find(q => q.estado === "en curso"); if (vista.tipo !== "obra" || !vista.id) j && vista.venia === j.id ? verObra(j.id) : verBoceto(); }; $("ir_mios").onclick = () => { const v = vista.tipo === "obra" ? vista.id : 0; seccion("mios"); if (vista.tipo !== "mapa" && mapas.length) abreMapa(sel && mapas.some(m => m.id === sel) ? sel : mapas[0].id).then(() => 0); vista.venia = v; };
$("filtro").onchange = $("buscar").oninput = pintaRejilla;
$("vistas").addEventListener("change", controles3D);
reducido.addEventListener("change", controles3D);
$("girar").onclick = () => { const a = $("girar").getAttribute("aria-pressed") !== "true"; $("girar").setAttribute("aria-pressed", a); guardaLocal("mapgen.girar", a ? "si" : "no"); M.gira = a; M.toca = -9; }; $("norte").onclick = () => { if (!$("plano").hidden) hojaVisor.encaja(); else M.encuadra(cenital()); };

function switchLanguage() {
  ({ CARACTER, TEMAS, TODOS, SUELTO, IDEAS, FORMA, MAR, PASOS, TRAS, BASES, sigueAjustando } = controls());
  if (!D) return;
  const draft = $("receta")?.value;
  $("apartado").innerHTML = TEMAS.map(t => `<option value="${t.id}">${H(t.t)}</option>`).join("");
  for (const [id, err] of errores) {
    const m = TODOS[id.replace(/^v_/, "")];
    if (id === "semilla") err.mensaje = tr("La semilla debe ser un entero de 0 a 2147483647.");
    else if (id === "v_biggest") err.mensaje = tr("El pueblo mayor requiere un número entero de casas.");
    else if (m) err.mensaje = tr("Escribe un valor entre ") + N(cara(m,m.min),2) + tr(" y ") + N(cara(m,m.max),2) + ".";
    else if (id.startsWith("extra_")) err.mensaje = tr("Indica una cantidad entera entre 0 y ") + (id === "extra_industria" ? 99 : 90) + ".";
  }
  di("");
  pintaTodo(); pintaFiltro(); pintaCola();
  if (draft && $("receta")) $("receta").value = draft;
  if (vista.tipo === "boceto" && V) {
    titula(localName(V.variante), tr(M.vale ? "Boceto del relieve" : "Vista 3D no disponible"));
    if (vista.result) terrainResult(vista.result);
  } else if (vista.tipo === "mapa") {
    const scroll = $("ficha").scrollTop;
    const opened = Array.from($("ficha").querySelectorAll("details"), node => node.open);
    abreMapa(vista.id, false, true);
    $("ficha").querySelectorAll("details").forEach((node,i) => { node.open = !!opened[i]; });
    $("ficha").scrollTop = scroll;
    $("plegar").textContent = tr($("ficha").hidden ? "Ver ficha" : "Ocultar ficha");
  } else if (vista.pair) {
    const options = ["diferencias","escala"].filter(id => $(id).checked);
    comparan(...vista.pair);
    for (const id of options) if (!$(id).checked) $(id).click();
  } else if (vista.replay) repite(vista.replay);
  else if (vista.tipo === "obra" && vista.id) {
    const id = vista.id;
    vista.id = null;
    verObra(id);
  }
  if (M.lab) M.rotula(M.lab);
  acomoda();
}
language.start(switchLanguage);
document.addEventListener("click", e => {
  if (!e.target.closest("#fileSettings")) $("fileSettings").open = false;
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && $("fileSettings").open) {
    $("fileSettings").open = false;
    $("fileSettings").querySelector("summary").focus();
  }
});

(async () => {
  try {
    M = new Maqueta($("maqueta"), $("rotulos")); M.alVer = c => $("aguja").style.transform = `rotate(${c.yaw}rad)`; hojaVisor = visor($("plano"), () => [$("hoja")]); $("hoja").onload = hojaVisor.encaja; new ResizeObserver(hojaVisor.redimensiona).observe($("plano")); controles3D(); M.encuadra(cenital(), 0); { const o = new ResizeObserver(acomoda); for (const i of ["mesa", "este", "obra", "ficha", "titulo", "vistas"]) o.observe($(i)); }
    if (!M.vale) di(tr("Este navegador no puede dibujar la maqueta en 3D. Los planos se siguen viendo."));
    $("maqueta").addEventListener("webglcontextlost", () => {
      controles3D(); di(tr("Vista 3D interrumpida. Puedes seguir utilizando el plano."));
    });
    $("maqueta").addEventListener("webglcontextrestored", () => {
      controles3D(); M.sucia = true; di("");
      if (vista.tipo === "mapa") abreMapa(vista.id);
      if (vista.tipo === "boceto") boceto(true);
    });
    D = await llama("/datos"); $("apartado").innerHTML = TEMAS.map(t => `<option value="${t.id}">${H(t.t)}</option>`).join("");
    S.entorno = D.entornos[0].clave; S.variante = D.entornos[0].variantes[0].nombre; S.semilla = azarSemilla();
    ultimaValida = copia(S);
    let q = null; try { q = JSON.parse(localStorage.getItem("mapgen.taller")); } catch {} if (q && q.f && typeof q.f === "object" && !Array.isArray(q.f) && D.entornos.some(e => e.clave === q.entorno && (!q.variante || e.variantes.some(v => v.nombre === q.variante))) && D.tamanos.includes(q.tamano)) S = { ...S, ...q, nombre: "" }; else { S.entorno = D.entornos[0].clave; S.variante = D.entornos[0].variantes[0].nombre; S.semilla = azarSemilla(); }
    for (const k of ["con_malla","solo_base"]) if (typeof S[k] !== "boolean") {
      S[k] = ["si","true","1"].includes(String(S[k]).toLowerCase());
    }
    sinPuestos(S.f);
    for (const k in S.f) if (k !== "caracter" && !(k in TODOS) && !(k in D.exactos) && !["suelos","remate_recto","autumn"].includes(k)) delete S.f[k];
    window.maqueta = M; late(); relee().catch(e => di(e.message));
    try {
      const v = await llama("/prevision", orden());
      pintaTodo(); aplicaPrevision(v);
    } catch (e) {
      S = copia(ultimaValida); di(tr("Se han restaurado ajustes compatibles. ") + e.message);
      pintaTodo(); preve(0);
    }
  } catch (e) { di(e.message); }
})();
