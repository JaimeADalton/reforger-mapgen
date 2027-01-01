"use strict";
(() => {
  const language = window.MapgenLocale, { tr } = language;
  const $ = id => document.getElementById(id);
  const d = JSON.parse($("informe").textContent), L = d.lado, mapa = $("mapa");
  const colores = {vía:"#e3dcb6", senda:"#9cb9ae", puente:"#70e2ff", pasarela:"#70e2ff",
                   atención:"#ff996d", normal:"#81e5b3", visita:"#f8dc73"};
  const n = x => x.toLocaleString(language.locale, {maximumFractionDigits:1});
  const xy = p => "X "+n(p.x)+"   Z "+n(p.z);
  function labels() {
  const perfiles = {Soldiers:tr("Soldados"), BTRlike:tr("Vehículos")};
  const grupos = {avisos:tr("Por revisar"), destinos:tr("Destinos"), cruces:tr("Puentes"), sectores:tr("Sectores"),
                  edificios:tr("Edificios"), paradas:tr("Inspección visual")};
  const indicaciones = {
    avisos:tr("Indicios para comprobar en el juego. Una ausencia de cobertura puede ser deliberada."),
    destinos:tr("Se marca el centro del destino y se indica el acceso más próximo al sector principal, cuando lo hay."),
    cruces:tr("Paso local por el tablero y posible alternativa al cortar la sección central."),
    sectores:tr("Un punto representativo de cada superficie conectada de al menos una hectárea."),
    edificios:tr("Perímetro exterior de las piezas catalogadas como edificios. Incluye anexos y estructuras auxiliares."),
    paradas:tr("Recorre estos encuadres a pie. El rumbo se mide desde el norte en sentido horario. Comprueba el suelo, la escala y la profundidad de la escena.")
  };
  return { perfiles, grupos, indicaciones };
  }
  let { perfiles, grupos, indicaciones } = labels();
  let perfil = d.perfiles.Soldiers ? "Soldiers" : "", grupo = perfil ? "avisos" : "paradas";
  let punto = null, zoom = 1, cx = L/2, cy = L/2, arrastre;
  function crea(tag, texto, padre) {
    const e = document.createElement(tag); e.textContent = texto; padre.append(e); return e;
  }
  function dibujo(tag, attrs, padre = mapa) {
    const e = document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
    padre.append(e); return e;
  }
  function vista() {
    const r = L/zoom/2;
    cx = Math.max(r,Math.min(L-r,cx)); cy = Math.max(r,Math.min(L-r,cy));
    mapa.setAttribute("viewBox",[cx-r,cy-r,r*2,r*2].join(" "));
    for(const c of mapa.querySelectorAll("circle")) c.setAttribute("r",L/zoom*(c.dataset.foco ? .016 : .008));
    $("menos").disabled = zoom === 1; $("mas").disabled = zoom === 32;
  }
  function coordenadas(e) {
    const p = new DOMPoint(e.clientX,e.clientY).matrixTransform(mapa.getScreenCTM().inverse());
    return {x:p.x,z:L-p.y};
  }
  $("mas").onclick = () => {zoom = Math.min(32,zoom*2); vista();};
  $("menos").onclick = () => {zoom = Math.max(1,zoom/2); vista();};
  $("todo").onclick = () => {zoom = 1; vista();};
  mapa.onpointerdown = e => {
    if (e.target.closest("[data-marca]")) return;
    mapa.setPointerCapture(e.pointerId); arrastre = coordenadas(e);
  };
  mapa.onpointermove = e => {
    const p = coordenadas(e);
    if (arrastre) {cx += arrastre.x-p.x; cy += p.z-arrastre.z; vista();}
    if (p.x>=0 && p.z>=0 && p.x<=L && p.z<=L) $("coord").textContent = "N ↑  "+xy(p);
  };
  mapa.onpointerup = mapa.onpointercancel = mapa.onlostpointercapture = () => {arrastre=null;};
  function detalle(v,i) {
    const via = v.via ? tr(" · nº ")+v.via : "";
    switch(grupo) {
      case "avisos": {
        const pistas = [tr(v.nombre)];
        if (v.tablero_m != null) pistas.push(tr("Tablero de ")+n(v.tablero_m)+" m");
        if (v.borde_m != null && v.borde_m < 6) pistas.push(tr("Borde a ")+n(v.borde_m)+" m");
        if (v.desnivel_12m != null) pistas.push(tr("Desnivel lateral de ")+n(v.desnivel_12m)+tr(" m en 12 m"));
        if (v.margenes_m) {
          const alturas = v.margenes_m.map(a => (a>0?"+":"")+n(a)+" m");
          pistas.push(tr("Izq. ")+alturas[0]+tr(" · Der. ")+alturas[1]);
        }
        if (v.sin_tesela?.length) pistas.push(tr("Sin tesela en ")+v.sin_tesela.map(q=>"("+q.join(", ")+")").join(", "));
        return [tr(v.tipo)+via+(v.metros?" · "+n(v.metros)+" m":""), pistas.filter(Boolean).join(" · "), true];
      }
      case "destinos":return [tr(v.nombre)+" · "+tr(v.tipo),v.principal?tr("Acceso en ")+xy(v.acceso):v.acceso?tr("Otro sector"):tr("Sin acceso cercano"),!v.principal];
      case "cruces":return [tr("Cruce nº ")+v.id,v.paso ? (v.desvio===null?tr("Desvío indeterminado"):v.desvio?tr("Con desvío"):tr("Sin desvío detectado")):tr("Paso sin confirmar"),!v.paso || v.desvio===false];
      case "sectores":return [i?tr("Sector ")+(i+1):tr("Sector principal"),n(v.m2/10000)+" ha",i!==0];
      case "edificios":return [v.modelo,tr(v.estado),v.estado!=="principal"];
      case "paradas":return [(i+1)+". "+tr(v.motivo),tr("Rumbo ")+v.rumbo+"°",false];
    }
  }
  function lista() {
    const p = d.perfiles[perfil], elementos = grupo==="paradas"?d.paradas:p[grupo];
    $("lista").replaceChildren(); $("explica").textContent=indicaciones[grupo]; $("grupo").value=grupo;
    $("recuento").textContent=n(elementos.length)+(elementos.length===1?tr(" punto"):tr(" puntos"));
    mapa.replaceChildren();
    dibujo("image",{href:d.relieve,width:L,height:L});
    for(const v of d.trazas) {
      if(perfil==="BTRlike" && ["senda","pasarela"].includes(v.tipo)) continue;
      dibujo("polyline",{points:v.puntos.map(([x,z])=>x+","+(L-z)).join(" "),fill:"none",stroke:colores[v.tipo],
        "vector-effect":"non-scaling-stroke","stroke-width":v.tipo==="vía"?1.5:v.tipo==="senda" ? .8 : 3,
        "stroke-dasharray":v.tipo==="senda"?"3 3":"none"});
    }
    const edificios = d.perfiles.Soldiers?.edificios || [];
    if(grupo!=="edificios") dibujo("path",{d:edificios.map(q=>"M"+q.x+" "+(L-q.z)+" l.01 0").join(" "),
      "stroke-width":5, "stroke-linecap":"square", stroke:"#e7e4c6",opacity:".48"});
    const pares = [];
    function centra(i) {
      if(punto!==null) pares[punto][0].setAttribute("aria-pressed","false");
      punto=i;
      const [b,v]=pares[i]; b.setAttribute("aria-pressed","true");
      b.scrollIntoView({block:"nearest"});
      mapa.querySelector("[data-foco]")?.remove();
      dibujo("circle",{cx:v.x,cy:L-v.z,fill:"none",stroke:"white","stroke-width":2,
        "vector-effect":"non-scaling-stroke","data-foco":"1","pointer-events":"none"});
      cx=v.x; cy=L-v.z; zoom=8; $("coord").textContent="N ↑  "+xy(v); vista();
    }
    punto=null;
    elementos.forEach((v,i) => {
      const [a,t,riesgo]=detalle(v,i);
      const b=crea("button","",$("lista")); b.setAttribute("aria-pressed","false");
      crea("b",a,b); crea("small",(t?t+" · ":"")+xy(v),b);
      pares.push([b,v]);
      const color=grupo==="paradas"?colores.visita:riesgo?colores.atención:colores.normal;
      if(v.inicio) dibujo("line",{x1:v.inicio.x,y1:L-v.inicio.z,x2:v.fin.x,y2:L-v.fin.z,
        stroke:color,"stroke-width":4,"vector-effect":"non-scaling-stroke"});
      const c=dibujo("circle",{cx:v.x,cy:L-v.z,fill:color,stroke:"#122d27","stroke-width":1.2,
        "vector-effect":"non-scaling-stroke","data-marca":i,style:"cursor:pointer"});
      dibujo("title",{},c).textContent=a+" · "+xy(v);
      b.onclick=c.onclick=()=>centra(i);
    });
    if(!elementos.length) crea("p",tr("No hay puntos en esta categoría."),$("lista"));
    $("lista").scrollTop=0; zoom=1; $("coord").textContent=tr("N ↑  X · Z  /  metros"); vista();
  }
  function pinta() {
    const p=d.perfiles[perfil];
    $("datos").replaceChildren(); $("grupo").replaceChildren();
    for(const [k,v] of Object.entries(grupos)) {
      if(k!=="paradas" && (!p || (k==="edificios" && perfil==="BTRlike"))) continue;
      crea("option",v,$("grupo")).value=k;
    }
    if(!Array.from($("grupo").options).some(x=>x.value===grupo)) grupo="avisos";
    for(const b of $("nav").children) b.setAttribute("aria-pressed",b.dataset.perfil===perfil);
    function dato(t,v) {const f=crea("div","",$("datos"));crea("small",t,f);crea("strong",v,f);}
    if(p) {
      const suma=k=>p.rutas.reduce((a,v)=>a+v[k],0);
      $("nota").hidden=!d.motor.avisos.length;
      $("nota").textContent=d.motor.avisos.map(v=>[tr(v.tipo),tr(v.capa),v.hoja!=null?tr("hoja ")+v.hoja:"",v.entidades?v.entidades+tr(" entidades"):""].filter(Boolean).join(" · ")).join(" / ");
      dato(tr("Red analizada"),n(suma("metros")/1000)+" km");
      dato(tr("Muestras con cobertura"),suma("muestras")?n(100*suma("cubiertas")/suma("muestras"))+" %":tr("Sin vías"));
      dato(tr("Sector principal"),n(100*p.principal_m2/p.m2)+" %");
      dato(tr("Destinos conectados"),p.destinos.filter(x=>x.principal).length+" / "+p.destinos.length);
    } else {
      $("datos").hidden=true; $("datos").style.display="none"; $("nota").hidden=false;
      $("nota").textContent=tr("Malla ")+tr(d.malla)+tr(". Transitabilidad sin evaluar. Se muestran el trazado y las paradas de inspección.");
    }
    lista();
  }
  function render() {
  ({ perfiles, grupos, indicaciones } = labels());
  $("nav").replaceChildren(); $("leyenda").replaceChildren();
  document.title=d.mapa+tr(" · Transitabilidad"); $("titulo").textContent=d.mapa;
  $("meta").textContent=tr(d.variante)+" · "+n(L)+tr(" m · Semilla ")+d.semilla+(d.motor?" · Workbench "+d.motor.version+" · "+d.motor.avisos.length+(d.motor.avisos.length===1?tr(" aviso del motor"):tr(" avisos del motor")):"");
  for(const [k,t] of Object.entries(perfiles)) if(d.perfiles[k]) {
    const b=crea("button",t,$("nav")); b.dataset.perfil=k; b.onclick=()=>{perfil=k;pinta();};
  }
  for(const [k,t] of Object.entries({vía:tr("Calzada"),senda:tr("Senda"),puente:tr("Cruce"),normal:tr("Conectado"),atención:tr("Revisar"),visita:tr("Visita")})){
    const e=crea("span",t,$("leyenda")); const i=document.createElement("i"); i.style.background=colores[k];e.prepend(i);
  }
  $("grupo").onchange=()=>{grupo=$("grupo").value;lista();};
  const view = {cx, cy, zoom, punto};
  pinta();
  if (view.punto !== null) $("lista").children[view.punto]?.click();
  ({cx, cy, zoom} = view);
  vista();
  }
  language.start(render);
  render();
})();
