/* Prueba opcional de la interfaz con Chromium y Playwright.
   Ejecutar frente a una instancia local que muestre al menos dos mapas con plano.
   Las preferencias se prueban en perfiles desechables. No se genera ningún mapa. */
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");
const url = new URL(process.argv[2] || "http://127.0.0.1:8471");
assert(["127.0.0.1", "localhost"].includes(url.hostname));

async function comprobar(browser, sinWebGL) {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, reducedMotion: "reduce" });
  const errores = [];
  page.on("pageerror", e => errores.push(e.message));
  page.on("response", r => { if (r.status() >= 400) errores.push(r.url() + " " + r.status()); });
  if (sinWebGL) await page.addInitScript(() => {
    const normal = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (tipo, ...args) {
      return tipo === "webgl2" ? null : normal.call(this, tipo, ...args);
    };
  });

  await page.goto(url.href);
  const el = s => page.locator(s).first();
  const click = s => el(s).click();
  await click("#ir_mios");
  const tarjetas = page.locator("#rejilla button[data-id]");
  await tarjetas.nth(1).waitFor();
  await tarjetas.first().click();
  const usaPlano = () => page.waitForFunction(() => {
    const plano = document.querySelector("#plano");
    return !plano.hidden && document.querySelector("#hoja").naturalWidth > 0;
  });
  const modelo = el('[value="maqueta"]');
  if (sinWebGL) {
    await usaPlano();
    assert(await modelo.isDisabled() && await el("#girar").isDisabled());
  } else {
    await modelo.click();
    await page.evaluate(() => {
      const gl = document.querySelector("#maqueta").getContext("webgl2");
      window.pruebaContexto = gl.getExtension("WEBGL_lose_context");
      window.pruebaContexto.loseContext();
    });
    await usaPlano();
    assert(await modelo.isDisabled());
    await page.evaluate(() => window.pruebaContexto.restoreContext());
    await page.waitForFunction(() => !document.querySelector('[value="maqueta"]').disabled);
    await modelo.click();
    await click('[value="plano"]');
    await usaPlano();
  }
  await click("#norte");
  await page.waitForFunction(() => {
    const rect = id => document.getElementById(id).getBoundingClientRect();
    const r = rect("hoja");
    return r.width > 0 && r.left >= rect("mesa").left && r.right <= rect("ficha").left &&
      r.top >= rect("vistas").bottom && r.bottom <= rect("mesa").bottom;
  });
  const ancho = async () => (await el("#hoja").boundingBox()).width;
  const inicial = await ancho();
  await el("#plano").press("+");
  assert(await ancho() > inicial);
  await click("#plegar");
  assert(await el("#ficha").isHidden());
  await click("#plegar");
  await click("[data-compara]");
  await tarjetas.nth(1).click();
  await click("label:has(#diferencias)");
  await click("label:has(#escala)");
  assert(await el("#escala").isChecked());
  for (const [width, height] of [[1024,640],[390,740],[320,640],[1366,768]]) {
    await page.setViewportSize({width,height});
    await page.waitForFunction(() => {
      const fotos=[...document.querySelectorAll("#compara img")];
      return fotos.length===2 && fotos.every(t=>t.naturalWidth>0);
    });
    await page.evaluate(() => new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve()))));
    const medidas = await page.evaluate(async () => {
      const mapas=await (await fetch("/mapas")).json();
      return [...document.querySelectorAll("#compara img")].map(img=>{
        const id=new URL(img.src).searchParams.get("id");
        return img.getBoundingClientRect().width/mapas.find(m=>m.id===id).tamano;
      });
    });
    assert(Math.abs(medidas[0]-medidas[1])<0.00001);
    assert(await page.evaluate(()=>[...document.querySelectorAll(".tablaMapas tbody tr")].every(r=>r.cells.length===3&&r.cells[1].offsetTop===r.cells[2].offsetTop)));
  }
  await click("#cierra_compara");

  await click("#ir_nuevo");
  await click("#t_pueblos");
  let peticiones = [];
  await page.route("**/generar", async route=>{
    peticiones.push(route.request().postDataJSON());
    await route.fulfill({json:{id:1234}});
  });
  await el("#v_biggest").fill("32.5");
  await click("#hacer");
  assert.equal(await el("#v_biggest").inputValue(), "32.5");
  assert.equal(await el("#v_biggest").getAttribute("aria-invalid"), "true");
  await click("#t_agua");
  await click("#hacer");
  assert.equal(await el("#v_biggest").inputValue(), "32.5");
  await el("#v_biggest").fill("64");
  await el("#v_biggest").press("Tab");
  await page.waitForFunction(()=>JSON.parse(localStorage.getItem("mapgen.taller")).f.biggest===64);
  assert(await el("[data-hace=deshacer]").isEnabled());
  await click("[data-hace=deshacer]");
  await click("[data-hace=rehacer]");
  assert.equal(await el("#v_biggest").inputValue(), "64");
  await el("#semilla").fill("9999999999");
  await el("#semilla").press("Tab");
  assert.equal(await el("#semilla").inputValue(), "9999999999");
  assert(!await el("#semilla").evaluate(e => e.validity.valid));
  await page.setViewportSize({width:320,height:640});
  if (await el("#semilla").isHidden()) await click("#despliega");
  await click("#despliega");
  await click("#hacer");
  assert(await el("#semilla").isVisible());
  assert.equal(await el("#semilla").inputValue(),"9999999999");
  assert.deepEqual(peticiones, []);
  await el("#semilla").fill("14");
  await el("#semilla").press("Tab");
  for (const [width, height] of [[1024, 640], [320, 640]]) {
    await page.setViewportSize({ width, height });
    await el("#apartado").selectOption("agua");
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  assert.deepEqual(errores, []);
  await page.close();
}

async function recetas(browser) {
  // Datos de la ficha controlados. La solicitud se detiene antes de que llegue a la cola.
  const p = await browser.newPage({viewport:{width:1366,height:768}, reducedMotion:"reduce"});
  const pedidos=[], errores=[];
  const click=s=>p.locator(s).first().click();
  p.on("pageerror", e=>errores.push(e.message));
  await p.route("**/datos", async r=>{
    const respuesta=await r.fetch(), d=await respuesta.json();
    d.sin_malla="";
    await r.fulfill({response:respuesta,json:d});
  });
  await p.route("**/mapas", async r=>{
    const respuesta=await r.fetch(), filas=await respuesta.json();
    const m=filas[0];
    Object.assign(m,{entorno:"templado", variante:"bocage costero", tamano:2048,
      semilla:3, semilla_efectiva:17, traza:4, modo_malla:"no", version_receta:1,
      fijado:{industria:"2",nuclei_km2:1,ways:5,scattered:3}});
    m.resumen.pedido=Object.entries(m.fijado).map(([que,valor])=>({que,valor,hecho:null}));
    await r.fulfill({response:respuesta,json:filas});
  });
  await p.route("**/generar", async r=>{
    pedidos.push(r.request().postDataJSON());
    await r.fulfill({json:{id:1234}});
  });
  await p.goto(url.href);
  await p.waitForSelector("#t_pueblos");
  const cifras=[];
  for(const lado of ["2048","4096","10240"]){
    await click("#ir_nuevo");
    await click('label:has([name=tamano][value="'+lado+'"])');
    await click("#ir_mios");
    await click("#rejilla [data-id]");
    cifras.push(await p.locator("#ficha .pedido").innerText());
  }
  assert.equal(new Set(cifras).size,1);
  assert.match(cifras[0],/km²/);
  await click("[data-usa]");
  await click("#t_obras");
  assert.equal(await p.locator("#semilla").inputValue(),"17");
  assert.equal(await p.locator("[name=m_industria]:checked").inputValue(),"2");
  await click("label:has(#malla)");
  await click("#hacer");
  await p.waitForFunction(()=>JSON.parse(localStorage.getItem("mapgen.taller")).con_malla===true);
  await p.locator("#hacer:enabled").waitFor();
  assert.equal(pedidos.length,1);
  assert.equal(pedidos[0].traza,4);
  assert.equal(pedidos[0].fijar.industria,"2");
  assert.equal(pedidos[0].malla,true);
  await p.setViewportSize({width:320,height:640});
  await click("#ir_mios");
  await click("#rejilla [data-id]");
  await p.waitForFunction(()=>document.activeElement?.id==="mesa" && scrollY<120);
  await click(".volverArchivo");
  assert(await p.locator("#rejilla [data-id]").first().evaluate(b=>b===document.activeElement));
  assert.deepEqual(errores,[]);
  await p.close();
}

(async () => {
  const browser = await chromium.launch({ args: ["--enable-unsafe-swiftshader"] });
  try {
    await comprobar(browser, false);
    await comprobar(browser, true);
    await recetas(browser);
    console.log("Plano, WebGL, comparador, teclado y mandos correctos.");
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
