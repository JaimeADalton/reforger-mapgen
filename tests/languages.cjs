/* Run against a local app containing at least two maps. This test never submits
   a generation job. Playwright profiles and language choices are temporary. */
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");
const url = new URL(process.argv[2] || "http://127.0.0.1:8471");
assert(["127.0.0.1", "localhost"].includes(url.hostname));

async function check(browser, locale) {
  const page = await browser.newPage({locale, viewport:{width:1440,height:840}, reducedMotion:"reduce"});
  const errors = [], requests = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("response", r => { if (r.status() >= 400) errors.push(r.url()); });
  await page.route("**/generar", async route => {
    requests.push(route.request().postDataJSON());
    await route.fulfill({ json:{id:12345} });
  });
  const click = selector => page.locator(selector).first().click();
  const select = lang => page.selectOption("#language", lang);
  const controls = () => page.locator("#panel input").evaluateAll(nodes =>
    nodes.map(n => [n.id, n.name, n.value, n.checked, n.disabled]));
  await page.goto(url.href);
  await page.waitForSelector("#t_paisaje");
  assert.equal(await page.locator("html").getAttribute("lang"), locale.slice(0,2));
  await select("en");
  assert.equal(await page.title(), "Map Generator");
  assert.equal(await page.locator("#hacer").textContent(), "Generate map");
  assert.equal(await page.locator("#fileHint").textContent(), "EN");
  await click("#fileSettings summary");
  await page.selectOption("#fileLanguage", "es");
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("#fileHint").textContent(), "ES");
  const parts = await page.locator("#temas button").evaluateAll(nodes => nodes.map(n => n.id));
  assert.equal(parts.length, 8);
  for (const id of parts) {
    await click("#"+id);
    const before = await controls();
    const label = await page.locator("#panel h2").textContent();
    await select("es");
    assert.notEqual(await page.locator("#panel h2").textContent(), label);
    assert.deepEqual(await controls(), before);
    await select("en");
    assert.deepEqual(await controls(), before);
  }
  const seed = await page.locator("#semilla").inputValue();
  await page.fill("#nombre", "Bosque");
  await select("es");
  assert.equal(await page.locator("#nombre").inputValue(), "Bosque");
  await select("en");
  await click("#hacer");
  await page.waitForSelector("#hacer:enabled");
  assert.equal(requests.length, 1);
  assert.equal(requests[0].nombre, "Bosque");
  assert.equal(requests[0].idioma, "es");
  assert.equal(requests[0].semilla, +seed);
  await click("#ir_mios");
  const cards = page.locator("#rejilla [data-id]");
  await cards.nth(1).waitFor();
  await cards.first().click();
  await page.waitForSelector("#datosMapa");
  const name = await page.locator("#ficha h2").textContent();
  await select("es");
  assert.equal(await page.locator("#ficha h2").textContent(), name);
  assert.equal(await page.locator("#transitabilidad").textContent(), "Transitabilidad ↗");
  await click("[data-compara]");
  await cards.nth(1).click();
  await click("label:has(#escala)");
  await select("en");
  assert(await page.locator("#escala").isChecked());
  assert.equal(await page.locator("#cierra_compara").textContent(), "Close comparison");
  await click("#ir_nuevo");
  await click("#t_pueblos");
  await page.fill("#v_biggest","32.5");
  await page.locator("#v_biggest").press("Tab");
  await select("es");
  assert.match(await page.locator("#v_biggest").evaluate(e => e.validationMessage), /entero/);
  await select("en");
  assert.match(await page.locator("#v_biggest").evaluate(e => e.validationMessage), /whole number/);
  assert.equal(await page.locator("#v_biggest").inputValue(), "32.5");
  for (const width of [1440,1181,1024,840,780,390,320]) {
    await page.setViewportSize({width,height:800});
    for (const lang of ["es","en"]) {
      await select(lang);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), lang+" "+width);
      assert(await page.evaluate(() => [...document.querySelectorAll("#temas button")].every(
        el => !el.clientWidth || el.scrollWidth <= el.clientWidth+1)), lang+" section "+width);
    }
  }
  await page.reload();
  await page.waitForSelector("#panel h2");
  assert.equal(await page.locator("#fileHint").textContent(), "ES");
  assert.equal(await page.locator("#language").inputValue(), "en");
  await page.goto(new URL("?lang=es&files=en", url).href);
  await page.waitForSelector("#panel h2");
  assert.equal(await page.locator("#language").inputValue(), "es");
  await select("en");
  await click("#fileSettings summary");
  await page.selectOption("#fileLanguage", "es");
  await page.reload();
  await page.waitForSelector("#panel h2");
  assert.equal(await page.locator("#language").inputValue(), "en");
  assert.equal(await page.locator("#fileHint").textContent(), "ES");
  const translated = await page.evaluate(() => MapgenLocale.message("Con 12 m de desnivel esa forma apenas se notará."));
  assert.equal(translated, "An elevation range of 12 m will barely show this landform.");
  assert.equal(await page.evaluate(() => MapgenLocale.message("«valles» no vale para «valles»")),
    "“valles” is not valid for “valleys”");
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({ args: ["--enable-unsafe-swiftshader"] });
  try {
    await check(browser,"es-ES");
    await check(browser,"en-GB");
    console.log("Language switching, map settings, details, comparison and file names passed.");
  } finally { await browser.close(); }
})().catch(err => { console.error(err); process.exitCode = 1; });
