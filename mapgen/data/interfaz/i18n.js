/* Source strings are Spanish. Translate display values only. Keep the recipe,
 * IDs, user-entered names and engine resource paths unchanged. */
"use strict";
window.MapgenLocale = (() => {
  const settings = /* SETTINGS */ {};
  const english = /* ENGLISH */ {};
  const valid = value => ["es", "en"].includes(value) ? value : "";
  function read(name) {
    try { return localStorage.getItem("mapgen." + name); } catch { return ""; }
  }
  function save(name, value) {
    // A launcher may supply an initial preference. Keep reloads in sync.
    const url = new URL(location.href);
    const key = name === "language" ? "lang" : "files";
    if (url.protocol !== "file:" && url.searchParams.has(key)) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
      history.replaceState(history.state, "", url);
    }
    try { localStorage.setItem("mapgen." + name, value); } catch { /* private browsing */ }
  }
  const query = new URLSearchParams(location.search);
  const preferred = valid(query.get("lang")) || valid(document.documentElement.dataset.language);
  let lang = preferred || valid(read("language")) || (/^es\b/i.test(navigator.language) ? "es" : "en");
  let files = valid(query.get("files")) || valid(read("files"));
  const translate = text => typeof text === "string" && Object.hasOwn(english, text) ? english[text] : text;
  const tr = text => lang === "en" ? translate(text) : text;
  // Match complete messages with numbered placeholders. Never translate HTML,
  // user input, file names or recipe values by substring.
  const patterns = Object.entries(english).filter(([key]) => key.includes("{0}")).map(([key, target]) => {
    const parts = key.split(/\{\d+\}/g).map(s => s.replace(/[.*+?^${}()|[\]\\]/g, c => "\\" + c));
    return [new RegExp("^" + parts.join("(.+?)") + "$"), target, settings.slots[key]];
  });
  function message(text) {
    if (lang !== "en" || !text || typeof text !== "string") return text;
    if (Object.hasOwn(english, text)) return translate(text);
    for (const [pattern, target, slot] of patterns) {
      const match = pattern.exec(text);
      if (!match) continue;
      if (slot !== undefined && Object.hasOwn(settings.keys, match[slot + 1])) {
        match[slot + 1] = settings.keys[match[slot + 1]];
      }
      return target.replace(/\{(\d+)\}/g, (_, i) => match[+i + 1]);
    }
    return text;
  }
  const labels = [];
  function apply() {
    document.documentElement.lang = lang;
    for (const [node, attribute, original] of labels) {
      if (attribute) node.setAttribute(attribute, tr(original));
      else node.textContent = tr(original);
    }
    const selector = document.getElementById("language");
    if (selector) selector.value = lang;
    const hint = document.getElementById("fileHint");
    if (hint) applyHint();
  }
  function applyHint() {
    document.getElementById("fileHint").textContent = (files || lang).toUpperCase();
  }
  function start(change) {
    // Capture only the template, before rendering dynamic data or user content.
    for (const el of document.querySelectorAll("[data-i18n]")) {
      for (const node of el.childNodes) {
        if (node.nodeType === Node.TEXT_NODE && node.textContent.trim()) labels.push([node, null, node.textContent]);
      }
    }
    for (const attr of ["aria-label","placeholder","title"]) {
      for (const el of document.querySelectorAll("[" + attr + "]")) labels.push([el, attr, el.getAttribute(attr)]);
    }
    const selector = document.getElementById("language");
    selector.onchange = () => {
      lang = valid(selector.value) || lang;
      save("language", lang);
      apply();
      change();
    };
    const mode = document.getElementById("fileLanguage");
    if (mode) {
      mode.value = files;
      mode.onchange = () => { files = valid(mode.value); save("files", files); applyHint(); };
    }
    apply();
  }
  return { tr, translate, message, start, get lang() { return lang; }, get files() { return files || lang; },
    get locale() { return lang === "en" ? "en-GB" : "es-ES"; } };
})();
