'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// Exercise the real browser handlers with a minimal DOM and controllable API replies.
const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    const classes = new Set();
    const handlers = {};
    elements.set(id, {
      value: '', textContent: '', handlers,
      classList: {
        toggle(name, on) { if (on) classes.add(name); else classes.delete(name); },
        contains(name) { return classes.has(name); },
      },
      addEventListener(name, fn) { handlers[name] = fn; },
    });
  }
  return elements.get(id);
}
let reply;
const context = vm.createContext({
  document: {getElementById: element, querySelectorAll() { return []; }},
  window: {addEventListener() {}},
  sessionStorage: {getItem() { return null; }, setItem() {}, removeItem() {}},
  setInterval() {}, clearInterval() {},
  fetch: (url, ...args) => url === '/unit-names.json'
    ? Promise.resolve({ok: true, json: async () => ({})}) : reply(url, ...args),
  Intl, Number, Math, Date, JSON, Set, String, Error,
});
vm.runInContext(fs.readFileSync(path.join(__dirname, '../autonomind/web/center.js'), 'utf8'), context);
const evaluate = code => vm.runInContext(code, context);
const api = element('connection');
const llm = element('llm-badge');

(async () => {
  evaluate('setApiConnection(true)');
  assert.equal(api.textContent, 'API: подключён');
  assert(api.classList.contains('is-ok'));

  reply = async () => ({ok: true, json: async () => ({metrics: {latency_ms: 42}})});
  await evaluate("llmOperation('probe')");
  assert.equal(llm.textContent, 'LLM: проверена');
  assert(llm.classList.contains('is-ok'));

  element('llm-url').handlers.input();
  assert.equal(llm.textContent, 'LLM: не проверена');
  assert(!llm.classList.contains('is-ok'));

  let finish;
  reply = () => new Promise(resolve => { finish = resolve; });
  const pending = evaluate("llmOperation('probe')");
  element('llm-model').handlers.change();
  finish({ok: true, json: async () => ({metrics: {latency_ms: 42}})});
  await pending;
  assert.equal(llm.textContent, 'LLM: не проверена');
  assert(!llm.classList.contains('is-ok'));

  reply = async () => ({ok: false, status: 503, json: async () => ({error: 'unavailable'})});
  await evaluate("llmOperation('probe')");
  assert(llm.classList.contains('is-error'));
  assert(!llm.classList.contains('is-ok'));

  reply = async () => ({ok: true, json: async () => ({metrics: {latency_ms: 42}})});
  await evaluate("llmOperation('probe')");
  evaluate('setApiConnection(false)');
  assert(api.classList.contains('is-error'));
  assert(!api.classList.contains('is-ok'));
  assert.equal(llm.textContent, 'LLM: не проверена');
  assert(!llm.classList.contains('is-ok'));

  element('scenario-select').value = 'first-battle';
  element('scenario-select').handlers.change();
  assert.equal(element('ticks').value, 480);
  assert.equal(element('until-game-over-row').hidden, false);
  element('until-game-over').checked = true;
  element('until-game-over').handlers.change();
  assert.equal(element('ticks').disabled, true);
  assert.equal(element('chunks').disabled, true);
  element('scenario-select').value = 'survival-defense';
  element('scenario-select').handlers.change();
  assert.equal(element('until-game-over-row').hidden, false);
  element('scenario-select').value = 'default';
  element('scenario-select').handlers.change();
  assert.equal(element('until-game-over-row').hidden, true);
  assert.equal(element('until-game-over').checked, false);
  assert.equal(element('ticks').disabled, false);
  console.log('Status badge transitions: OK');
})().catch(error => { console.error(error); process.exitCode = 1; });
