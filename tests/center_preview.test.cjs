// Run with: node --test tests/center_preview.test.cjs
// Executes the actual center.js in a VM with a minimal DOM/canvas and fake API.
// In particular, terrain requests complete only when the test releases them.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const source = fs.readFileSync(path.join(__dirname, '../autonomind/web/center.js'), 'utf8');
const terrain = name => ({name, width: 128, height: 128, cell: 64, sea: 10,
  cells_x: 2, cells_z: 2, heights: [10, 20, 30, 40]});
const response = (data, status = 200) => ({ok: status < 400, status, json: async () => data});
const tick = () => new Promise(resolve => setImmediate(resolve));

async function setup() {
  const elements = new Map(), pending = [], posts = [];
  let maps = ['Canal Crossing', 'Acid Pools', 'Acid Foursome'];
  let status = {state: 'idle', run: null};
  function element() {
    const listeners = {};
    return {
      value: '', textContent: '', disabled: false, hidden: false, style: {}, options: [],
      classList: {toggle() {}, add() {}, remove() {}},
      addEventListener(type, fn) { listeners[type] = fn; },
      dispatch(type) { return listeners[type]({preventDefault() {}}); },
      replaceChildren() { this.options = []; },
      append(...children) { this.options.push(...children); },
      setAttribute() {}, setCustomValidity() {},
      getContext() {
        return {
          createImageData: (w, h) => ({data: new Uint8ClampedArray(w * h * 4)}),
          putImageData() {}, clearRect() {}, fillRect() {}, drawImage() {},
          beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, arc() {}, fill() {},
        };
      },
    };
  }
  const el = id => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const ctx = vm.createContext({
    document: {getElementById: el, createElement: element, querySelectorAll: () => []},
    window: {addEventListener() {}},
    sessionStorage: {getItem: () => null, setItem() {}, removeItem() {}},
    crypto: {randomUUID: () => 'offline-test'},
    setInterval() {}, clearInterval() {},
    fetch(url, opts = {}) {
      const parsed = new URL(url, 'http://offline.test');
      if (parsed.pathname === '/api/v1/maps/terrain') {
        return new Promise(resolve => pending.push({
          name: parsed.searchParams.get('name'), resolve,
        }));
      }
      if (parsed.pathname === '/api/v1/maps') return Promise.resolve(response({maps}));
      if (parsed.pathname === '/api/v1/status') return Promise.resolve(response(status));
      if (parsed.pathname === '/api/v1/runs') {
        if (opts.method === 'POST') {
          posts.push(opts.body);
          return Promise.resolve(response({error: 'Offline test: no start'}, 400));
        }
        return Promise.resolve(response({runs: [{request_id: 'archive-one'}, {request_id: 'archive-two'}]}));
      }
      if (parsed.pathname === '/api/v1/history') {
        const first = parsed.searchParams.get('run_id') === 'archive-one';
        const name = first ? 'Archive One' : 'Archive Two';
        const observations = parsed.searchParams.get('after') === '0' ? [
          {seq: 1, observation: {tick: first ? 100 : 200, player: 1, units: [],
            sight: {w: 2, h: 2, cell: 64, rle: [[4, 1]]}}}
        ] : [];
        return Promise.resolve(response({map_name: name, terrain: terrain(name), observations, has_more: false}));
      }
      if (parsed.pathname === '/api/v1/llm/profile') return Promise.resolve(response({
        base_url: 'http://offline.test', model: 'offline', timeout: 30, interval_ticks: 30, valid_ticks: 60, version: 1,
      }));
      if (parsed.pathname === '/unit-names.json') return Promise.resolve(response({}));
      throw new Error('Unexpected request: ' + url);
    },
  });
  const run = script => vm.runInContext(script, ctx);
  run(source);
  run("token = 'offline-test'");
  await run('refresh()');
  await tick();
  assert.match(el('terrain-status').textContent, /Archive One/);
  assert.equal(el('run-button').disabled, false);
  return {
    el, run, posts,
    start(name = 'Acid Pools') {
      el('map-name').value = name;
      el('map-name').dispatch('change');
      assert.equal(pending.length, 1);
      assert.equal(el('map-name').disabled, true);
    },
    async release(error = false, expectEnabled = true) {
      const request = pending.shift();
      assert.ok(request);
      request.resolve(error ? response({error: 'obsolete preview error'}, 500) : response(terrain(request.name)));
      await tick();
      if (expectEnabled) assert.equal(el('map-name').disabled, false);
    },
    async selectArchive() {
      el('history-run').value = 'archive-two';
      el('history-run').dispatch('change');
      await tick();
      assert.match(el('terrain-status').textContent, /Archive Two/);
      assert.equal(el('map-tick').textContent, 'ТИК: 200');
    },
    replaceMaps(value) { maps = value; return run('loadMaps(true)'); },
    setStatus(value) { status = value; return run('refresh()'); },
  };
}

test('late successful preview cannot cover a selected archive', async () => {
  const ui = await setup();
  ui.start();
  await ui.selectArchive();
  await ui.release();
  assert.equal(ui.el('history-run').value, 'archive-two');
  assert.match(ui.el('terrain-status').textContent, /Archive Two/);
  assert.equal(ui.el('map-tick').textContent, 'ТИК: 200');
});

test('late failed preview cannot replace the archive or its message', async () => {
  const ui = await setup();
  ui.start();
  await ui.selectArchive();
  await ui.release(true);
  assert.match(ui.el('terrain-status').textContent, /Archive Two/);
  assert.doesNotMatch(ui.el('message').textContent, /obsolete preview error/);
});

test('Start and direct form submission stay blocked until the request settles', async () => {
  const ui = await setup();
  ui.start();
  assert.equal(ui.el('run-button').disabled, true);
  await ui.el('run-form').dispatch('submit');
  assert.deepEqual(ui.posts, []);
  await ui.selectArchive();
  assert.equal(ui.el('run-button').disabled, true);
  await ui.release();
  assert.equal(ui.el('run-button').disabled, false);
});

test('an uninterrupted preview still renders and unlocks Start', async () => {
  const ui = await setup();
  ui.start();
  await ui.release();
  assert.match(ui.el('terrain-status').textContent, /Превью рельефа: Acid Pools/);
  assert.equal(ui.el('map-tick').textContent, 'ТИК: превью карты');
  assert.equal(ui.el('map-empty').hidden, true);
  assert.equal(ui.el('run-button').disabled, false);
});

test('refresh replacing the selected map invalidates its outstanding preview', async () => {
  const ui = await setup();
  ui.start();
  await ui.replaceMaps(['Canal Crossing', 'Acid Foursome']);
  assert.equal(ui.el('map-name').value, 'Canal Crossing');
  assert.equal(ui.el('run-button').disabled, true);
  await ui.release();
  assert.match(ui.el('terrain-status').textContent, /Archive One/);
  assert.equal(ui.el('run-button').disabled, false);
});

test('a current preview error unlocks Start and reports failure', async () => {
  const ui = await setup();
  ui.start();
  await ui.release(true);
  assert.match(ui.el('terrain-status').textContent, /Не удалось загрузить рельеф/);
  assert.equal(ui.el('run-button').disabled, false);
});

test('a running status invalidates the response even if the match ends first', async () => {
  const ui = await setup();
  ui.start();
  await ui.setStatus({state: 'running', run: null});
  assert.equal(ui.el('run-button').disabled, true);
  await ui.setStatus({state: 'idle', run: null});
  assert.equal(ui.el('run-button').disabled, true);
  await ui.release();
  assert.match(ui.el('terrain-status').textContent, /Archive One/);
  assert.equal(ui.el('run-button').disabled, false);
});
