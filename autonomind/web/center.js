'use strict';

const el = id => document.getElementById(id);
const text = (id, value) => { el(id).textContent = value === undefined || value === null ? '—' : String(value); };
const number = value => typeof value === 'number' && Number.isFinite(value) ? new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 1}).format(value) : '—';
const states = {idle: 'Ожидание', running: 'Выполняется', completed: 'Завершён', failed: 'Ошибка', stopped: 'Остановлен'};
let token = sessionStorage.getItem('autonomind-token') || '';
let pending = null;
try { pending = JSON.parse(sessionStorage.getItem('autonomind-pending') || 'null'); } catch { sessionStorage.removeItem('autonomind-pending'); }
let connected = false;
let running = false;
let polling = false;
let posting = false;
let errorUntil = 0;

function notice(message, error = false) {
  if (!error && Date.now() < errorUntil) return;
  if (error) errorUntil = Date.now() + 6000;
  text('message', message);
  el('message').classList.toggle('error', error);
}
function buttons() {
  el('run-button').disabled = !connected || running || posting;
  el('run-button').textContent = pending ? 'Повторить запрос' : 'Запустить';
  el('stop-button').disabled = !connected || !running || posting;
}
async function request(path, method = 'GET', body) {
  const options = {method, headers: {'X-Autonomind-Token': token}, cache: 'no-store'};
  if (body !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) {
    const error = new Error(result.error || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return result;
}
function renderResource(name, resource) {
  resource = resource || {};
  text(`${name}-amount`, number(resource.amount));
  text(`${name}-storage`, ` / ${number(resource.storage)}`);
  const income = number(resource.income), expense = number(resource.expense);
  text(`${name}-flow`, income === '—' || expense === '—' ? '—' : `${income} / ${expense}`);
  text(`${name}-detail`, `${income} / ${expense}`);
  const fraction = typeof resource.amount === 'number' && typeof resource.storage === 'number' && resource.storage > 0 ? Math.max(0, Math.min(1, resource.amount / resource.storage)) : 0;
  el(`${name}-bar`).style.width = `${fraction * 100}%`;
}
function renderEvents(events) {
  const list = el('event-list');
  list.replaceChildren();
  if (!events.length) {
    const empty = document.createElement('p'); empty.className = 'empty'; empty.textContent = 'Событий пока нет'; list.append(empty); return;
  }
  for (const event of [...events].reverse()) {
    const row = document.createElement('div'); row.className = 'event-row';
    const tick = document.createElement('time'); tick.textContent = number(event.tick);
    const description = document.createElement('span');
    description.textContent = `${event.event || 'Событие'}${event.unit !== undefined ? ` · юнит ${event.unit}` : ''}${event.order ? ` · ${event.order}` : ''}`;
    row.append(tick, description); list.append(row);
  }
}
function drawMap(observation) {
  const canvas = el('map'), ctx = canvas.getContext('2d');
  const grid = observation && observation.sight;
  el('map-empty').hidden = !!grid;
  if (!grid || !Number.isInteger(grid.w) || !Number.isInteger(grid.h) || !Number.isFinite(grid.cell) || grid.w <= 0 || grid.h <= 0 || grid.cell <= 0 || !Array.isArray(grid.rle)) {
    ctx.clearRect(0, 0, canvas.width, canvas.height); el('map-empty').hidden = false; return;
  }
  const scale = Math.min(800 / grid.w, 500 / grid.h);
  canvas.width = Math.max(1, Math.round(grid.w * scale)); canvas.height = Math.max(1, Math.round(grid.h * scale));
  const sx = canvas.width / grid.w, sy = canvas.height / grid.h;
  ctx.fillStyle = '#080909'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  let offset = 0;
  for (const run of grid.rle) {
    if (!Array.isArray(run) || run.length !== 2 || !Number.isInteger(run[0]) || run[0] <= 0 || ![0, 1].includes(run[1]) || offset + run[0] > grid.w * grid.h) { el('map-empty').hidden = false; return; }
    let remaining = run[0];
    while (remaining > 0) {
      const x = offset % grid.w, y = Math.floor(offset / grid.w), count = Math.min(remaining, grid.w - x);
      if (run[1] === 1) { ctx.fillStyle = '#343a35'; ctx.fillRect(x * sx, y * sy, count * sx + 0.5, sy + 0.5); }
      offset += count; remaining -= count;
    }
  }
  if (offset !== grid.w * grid.h) { el('map-empty').hidden = false; return; }
  function marker(x, z, color, size) {
    if (!Number.isFinite(x) || !Number.isFinite(z) || x < 0 || z < 0 || x >= grid.w * grid.cell || z >= grid.h * grid.cell) return;
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x / grid.cell * sx, z / grid.cell * sy, size, 0, Math.PI * 2); ctx.fill();
  }
  for (const unit of observation.units || []) {
    if (Array.isArray(unit.position)) marker(unit.position[0], unit.position[2], unit.owner === observation.player ? '#83b4ca' : '#df7770', 4);
  }
  for (const contact of observation.radar_contacts || []) marker(contact.x, contact.z, '#d4bd73', 3);
}
function render(result) {
  const run = result.run, observation = run && run.observation;
  running = result.state === 'running';
  text('match-state', states[result.state] || result.state || '—');
  text('connection', 'API: подключён');
  text('sequence', run ? number(run.last_sequence) : '—');
  text('tick', observation ? number(observation.tick) : '—');
  text('map-tick', `ТИК: ${observation ? number(observation.tick) : '—'}`);
  const units = observation && Array.isArray(observation.units) ? observation.units : null;
  const own = units ? units.filter(unit => unit.owner === observation.player) : null;
  const enemies = units ? units.filter(unit => unit.owner !== observation.player) : null;
  const contacts = observation && Array.isArray(observation.radar_contacts) ? observation.radar_contacts : null;
  const commander = own && own.find(unit => ['ARMCOM', 'CORCOM'].includes(unit.type));
  text('own-count', own ? number(own.length) : '—'); text('enemy-count', enemies ? number(enemies.length) : '—'); text('radar-count', contacts ? number(contacts.length) : '—');
  text('commander-state', commander ? 'В наблюдении' : 'Нет данных'); text('commander-type', commander && commander.type);
  text('commander-health', commander ? number(commander.health) : '—'); text('commander-order', commander && commander.order);
  text('commander-position', commander && Array.isArray(commander.position) ? commander.position.join(', ') : '—');
  renderResource('metal', observation && observation.economy && observation.economy.metal);
  renderResource('energy', observation && observation.economy && observation.economy.energy);
  const events = run && Array.isArray(run.events) ? run.events : [];
  text('event-count', run ? number(events.length) : '—'); renderEvents(events); drawMap(observation);
  if (run && run.view_error) notice(`Данные журнала недоступны: ${run.view_error}`, true);
  else if (result.state === 'failed') notice(`Ошибка запуска: ${run && run.failure ? run.failure : 'подробности в журнале запуска'}`, true);
  else if (pending) notice('Предыдущий запрос не подтверждён. Повторите его, чтобы сохранить тот же идентификатор.');
  else notice(result.state === 'running' ? 'Сценарий выполняется. Данные обновляются по журналу.' : 'Сервер доступен. Данные показывают последнее наблюдение, если оно получено.');
  buttons();
}
async function refresh() {
  if (!token || polling) return;
  polling = true;
  try { const state = await request('/api/v1/status'); connected = true; render(state); }
  catch (error) { connected = false; text('connection', 'API: нет подключения'); notice(`Нет связи с API: ${error.message}. Последний снимок может устареть.`, true); buttons(); }
  finally { polling = false; }
}
el('token-form').addEventListener('submit', event => {
  event.preventDefault(); token = el('token').value.trim();
  if (!token) return;
  sessionStorage.setItem('autonomind-token', token); el('token').value = ''; refresh();
});
el('run-form').addEventListener('submit', async event => {
  event.preventDefault(); if (!connected || running || posting) return;
  if (!pending) {
    pending = {request_id: crypto.randomUUID(), scenario: el('scenario-select').value, seed: Number(el('seed').value), ticks: Number(el('ticks').value), chunks: Number(el('chunks').value)};
    sessionStorage.setItem('autonomind-pending', JSON.stringify(pending));
  }
  posting = true; buttons();
  try { await request('/api/v1/runs', 'POST', pending); pending = null; sessionStorage.removeItem('autonomind-pending'); notice('Запрос запуска принят.'); }
  catch (error) { if (error.status === 400) { pending = null; sessionStorage.removeItem('autonomind-pending'); } notice(`Запуск не подтверждён: ${error.message}`, true); }
  finally { posting = false; buttons(); await refresh(); }
});
el('stop-button').addEventListener('click', async () => {
  if (!connected || !running || posting) return;
  posting = true; buttons();
  try { const result = await request('/api/v1/stop', 'POST', {}); notice(result.stopped ? 'Эксперимент остановлен.' : 'Активный эксперимент не найден.'); }
  catch (error) { notice(`Не удалось остановить: ${error.message}`, true); }
  finally { posting = false; buttons(); await refresh(); }
});
function showDetails(show) {
  el('details-panel').hidden = !show;
  for (const [id, selected] of [['compact', !show], ['details', show]]) { el(id).classList.toggle('selected', selected); el(id).setAttribute('aria-pressed', String(selected)); }
}
el('compact').addEventListener('click', () => showDetails(false));
el('details').addEventListener('click', () => showDetails(true));
if (token) refresh();
setInterval(refresh, 1500);
