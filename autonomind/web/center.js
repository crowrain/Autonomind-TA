'use strict';

const el = id => document.getElementById(id);
const text = (id, value) => { el(id).textContent = value === undefined || value === null ? '—' : String(value); };
const number = value => typeof value === 'number' && Number.isFinite(value) ? new Intl.NumberFormat('ru-RU', {maximumFractionDigits: 1}).format(value) : '—';
const states = {idle: 'Ожидание', running: 'Выполняется', completed: 'Завершён', failed: 'Ошибка', stopped: 'Остановлен'};
let unitNames = {};
function unitName(unit) {
  if (!unit) return '—';
  const type = typeof unit.type === 'string' ? unit.type : '';
  return unitNames[type.toUpperCase()] || unit.name || type || 'Неизвестный юнит';
}
let token = sessionStorage.getItem('autonomind-token') || '';
let pending = null;
try { pending = JSON.parse(sessionStorage.getItem('autonomind-pending') || 'null'); } catch { sessionStorage.removeItem('autonomind-pending'); }
let pendingControl = null;
try { pendingControl = JSON.parse(sessionStorage.getItem('autonomind-control-pending') || 'null'); } catch { sessionStorage.removeItem('autonomind-control-pending'); }
let connected = false;
let running = false;
let controlState = null;
let polling = false;
let posting = false;
let errorUntil = 0;
let lastState = null;
let selectedRun = '';
let frames = [];
let frameIndex = 0;
let followLatest = true;
let playbackTimer = null;
let lastRunList = 0;
let knownActiveId = '';
let llmProfile = null;
let llmBusy = false;
let llmCheckRevision = 0;
let mapsLoaded = false, mapsLoading = false;
let terrain = null, terrainPicture = null, selectedMapName = null;
let mapPreview = null, previewMode = false, terrainLoading = false, previewRevision = 0;
let mapZoom = 1, mapX = 0, mapY = 0, drag = null;
function statusBadge(id, label, status) {
  text(id, label);
  el(id).classList.toggle('is-ok', status === 'ok');
  el(id).classList.toggle('is-error', status === 'error');
}
function resetLlmCheck() {
  llmCheckRevision++;
  statusBadge('llm-badge', 'LLM: не проверена', 'unknown');
}
function setApiConnection(value, known = true) {
  if (connected && !value) resetLlmCheck();
  connected = value;
  statusBadge('connection', value ? 'API: подключён' : 'API: нет подключения', value ? 'ok' : known ? 'error' : 'unknown');
}
function applyMapTransform() {
  const wrap = el('map-wrap');
  mapX = Math.max(-wrap.clientWidth * (mapZoom - 1) / 2, Math.min(wrap.clientWidth * (mapZoom - 1) / 2, mapX));
  mapY = Math.max(-wrap.clientHeight * (mapZoom - 1) / 2, Math.min(wrap.clientHeight * (mapZoom - 1) / 2, mapY));
  el('map').style.transform = `translate(${mapX}px, ${mapY}px) scale(${mapZoom})`;
  text('map-zoom', `${Math.round(mapZoom * 100)}%`);
}
function changeZoom(value) { mapZoom = Math.max(1, Math.min(6, value)); applyMapTransform(); }
function terrainPictureFor(value) {
  if (!value || !Number.isInteger(value.cells_x) || !Number.isInteger(value.cells_z) || value.cells_x <= 0 || value.cells_z <= 0 || value.cells_x * value.cells_z > 1000000 || !Number.isFinite(value.width) || !Number.isFinite(value.height) || !Number.isFinite(value.cell) || !Number.isFinite(value.sea) || !Array.isArray(value.heights) || value.heights.length !== value.cells_x * value.cells_z || value.heights.some(h => !Number.isInteger(h) || h < 0 || h > 255)) return null;
  const picture = document.createElement('canvas'); picture.width = value.cells_x; picture.height = value.cells_z;
  const context = picture.getContext('2d'), pixels = context.createImageData(picture.width, picture.height);
  for (let z = 0; z < picture.height; z++) for (let x = 0; x < picture.width; x++) {
    const i = z * picture.width + x, h = value.heights[i];
    const shade = Math.max(-35, Math.min(35, (value.heights[Math.max(0, z - 1) * picture.width + Math.max(0, x - 1)] - h) * 2));
    const land = Math.max(0, Math.min(75, (h - value.sea) * 2));
    const color = h < value.sea ? [24, 55, 66] : [70 + land, 83 + land * .8, 63 + land * .6];
    for (let c = 0; c < 3; c++) pixels.data[i * 4 + c] = Math.max(0, Math.min(255, color[c] + shade));
    pixels.data[i * 4 + 3] = 255;
  }
  context.putImageData(pixels, 0, 0); return picture;
}
function setTerrain(value) {
  terrainPicture = terrainPictureFor(value);
  terrain = terrainPicture ? value : null;
}
function drawTerrainPreview() {
  const canvas = el('map'), ctx = canvas.getContext('2d');
  if (!mapPreview || !mapPreview.picture) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    el('map-empty').hidden = false;
    text('terrain-status', 'Рельеф недоступен');
    return;
  }
  const t = mapPreview.terrain;
  const scale = Math.min(800 / t.width, 500 / t.height);
  canvas.width = Math.max(1, Math.round(t.width * scale));
  canvas.height = Math.max(1, Math.round(t.height * scale));
  ctx.fillStyle = '#080909'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(mapPreview.picture, 0, 0, canvas.width, canvas.height);
  el('map-empty').hidden = true;
  text('terrain-status', `Превью рельефа: ${t.name || mapPreview.name} · высоты OA`);
  text('map-tick', 'ТИК: превью карты');
}
function clearMapPreview() {
  // A response may still be in flight; keep terrainLoading until it settles
  // because the server can still be reserving OA for it.
  previewRevision++;
  mapPreview = null;
  previewMode = false;
}
async function loadMapPreview() {
  const name = el('map-name').value;
  if (!name || !connected || running || posting || terrainLoading) return;
  const revision = ++previewRevision;
  const isCurrent = () => revision === previewRevision && connected && !running && !posting && el('map-name').value === name;
  terrainLoading = true; buttons();
  text('terrain-status', `Загрузка рельефа: ${name}…`);
  try {
    const t = await request(`/api/v1/maps/terrain?name=${encodeURIComponent(name)}`);
    if (!isCurrent()) return;
    const picture = terrainPictureFor(t);
    if (!picture) throw new Error('сервер вернул некорректный рельеф');
    mapPreview = { terrain: t, picture, name };
    previewMode = true;
    mapZoom = 1; mapX = 0; mapY = 0; applyMapTransform();
    if (lastState) render(lastState); else drawTerrainPreview();
  } catch (error) {
    if (!isCurrent()) return;
    clearMapPreview();
    text('terrain-status', `Не удалось загрузить рельеф: ${error.message}`);
    notice(`Превью карты «${name}»: ${error.message}`, true);
  } finally {
    terrainLoading = false; buttons();
  }
}

function notice(message, error = false) {
  if (!error && Date.now() < errorUntil) return;
  if (error) errorUntil = Date.now() + 6000;
  text('message', message);
  el('message').classList.toggle('error', error);
}
function buttons() {
  el('run-button').disabled = !connected || running || posting || terrainLoading || (!pending && (!mapsLoaded || !el('map-name').value));
  el('run-button').textContent = pending ? 'Повторить запрос' : 'Запустить';
  el('map-name').disabled = !connected || !mapsLoaded || running || posting || terrainLoading;
  el('stop-button').disabled = !connected || !running || posting;
  const phase = controlState && controlState.phase;
  const busy = !connected || !running || posting || !!pendingControl || !!(controlState && controlState.pending);
  el('pause-match').disabled = busy || phase !== 'running';
  el('resume-match').disabled = busy || phase !== 'paused';
  el('step-match').disabled = busy || phase !== 'paused';
  el('live-pause').disabled = busy || phase !== 'running';
  el('live-resume').disabled = busy || phase !== 'paused';
  text('live-control-state', phase === 'paused' ? 'Матч на паузе' : phase === 'running' ? 'Матч идёт' : 'Ожидание матча');
  el('retry-control').hidden = !pendingControl || !!(controlState && controlState.pending);
  el('retry-control').disabled = !connected || !running || posting;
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
const eventNames = {unit_damaged: 'Повреждение', order_done: 'Приказ выполнен', unit_idle: 'Ожидает приказа', unit_created: 'Создан юнит', build_done: 'Строительство завершено', unit_destroyed: 'Уничтожен', match: 'Матч'};
function renderEvents(events, listId = 'event-list', useHistory = true) {
  const list = el(listId);
  list.replaceChildren();
  if (!events.length) {
    const empty = document.createElement('p'); empty.className = 'empty'; empty.textContent = 'Событий пока нет'; list.append(empty); return;
  }
  for (const event of [...events].reverse()) {
    const row = document.createElement('div'); row.className = 'event-row';
    const tick = document.createElement('time'); tick.textContent = number(event.tick);
    const description = document.createElement('span');
    // IDs may be reused after a unit dies; use the nearest recorded snapshot
    // on the correct side of the event, never the current unit with that ID.
    const snapshots = useHistory ? frames.slice(0, frameIndex + 1) : [];
    const afterCreation = event.event === 'unit_created';
    const candidates = afterCreation ? snapshots : snapshots.reverse();
    const nearby = candidates.find(frame => {
      const tick = frame.observation && frame.observation.tick;
      return Number.isFinite(tick) && (afterCreation ? tick >= event.tick && tick - event.tick <= 600 : tick <= event.tick && event.tick - tick <= 600);
    });
    const unit = nearby && (nearby.observation.units || []).find(item => item.id === event.unit && (event.owner === undefined || item.owner === event.owner));
    description.textContent = `${eventNames[event.event] || event.event || 'Событие'}${event.unit !== undefined ? ` · ${unit ? unitName(unit) : 'юнит'} #${event.unit}` : ''}${event.order ? ` · ${event.order}` : ''}`;
    row.append(tick, description); list.append(row);
  }
}
function renderUnitCounts(id, units) {
  const list = el(id); list.replaceChildren();
  if (!units || !units.length) { list.textContent = 'Нет данных'; return; }
  const counts = new Map();
  for (const unit of units) {
    const key = unit.type || unit.name || '?';
    const item = counts.get(key) || {name: unitName(unit), count: 0};
    item.count++; counts.set(key, item);
  }
  for (const item of [...counts.values()].sort((a, b) => a.name.localeCompare(b.name, 'ru'))) {
    const row = document.createElement('div');
    const label = document.createElement('dt'); label.textContent = item.name;
    const count = document.createElement('dd'); count.textContent = number(item.count);
    row.append(label, count); list.append(row);
  }
}
function stopPlayback() {
  if (playbackTimer !== null) clearInterval(playbackTimer);
  playbackTimer = null;
  text('history-play', 'Воспроизвести');
}
function chooseRun(runId, follow) {
  clearMapPreview();
  if (selectedRun !== runId) {
    selectedRun = runId;
    frames = [];
    frameIndex = 0;
    setTerrain(null); selectedMapName = null; mapZoom = 1; mapX = mapY = 0; applyMapTransform();
    lastRunList = 0;
  }
  followLatest = follow;
  stopPlayback();
}
function timeline() {
  const count = frames.length;
  if (followLatest && count) frameIndex = count - 1;
  frameIndex = Math.max(0, Math.min(frameIndex, Math.max(0, count - 1)));
  const slider = el('history-slider');
  slider.max = String(Math.max(0, count - 1)); slider.value = String(frameIndex); slider.disabled = count < 2;
  el('history-prev').disabled = count < 2 || frameIndex === 0;
  el('history-next').disabled = count < 2 || frameIndex === count - 1;
  el('history-play').disabled = count < 2;
  el('history-live').disabled = !count || followLatest;
  text('history-label', count ? `${followLatest ? 'Последний снимок' : 'Просмотр записи'} · ${frameIndex + 1} / ${count} · тик ${number(frames[frameIndex].observation.tick)}` : 'Нет снимков');
}
async function updateRuns(activeId) {
  if (Date.now() - lastRunList < 5000 && el('history-run').options.length > 1) return;
  const result = await request('/api/v1/runs');
  const ids = (result.runs || []).map(run => run.request_id);
  if (activeId && !ids.includes(activeId)) ids.unshift(activeId);
  if (selectedRun && !ids.includes(selectedRun)) ids.unshift(selectedRun);
  const selector = el('history-run'); selector.replaceChildren();
  if (!ids.length) {
    const option = document.createElement('option'); option.value = ''; option.textContent = 'Нет записей'; selector.append(option);
  }
  for (const id of ids) {
    const option = document.createElement('option'); option.value = id;
    option.textContent = `${id === activeId ? 'Текущий' : 'Запись'} · ${id.slice(0, 8)}`; selector.append(option);
  }
  selector.value = selectedRun || ids[0] || '';
  selector.disabled = ids.length === 0;
  lastRunList = Date.now();
}
async function updateHistory() {
  if (!selectedRun) return;
  const requested = selectedRun;
  let after = frames.length ? frames[frames.length - 1].seq : 0;
  for (let page = 0; page < 5; page++) {
    const data = await request(`/api/v1/history?run_id=${encodeURIComponent(requested)}&after=${after}`);
    if (selectedRun !== requested) return;
    if (!terrain && data.terrain) setTerrain(data.terrain);
    if (typeof data.map_name === 'string') selectedMapName = data.map_name;
    for (const frame of data.observations || []) {
      if (frames.length >= 5001) { notice('Показаны первые 5001 снимок журнала.', true); return; }
      frames.push(frame);
    }
    if (!data.has_more || data.next_after <= after) break;
    after = data.next_after;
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
  const terrainMatches = terrainPicture && terrain.width <= grid.w * grid.cell && terrain.height <= grid.h * grid.cell && terrain.width >= grid.w * grid.cell * .95 && terrain.height >= grid.h * grid.cell * .95;
  const mapMismatch = terrainMatches && selectedMapName && terrain.name && selectedMapName !== terrain.name;
  text('terrain-status', terrainMatches ? `Рельеф: ${terrain.name || 'карта'} · высоты OA${mapMismatch ? ` · выбрана карта: ${selectedMapName}` : ''}` : 'Рельеф для записи недоступен');
  if (terrainMatches) ctx.drawImage(terrainPicture, 0, 0, canvas.width * terrain.width / (grid.w * grid.cell), canvas.height * terrain.height / (grid.h * grid.cell));
  let offset = 0;
  for (const run of grid.rle) {
    if (!Array.isArray(run) || run.length !== 2 || !Number.isInteger(run[0]) || run[0] <= 0 || ![0, 1].includes(run[1]) || offset + run[0] > grid.w * grid.h) { el('map-empty').hidden = false; return; }
    let remaining = run[0];
    while (remaining > 0) {
      const x = offset % grid.w, y = Math.floor(offset / grid.w), count = Math.min(remaining, grid.w - x);
      offset += count; remaining -= count;
    }
  }
  if (offset !== grid.w * grid.h) { el('map-empty').hidden = false; return; }
  ctx.strokeStyle = '#a78b71'; ctx.lineWidth = 1.5; ctx.beginPath();
  let hasPoint = false;
  for (const frame of frames.slice(0, frameIndex + 1)) {
    const snapshot = frame.observation;
    const commander = (snapshot.units || []).find(unit => unit.owner === snapshot.player && ['ARMCOM', 'CORCOM'].includes(unit.type));
    const pos = commander && commander.position;
    if (!Array.isArray(pos) || !Number.isFinite(pos[0]) || !Number.isFinite(pos[2]) || pos[0] < 0 || pos[2] < 0 || pos[0] >= grid.w * grid.cell || pos[2] >= grid.h * grid.cell) { hasPoint = false; continue; }
    const x = pos[0] / grid.cell * sx, y = pos[2] / grid.cell * sy;
    if (hasPoint) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    hasPoint = true;
  }
  ctx.stroke();
  // Connect observed positions of aircraft still present in the selected snapshot.
  const aircraftIds = (observation.units || []).filter(unit => unit.owner === observation.player && unit.type === 'ARMTHUND').map(unit => unit.id);
  ctx.strokeStyle = '#55d6cc'; ctx.lineWidth = 1.5;
  for (const id of aircraftIds) {
    ctx.beginPath(); let seen = false;
    for (const frame of frames.slice(0, frameIndex + 1)) {
      const unit = (frame.observation.units || []).find(item => item.id === id && item.owner === frame.observation.player && item.type === 'ARMTHUND');
      const pos = unit && unit.position;
      if (!Array.isArray(pos) || !Number.isFinite(pos[0]) || !Number.isFinite(pos[2]) || pos[0] < 0 || pos[2] < 0 || pos[0] >= grid.w * grid.cell || pos[2] >= grid.h * grid.cell) { seen = false; continue; }
      const x = pos[0] / grid.cell * sx, y = pos[2] / grid.cell * sy;
      if (seen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      seen = true;
    }
    ctx.stroke();
  }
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
  lastState = result;
  timeline();
  const run = result.run;
  const activeId = run && run.request_id;
  const frame = frames[frameIndex];
  const observation = frame ? frame.observation : (selectedRun === activeId && run ? run.observation : null);
  running = result.state === 'running';
  if (running && (previewMode || terrainLoading)) clearMapPreview();
  controlState = run && run.control;
  if (pendingControl && controlState && controlState.ack_id === pendingControl.request_id) {
    if (controlState.result === 'rejected') notice('Команда управления отклонена игровым процессом.', true);
    pendingControl = null; sessionStorage.removeItem('autonomind-control-pending');
  } else if (pendingControl && (!running || (activeId && activeId !== pendingControl.run_id))) {
    pendingControl = null; sessionStorage.removeItem('autonomind-control-pending');
    notice('Матч завершился или сменился до подтверждения команды управления.', true);
  }
  const phases = {starting: 'Подготовка', running: 'Выполняется', paused: 'На паузе', stepping: 'Выполняется один шаг', finished: 'Завершён', failed: 'Ошибка'};
  let controlLabel = !running ? 'Матч не выполняется' : (controlState ? (phases[controlState.phase] || 'Недоступно') : 'Управление недоступно');
  if (running && controlState && controlState.pending) controlLabel = `Ожидание подтверждения: ${controlState.pending.action}`;
  else if (running && pendingControl) controlLabel = 'Ожидание подтверждения запроса';
  if (running && controlState && typeof controlState.tick === 'number') controlLabel += ` · тик ${number(controlState.tick)}`;
  text('control-state', controlLabel);
  const llm = run && run.parameters && ['llm-baseline', 'llm-air-battle', 'llm-survival-defense', 'llm-survival-offense'].includes(run.parameters.scenario) ? run.llm_decision : null;
  const llmStates = {accepted: 'План принят', retained: 'Сохранён прежний план', fallback: 'Резервные правила'};
  const planSummary = llm && llm.plan ? (llm.plan.factory_queue === undefined
    ? ` · волна ${llm.plan.attack_group}${Number.isInteger(llm.plan.energy_target) ? `, солнечных станций: ${llm.plan.energy_target}` : ''}, разведка/атака ${llm.plan.risk ? 'разрешены' : 'запрещены'}`
    : ` · группа ${llm.plan.attack_group}, очередь ${llm.plan.factory_queue}, строители ${llm.plan.max_builders}, новая разведка/атака ${llm.plan.risk ? 'да' : 'нет'}`) : '';
  const llmText = llm ? `${llmStates[llm.status] || llm.status} · тик ${number(llm.tick)}${planSummary}${llm.metrics && Number.isFinite(llm.metrics.latency_ms) ? ` · ${number(llm.metrics.latency_ms)} мс` : ''}${llm.error ? ` · ${llm.error}` : ''}` : 'Нет решения LLM для текущего матча';
  text('llm-plan', llmText); text('llm-decision', llm ? (llmStates[llm.status] || llm.status) : '—');
  const battle = run && run.parameters && ['first-battle', 'llm-air-battle'].includes(run.parameters.scenario) ? run : null;
  const battlePhases = {prepare: 'Подготовка', build_armsolar: 'Строительство электростанции', build_extra_solar: 'Строительство дополнительной электростанции', wait_for_energy_construction: 'Производство ждёт завершения электростанции', wait_for_combat_retry: 'Перепланирование после отказа приказа', wait_for_factory_rebuild: 'Ожидание восстановления авиазавода', build_armmex: 'Добыча металла', build_armap: 'Строительство авиазавода', produce_aircraft: 'Производство авиации', scout: 'Разведка', engage: 'Атака', engage_last_order: 'Выполняется последний приказ', aircraft_lost: 'Авиация потеряна', commander_lost: 'Командир потерян'};
  const reasons = {tick_limit: 'достигнут лимит тиков', aircraft_lost: 'авиация потеряна', commander_lost: 'командир потерян', factory_lost: 'завод потерян', production_timeout: 'превышено время производства', game_over: 'игра завершена'};
  const outcomes = {won: 'Победа', lost: 'Поражение', draw: 'Ничья'};
  const decision = battle && battle.battle_decision;
  const terminal = battle && battle.terminal_data;
  const terminalReason = terminal && terminal.reason && (reasons[terminal.reason] ||
    (terminal.reason.startsWith('construction_no_site:') ? `не найдено место: ${unitName({type: terminal.reason.split(':')[1]})}` :
      terminal.reason.startsWith('construction_timeout:') ? `превышено время строительства: ${unitName({type: terminal.reason.split(':')[1]})}` : terminal.reason));
  const resultLabel = terminal ? (outcomes[terminal.outcome] || (terminal.reason === 'tick_limit' ? 'Победитель не определён' : terminal.reason === 'game_over' ? 'Победитель неизвестен' : 'Сценарий остановлен')) : null;
  const economyTask = battle && battle.economy_task;
  const economyStates = {waiting: 'ожидание', building: 'строится', achieved: 'цель достигнута', failed: 'не выполнена'};
  text('battle-status', battle ? `${battle.parameters.until_game_over ? 'Режим «до победы». ' : ''}${terminal ? `Итог: ${resultLabel}` : `Текущий бой: ${decision ? (battlePhases[decision.phase] || decision.phase) : 'подготовка'}`}${terminalReason ? ` · ${terminalReason}${Number.isInteger(terminal.tick) ? `, тик ${number(terminal.tick)}` : ''}` : ''}${decision && Number.isInteger(decision.attack_orders) ? ` · приказов атаки: ${decision.attack_orders}` : ''}${decision && Number.isInteger(decision.waves_ordered) ? ` · заказано волн: ${decision.waves_ordered}` : ''}${economyTask ? ` · солнечные коллекторы ${number(economyTask.completed)}/${number(economyTask.energy_target)}: ${economyStates[economyTask.status] || economyTask.status}` : ''}` : '');
  if (run && run.parameters && run.parameters.scenario.includes('survival-')) {
    const data = run.terminal_data;
    const style = run.parameters.scenario.endsWith('defense') ? 'Оборона' : 'Нападение';
    const survival = data && data.survival;
    const result = run.terminal === 'run_failed' ? `Ошибка: ${run.failure || 'сценарий остановлен'}`
      : survival ? `${survival.commander_alive ? 'командир жив' : 'командир потерян'}${survival.time_limit_reached ? ' · лимит времени достигнут' : ''}`
      : data && data.game_over ? `игра завершена${data.outcome ? ` · ${outcomes[data.outcome] || data.outcome}` : ' · исход не получен'}` : 'бой выполняется';
    text('battle-status', `${run.parameters.until_game_over ? 'Режим «до победы». ' : ''}${style}: ${result}`);
  }
  const matchLabel = running && controlState && controlState.phase === 'paused' ? 'На паузе' : (states[result.state] || result.state || '—');
  text('match-state', selectedRun && selectedRun !== activeId ? 'Архив' : matchLabel);
  text('sequence', frame ? number(frame.seq) : (run ? number(run.last_sequence) : '—'));
  text('tick', observation ? number(observation.tick) : '—');
  text('map-tick', `ТИК: ${observation ? number(observation.tick) : '—'}`);
  const units = observation && Array.isArray(observation.units) ? observation.units : null;
  const own = units ? units.filter(unit => unit.owner === observation.player) : null;
  const enemies = units ? units.filter(unit => unit.owner !== observation.player) : null;
  const contacts = observation && Array.isArray(observation.radar_contacts) ? observation.radar_contacts : null;
  const commander = own && own.find(unit => ['ARMCOM', 'CORCOM'].includes(unit.type));
  text('own-count', own ? number(own.length) : '—'); text('enemy-count', enemies ? number(enemies.length) : '—'); text('radar-count', contacts ? number(contacts.length) : '—');
  text('commander-state', commander ? 'В наблюдении' : 'Нет данных'); text('commander-type', commander ? `${unitName(commander)} (${commander.side || commander.type})` : null);
  text('commander-health', commander ? number(commander.health) : '—'); text('commander-order', commander && commander.order);
  const defense = run && selectedRun === activeId && followLatest && run.defense;
  const defenseStates = {retreat: 'Отступает', waiting: 'Ожидает безопасности', resume: 'Возвращается к задачам', resuming: 'Возобновляет строительство', completed: 'Строительство завершено', order_refused: 'Приказ отклонён'};
  const defenseReason = defense && defense.reason && (defense.reason.startsWith('visible_threat:')
    ? `видимая угроза: ${unitName({type: defense.reason.split(':')[1]})}` : 'потеря прочности, источник неизвестен');
  const details = defense && defense.reason_details;
  const distance = details && Number.isFinite(details.distance) ? ` · расстояние: ${details.distance} · радиус реакции: ${details.trigger_radius}${Number.isFinite(details.weapon_range) ? ` · дальность оружия: ${details.weapon_range}` : ' · дальность не учтена'}` : '';
  text('commander-defense', defense ? `${defenseStates[defense.state] || defense.state} · ${defenseReason}${distance}${Array.isArray(defense.point) ? ` · точка ${defense.point.join(', ')}` : ''}${defense.task ? ` · задача: ${unitName({type: defense.task.type})}` : ''}` : 'Защитных действий пока нет');
  text('commander-position', commander && Array.isArray(commander.position) ? commander.position.join(', ') : '—');
  renderResource('metal', observation && observation.economy && observation.economy.metal);
  renderResource('energy', observation && observation.economy && observation.economy.energy);
  const events = run && selectedRun === activeId && observation && Array.isArray(run.events) ? run.events.filter(event => typeof event.tick === 'number' && event.tick <= observation.tick) : [];
  text('events-label', selectedRun && selectedRun !== activeId ? 'События архива пока недоступны' : 'До 50 последних событий текущего запуска');
  text('event-count', run ? number(events.length) : '—'); renderEvents(events);
  renderEvents(run && Array.isArray(run.events) ? run.events : [], 'live-event-list', selectedRun === activeId && followLatest);
  renderUnitCounts('own-types', own); renderUnitCounts('enemy-types', enemies); if (previewMode && mapPreview) drawTerrainPreview(); else drawMap(observation);
  if (!connected) notice('Нет связи с API. Последний снимок может устареть.', true);
  else if (run && run.view_error) notice(`Данные журнала недоступны: ${run.view_error}`, true);
  else if (result.state === 'failed') notice(`Ошибка запуска: ${run && run.failure ? run.failure : 'подробности в журнале запуска'}`, true);
  else if (pending) notice('Предыдущий запрос не подтверждён. Повторите его, чтобы сохранить тот же идентификатор.');
  else if (selectedRun && (selectedRun !== activeId || !followLatest)) notice('Просмотр записанного снимка. Состояние запуска и кнопки управления относятся к текущему процессу.');
  else notice(result.state === 'running' ? 'Сценарий выполняется. Данные обновляются по журналу.' : 'Сервер доступен. Данные показывают последнее наблюдение, если оно получено.');
  buttons();
}
async function refresh() {
  if (!token || polling) return;
  polling = true;
  try {
    const state = await request('/api/v1/status'); setApiConnection(true);
    if (!mapsLoaded && !mapsLoading) loadMaps(false);
    if (!llmProfile) { try { applyProfile(await request('/api/v1/llm/profile')); } catch (error) { text('llm-message', `Профиль недоступен: ${error.message}`); } }
    const activeId = (state.run && state.run.request_id) || '';
    if (activeId && activeId !== knownActiveId && (!selectedRun || (followLatest && selectedRun === knownActiveId))) chooseRun(activeId, true);
    knownActiveId = activeId;
    try {
      await updateRuns(activeId);
      if (!selectedRun && el('history-run').value) chooseRun(el('history-run').value, true);
      if (selectedRun && !(selectedRun === activeId && state.run.last_sequence === 0)) await updateHistory();
    } catch (error) { notice(`История недоступна: ${error.message}`, true); }
    render(state);
  }
  catch (error) { setApiConnection(false); notice(`Нет связи с API: ${error.message}. Последний снимок может устареть.`, true); buttons(); }
  finally { polling = false; }
}
el('token-form').addEventListener('submit', event => {
  event.preventDefault(); token = el('token').value.trim();
  if (!token) return;
  setApiConnection(false, false); resetLlmCheck();
  sessionStorage.setItem('autonomind-token', token); llmProfile = null; mapsLoaded = false; el('token').value = ''; refresh();
});
async function loadMaps(force) {
  if (mapsLoading || !token) return;
  mapsLoading = true; el('maps-refresh').disabled = true;
  text('maps-message', 'Загрузка установленных карт из Open Annihilation…');
  try {
    const result = await request(`/api/v1/maps${force ? '?refresh=1' : ''}`);
    if (!Array.isArray(result.maps) || !result.maps.length) throw new Error('Список карт пуст');
    const select = el('map-name'), selected = select.value;
    select.replaceChildren();
    for (const name of result.maps) {
      const option = document.createElement('option'); option.value = name; option.textContent = name; select.append(option);
    }
    select.value = result.maps.includes(selected) ? selected : result.maps.includes('Canal Crossing') ? 'Canal Crossing' : result.maps[0];
    if (selected && select.value !== selected) {
      clearMapPreview();
      if (lastState) render(lastState);
    }
    mapsLoaded = true;
    text('maps-message', `Доступно карт: ${result.maps.length}.`);
  } catch (error) {
    text('maps-message', `Не удалось загрузить карты: ${error.message}. Нажмите «Обновить».`);
    // Do not retry on every status poll; the operator can retry explicitly.
    mapsLoaded = true;
  } finally { mapsLoading = false; el('maps-refresh').disabled = false; buttons(); }
}
el('maps-refresh').addEventListener('click', () => loadMaps(true));
el('map-name').addEventListener('change', () => { buttons(); loadMapPreview(); });
function updateSurvivalDuration() {
  const minutesField = el('survival-minutes'), secondsField = el('survival-seconds');
  const minutes = Number(minutesField.value), seconds = Number(secondsField.value);
  const valid = minutesField.value !== '' && secondsField.value !== '' &&
    Number.isInteger(minutes) && Number.isInteger(seconds) && minutes >= 0 && minutes <= 100 &&
    seconds >= 0 && seconds <= 59 && minutes * 60 + seconds >= 1 && minutes * 60 + seconds <= 6000;
  secondsField.setCustomValidity(valid ? '' : 'Укажите длительность от 1 секунды до 100 минут.');
  if (!valid) return;
  const totalTicks = (minutes * 60 + seconds) * 30;
  const chunks = totalTicks > 100000 ? 2 : 1;
  el('ticks').value = totalTicks / chunks;
  el('chunks').value = chunks;
}
for (const id of ['survival-minutes', 'survival-seconds']) el(id).addEventListener('input', updateSurvivalDuration);
function battleHorizonInputs() {
  const untilVictory = el('until-game-over').checked;
  const survival = el('scenario-select').value.includes('survival-');
  el('ticks').disabled = untilVictory;
  el('chunks').disabled = untilVictory;
  el('ticks').readOnly = survival; el('chunks').readOnly = survival;
  el('survival-duration').hidden = !survival || untilVictory;
  for (const id of ['survival-minutes', 'survival-seconds']) {
    el(id).disabled = !survival || untilVictory; el(id).required = survival && !untilVictory;
  }
  if (survival && !untilVictory) updateSurvivalDuration();
}
el('scenario-select').addEventListener('change', () => {
  const scenario = el('scenario-select').value;
  const battle = ['first-battle', 'llm-air-battle'].includes(scenario);
  const survival = scenario.includes('survival-');
  el('ticks').value = battle || survival ? 480 : 120;
  el('chunks').value = battle || survival ? 100 : ['baseline', 'llm-baseline'].includes(scenario) ? 50 : 3;
  const smooth = battle && el('live-enabled').checked && el('smooth-enabled').checked;
  el('sample-ticks').value = smooth ? 30 : battle || survival ? 120 : 30;
  el('pace-ms').value = smooth ? '0' : battle || survival ? '250' : '1500';
  const untilVictory = battle || survival;
  el('until-game-over-row').hidden = !untilVictory;
  if (!untilVictory) el('until-game-over').checked = false;
  battleHorizonInputs();
});
el('until-game-over').addEventListener('change', battleHorizonInputs);
function applyProfile(profile) {
  llmProfile = profile;
  el('llm-url').value = profile.base_url; el('llm-timeout').value = profile.timeout;
  el('llm-interval').value = profile.interval_ticks; el('llm-valid').value = profile.valid_ticks;
  selectModels([profile.model], profile.model);
  text('llm-message', `Профиль версии ${profile.version}. Проверьте сервер и модель.`);
}
function selectModels(models, selected) {
  const selector = el('llm-model'); selector.replaceChildren();
  for (const id of [...new Set([selected, ...models])].filter(Boolean)) {
    const option = document.createElement('option'); option.value = id; option.textContent = id; selector.append(option);
  }
  selector.value = selected;
}
function profileFromForm() {
  return {base_url: el('llm-url').value.trim(), model: el('llm-model').value,
          timeout: Number(el('llm-timeout').value), interval_ticks: Number(el('llm-interval').value),
          valid_ticks: Number(el('llm-valid').value), version: llmProfile ? llmProfile.version : 1};
}
async function llmOperation(kind) {
  if (!connected || llmBusy) return;
  if (kind === 'probe') resetLlmCheck();
  const revision = llmCheckRevision;
  llmBusy = true; text('llm-message', kind === 'probe' ? 'Проверка модели: загрузка может занять время…' : 'Поиск моделей…');
  try {
    const profile = profileFromForm();
    const result = await request(`/api/v1/llm/${kind}`, 'POST', profile);
    if (kind === 'models') { selectModels(result.models || [], profile.model); text('llm-message', `Найдено моделей: ${(result.models || []).length}. Выберите модель и сохраните профиль.`); }
    else if (connected && revision === llmCheckRevision) { text('llm-message', `Модель ответила корректным планом за ${number(result.metrics.latency_ms)} мс. Сохраните профиль.`); statusBadge('llm-badge', 'LLM: проверена', 'ok'); }
  } catch (error) { if (revision === llmCheckRevision) { text('llm-message', `Ошибка: ${error.message}`); statusBadge('llm-badge', 'LLM: ошибка проверки', 'error'); } }
  finally { llmBusy = false; }
}
for (const id of ['llm-url', 'llm-model', 'llm-timeout', 'llm-interval', 'llm-valid']) {
  el(id).addEventListener(id === 'llm-model' ? 'change' : 'input', () => { resetLlmCheck(); text('llm-message', 'Настройки изменены; проверьте модель и сохраните профиль.'); });
}
el('llm-models').addEventListener('click', () => llmOperation('models'));
el('llm-probe').addEventListener('click', () => llmOperation('probe'));
el('llm-form').addEventListener('submit', async event => {
  event.preventDefault(); if (!connected || llmBusy) return; llmBusy = true;
  try { const profile = await request('/api/v1/llm/profile', 'POST', profileFromForm()); applyProfile(profile); text('llm-message', `Профиль версии ${profile.version} сохранён для следующих матчей.`); }
  catch (error) { text('llm-message', `Профиль не сохранён: ${error.message}`); }
  finally { llmBusy = false; }
});
el('run-form').addEventListener('submit', async event => {
  event.preventDefault(); if (!connected || running || posting || terrainLoading) return;
  clearMapPreview();
  if (!pending) {
    pending = {request_id: crypto.randomUUID(), scenario: el('scenario-select').value, seed: Number(el('seed').value), ticks: Number(el('ticks').value), chunks: Number(el('chunks').value), sample_ticks: Number(el('sample-ticks').value), pace_ms: Number(el('pace-ms').value), live_view: el('live-enabled').checked};
    pending.map_name = el('map-name').value;
    pending.until_game_over = el('until-game-over').checked && (['first-battle', 'llm-air-battle'].includes(pending.scenario) || pending.scenario.includes('survival-'));
    pending.smooth_playback = pending.live_view && ['first-battle', 'llm-air-battle'].includes(pending.scenario) && el('smooth-enabled').checked;
    sessionStorage.setItem('autonomind-pending', JSON.stringify(pending));
  }
  posting = true; buttons();
  try { const result = await request('/api/v1/runs', 'POST', pending); chooseRun(result.request_id, true); lastRunList = 0; pending = null; sessionStorage.removeItem('autonomind-pending'); notice('Запрос запуска принят.'); }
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
async function sendControl(action) {
  if (!connected || !running || posting || !lastState || !lastState.run) return;
  if (!pendingControl) {
    pendingControl = {run_id: lastState.run.request_id, request_id: crypto.randomUUID(), action};
    sessionStorage.setItem('autonomind-control-pending', JSON.stringify(pendingControl));
  }
  posting = true; buttons();
  try { await request('/api/v1/control', 'POST', pendingControl); notice('Запрос управления принят; ожидается подтверждение на границе снимка.'); }
  catch (error) {
    if (error.status === 400) { pendingControl = null; sessionStorage.removeItem('autonomind-control-pending'); }
    notice(`Команда управления не подтверждена: ${error.message}`, true);
  } finally { posting = false; buttons(); await refresh(); }
}
el('pause-match').addEventListener('click', () => sendControl('pause'));
el('resume-match').addEventListener('click', () => sendControl('resume'));
el('step-match').addEventListener('click', () => sendControl('step'));
el('retry-control').addEventListener('click', () => { if (pendingControl) sendControl(pendingControl.action); });
function showDetails(show) {
  el('details-panel').hidden = !show;
  for (const [id, selected] of [['compact', !show], ['details', show]]) { el(id).classList.toggle('selected', selected); el(id).setAttribute('aria-pressed', String(selected)); }
}
el('compact').addEventListener('click', () => showDetails(false));
el('details').addEventListener('click', () => showDetails(true));
el('history-run').addEventListener('change', () => { chooseRun(el('history-run').value, false); if (lastState) render(lastState); refresh(); });
el('history-slider').addEventListener('input', () => { stopPlayback(); followLatest = false; frameIndex = Number(el('history-slider').value); if (lastState) render(lastState); });
el('history-prev').addEventListener('click', () => { stopPlayback(); followLatest = false; frameIndex = Math.max(0, frameIndex - 1); if (lastState) render(lastState); });
el('history-next').addEventListener('click', () => { stopPlayback(); followLatest = false; frameIndex = Math.min(frames.length - 1, frameIndex + 1); if (lastState) render(lastState); });
el('history-live').addEventListener('click', () => { stopPlayback(); followLatest = true; if (lastState) render(lastState); });
el('history-play').addEventListener('click', () => {
  if (playbackTimer !== null) { stopPlayback(); return; }
  if (frames.length < 2) return;
  followLatest = false;
  if (frameIndex >= frames.length - 1) frameIndex = 0;
  text('history-play', 'Пауза');
  if (lastState) render(lastState);
  playbackTimer = setInterval(() => {
    if (frameIndex >= frames.length - 1) { stopPlayback(); return; }
    frameIndex++;
    if (lastState) render(lastState);
  }, 750);
});
el('map-plus').addEventListener('click', () => changeZoom(mapZoom * 1.25));
el('map-minus').addEventListener('click', () => changeZoom(mapZoom / 1.25));
el('map-reset').addEventListener('click', () => { mapX = mapY = 0; changeZoom(1); });
const mapWrap = el('map-wrap');
mapWrap.addEventListener('wheel', event => { event.preventDefault(); changeZoom(mapZoom * (event.deltaY < 0 ? 1.2 : 1 / 1.2)); }, {passive: false});
mapWrap.addEventListener('pointerdown', event => { if (event.button !== 0 || mapZoom === 1) return; drag = {id: event.pointerId, x: event.clientX, y: event.clientY, startX: mapX, startY: mapY}; mapWrap.setPointerCapture(event.pointerId); mapWrap.classList.add('dragging'); });
mapWrap.addEventListener('pointermove', event => { if (!drag || drag.id !== event.pointerId) return; mapX = drag.startX + event.clientX - drag.x; mapY = drag.startY + event.clientY - drag.y; applyMapTransform(); });
mapWrap.addEventListener('pointermove', event => {
  const canvas = el('map');
  const observation = frames[frameIndex] ? frames[frameIndex].observation : (lastState && lastState.run && lastState.run.observation);
  const grid = observation && observation.sight;
  if (drag || !grid || !Number.isFinite(grid.cell) || !grid.w || !grid.h) { canvas.title = ''; return; }
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(rect.width / canvas.width, rect.height / canvas.height);
  const width = canvas.width * scale, height = canvas.height * scale;
  const left = rect.left + (rect.width - width) / 2, top = rect.top + (rect.height - height) / 2;
  let closest = null, distance = 144;
  for (const unit of observation.units || []) {
    const p = unit.position;
    if (!Array.isArray(p) || !Number.isFinite(p[0]) || !Number.isFinite(p[2])) continue;
    const x = left + p[0] / (grid.w * grid.cell) * width, y = top + p[2] / (grid.h * grid.cell) * height;
    const d = (event.clientX - x) ** 2 + (event.clientY - y) ** 2;
    if (d < distance) { closest = unit; distance = d; }
  }
  canvas.title = closest ? `${unitName(closest)} · ${closest.owner === observation.player ? 'свой' : 'противник'} · #${closest.id}` : '';
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) mapWrap.addEventListener(name, () => { drag = null; mapWrap.classList.remove('dragging'); });
window.addEventListener('resize', applyMapTransform);
fetch('/unit-names.json', {cache: 'no-store'}).then(response => {
  if (!response.ok) throw new Error('Unit catalogue unavailable');
  return response.json();
}).then(names => { unitNames = names; if (lastState) render(lastState); }).catch(() => {});
if (token) refresh();
setInterval(refresh, 1000);

let liveBusy = false, liveUrl = null, liveSelected = false, cameraBusy = false, liveFrameTimes = [];
function selectView(live) {
  if (!live) { stopCamera(); clearCameraGestures(); }
  liveSelected = live; el('live-card').hidden = !live; el('map-card').hidden = live; el('events').hidden = live;
  for (const [id, selected] of [['tab-map', !live], ['tab-live', live]]) { el(id).classList.toggle('selected', selected); el(id).setAttribute('aria-pressed', String(selected)); }
  if (live) updateLive();
}
el('tab-map').addEventListener('click', () => selectView(false));
el('tab-live').addEventListener('click', () => selectView(true));
el('live-pause').addEventListener('click', () => sendControl('pause'));
el('live-resume').addEventListener('click', () => sendControl('resume'));
let cameraTimer = null, cameraDirection = null;
let liveDrag = null, pendingPanX = 0, pendingPanY = 0, pendingZoom = 0, wheelDelta = 0;
async function moveCamera(direction) {
  if (!connected || !running || cameraBusy || !liveSelected) return;
  cameraBusy = true;
  try { await request('/api/v1/camera', 'POST', typeof direction === 'string' ? {direction} : direction); }
  catch (error) { stopCamera(); clearCameraGestures(); notice(`Камера: ${error.message}`, true); }
  finally { cameraBusy = false; pumpCameraGestures(); }
}
function clearCameraGestures() {
  liveDrag = null; pendingPanX = 0; pendingPanY = 0; pendingZoom = 0; wheelDelta = 0;
  el('live-screen').classList.remove('dragging');
}
function pumpCameraGestures() {
  if (cameraBusy || !connected || !running || !liveSelected) return;
  if (pendingZoom) {
    const direction = pendingZoom > 0 ? 'zoom-in' : 'zoom-out';
    pendingZoom += pendingZoom > 0 ? -1 : 1;
    moveCamera(direction);
  } else {
    const dx = Math.max(-300, Math.min(300, Math.round(pendingPanX)));
    const dy = Math.max(-300, Math.min(300, Math.round(pendingPanY)));
    if (!dx && !dy) return;
    pendingPanX -= dx; pendingPanY -= dy;
    moveCamera({dx, dy});
  }
}
const liveScreen = el('live-screen');
liveScreen.addEventListener('pointerdown', event => {
  if (!connected || !running || !liveSelected || el('live-image').hidden || event.button !== 0 || liveDrag) return;
  event.preventDefault(); liveScreen.focus();
  liveDrag = {id: event.pointerId, x: event.clientX, y: event.clientY};
  liveScreen.setPointerCapture(event.pointerId); liveScreen.classList.add('dragging');
});
liveScreen.addEventListener('pointermove', event => {
  if (!liveDrag || event.pointerId !== liveDrag.id) return;
  const image = el('live-image'), rect = image.getBoundingClientRect();
  const width = Math.min(rect.width, rect.height * 1024 / 768);
  if (width <= 0) return;
  const scale = 1024 / width;
  pendingPanX = Math.max(-600, Math.min(600, pendingPanX + (event.clientX - liveDrag.x) * scale));
  pendingPanY = Math.max(-600, Math.min(600, pendingPanY + (event.clientY - liveDrag.y) * scale));
  liveDrag.x = event.clientX; liveDrag.y = event.clientY;
  pumpCameraGestures();
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) liveScreen.addEventListener(name, event => {
  if (liveDrag && liveDrag.id === event.pointerId) { liveDrag = null; liveScreen.classList.remove('dragging'); }
});
liveScreen.addEventListener('wheel', event => {
  if (!connected || !running || !liveSelected || el('live-image').hidden) return;
  event.preventDefault();
  const amount = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaMode === 2 ? event.deltaY * 120 : event.deltaY;
  wheelDelta = Math.max(-360, Math.min(360, wheelDelta + amount));
  const steps = Math.trunc(wheelDelta / 60);
  if (steps) { pendingZoom = Math.max(-6, Math.min(6, pendingZoom - steps)); wheelDelta -= steps * 60; pumpCameraGestures(); }
}, {passive: false});
function startCamera(direction) {
  if (cameraDirection === direction) return;
  stopCamera(); cameraDirection = direction; moveCamera(direction);
  cameraTimer = setInterval(() => moveCamera(direction), 220);
}
function stopCamera() {
  if (cameraTimer) clearInterval(cameraTimer);
  cameraTimer = null; cameraDirection = null;
}
for (const button of document.querySelectorAll('[data-camera]')) {
  button.addEventListener('pointerdown', event => { event.preventDefault(); button.setPointerCapture(event.pointerId); startCamera(button.dataset.camera); });
  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) button.addEventListener(event, stopCamera);
  button.addEventListener('click', event => { if (event.detail === 0) moveCamera(button.dataset.camera); });
}
const cameraKeys = {ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down'};
el('live-card').addEventListener('keydown', event => {
  if (cameraKeys[event.key] && !['INPUT', 'SELECT', 'TEXTAREA'].includes(event.target.tagName)) {
    event.preventDefault(); startCamera(cameraKeys[event.key]);
  }
});
el('live-card').addEventListener('keyup', event => { if (cameraKeys[event.key]) { event.preventDefault(); stopCamera(); } });
window.addEventListener('blur', () => { stopCamera(); clearCameraGestures(); });
async function updateLive() {
  if (liveBusy || !liveSelected) return;
  if (!connected || !running || !lastState || !lastState.run || !lastState.run.parameters || !lastState.run.parameters.live_view) {
    clearCameraGestures();
    el('live-image').hidden = true; el('live-empty').hidden = false; liveFrameTimes = [];
    text('live-status', running ? 'Эфир не включён' : 'Ожидание запуска'); return;
  }
  liveBusy = true;
  try {
    const response = await fetch('/api/v1/live-frame', {headers: {'X-Autonomind-Token': token}, cache: 'no-store'});
    if (!response.ok) throw new Error('Ожидание изображения');
    const blob = await response.blob();
    if (blob.type !== 'image/png') throw new Error('Неизвестный формат кадра');
    const url = URL.createObjectURL(blob);
    el('live-image').src = url; el('live-image').hidden = false; el('live-empty').hidden = true;
    if (liveUrl) URL.revokeObjectURL(liveUrl); liveUrl = url;
    const now = performance.now(); liveFrameTimes.push(now); liveFrameTimes = liveFrameTimes.filter(t => now - t < 3000);
    const rate = liveFrameTimes.length > 1 ? (liveFrameTimes.length - 1) * 1000 / (now - liveFrameTimes[0]) : 0;
    text('live-status', `В эфире · ${number(rate)} обновл./с`);
  } catch (error) { text('live-status', error.message); }
  finally { liveBusy = false; }
}
setInterval(updateLive, 100);
function updateLiveFullscreen() {
  const active = document.fullscreenElement === el('live-card');
  text('live-fullscreen', active ? 'Свернуть' : 'На весь экран');
  el('live-fullscreen').setAttribute('aria-pressed', String(active));
  el('live-fullscreen').setAttribute('aria-label', active ? 'Выйти из полноэкранного режима' : 'Развернуть трансляцию на весь экран');
}
el('live-fullscreen').addEventListener('click', async () => {
  try {
    if (document.fullscreenElement === el('live-card')) await document.exitFullscreen();
    else if (!document.fullscreenElement) await el('live-card').requestFullscreen();
    else notice('Сначала выйдите из текущего полноэкранного режима', true);
  } catch { notice('Полноэкранный режим недоступен в этом браузере', true); }
});
window.addEventListener('fullscreenchange', updateLiveFullscreen);

