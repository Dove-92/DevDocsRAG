// 执行生产内联 JS：DOM适配器；默认隔离HTTP/MySQL，显式离线模式为合成API。均不是浏览器实测。
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'static/index.html'), 'utf8');
const source = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map(x => x[1]).join('\n');
const base = 'http://127.0.0.1:8082';
const store = new Map([['darkMode', 'false'], ['devdocsrag.sessions', '["old-session"]'], ['devdocsrag.activeSession', 'old-session']]);
const requests = [];
const offline = process.env.DEVDOCS_FRONTEND_OFFLINE === '1';
let createdCount = 0;
const syntheticSessions = Array.from({length: 12}, (_, i) => ({
  session_id: String(i).padStart(8, '0') + '-synthetic', rounds: 1,
}));
// Same production JS assertions; this explicit mode does not open HTTP or MySQL.
async function request(url, options={}) {
  if (!offline) return fetch(url, options);
  const pathname = new URL(url, base).pathname;
  let data;
  if (pathname === '/api/sources') data = {sources: ['langchain', 'milvus', 'bge', 'transformers']};
  else if (pathname === '/api/sessions') data = {sessions: syntheticSessions};
  else if (pathname === '/api/create_session' && options.method === 'POST') {
    data = {session_id: 'new-' + (++createdCount) + '-synthetic'};
  } else if (pathname.startsWith('/api/history/') && !options.method) {
    const id = decodeURIComponent(pathname.split('/').pop());
    data = {history: syntheticSessions.some(s => s.session_id === id)
      ? [{question: 'Synthetic question ' + id, answer: 'Synthetic answer ' + id}] : []};
  } else if (pathname === '/_test/state') data = {initial: syntheticSessions, current: syntheticSessions};
  else throw new Error('Unexpected offline request: ' + pathname);
  return {ok: true, json: async () => structuredClone(data)};
}

class Element {
  constructor() {
    this.children = []; this.style = {}; this.dataset = {}; this.attributes = {};
    this.events = {}; this.value = ''; this.className = ''; this.hidden = false;
    this.classList = {
      add: name => { this.className += ' '+name; },
      remove: name => { this.className = this.className.split(' ').filter(x => x !== name).join(' '); },
      toggle: (name, on) => on ? this.classList.add(name) : this.classList.remove(name),
    };
  }
  set innerHTML(value) { this.html = value; this.children = []; }
  get innerHTML() { return this.html || ''; }
  get innerText() { return (this.textContent || this.innerHTML.replace(/<[^>]*>/g, '')) + this.children.map(x => x.innerText).join(''); }
  appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
  append(...children) { children.forEach(x => this.appendChild(x)); }
  replaceChildren() { this.children = []; }
  setAttribute(name, value) { this.attributes[name] = value; }
  addEventListener(name, fn) { this.events[name] = fn; }
  querySelectorAll(selector) {
    return this.children.flatMap(c => [ ...(c.className.split(' ').includes(selector.slice(1)) ? [c] : []), ...c.querySelectorAll(selector)]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0]; }
}

async function boot() {
  const nodes = new Map();
  const document = {body: new Element(), createElement: () => new Element(),
    getElementById: id => { if (!nodes.has(id)) nodes.set(id, new Element()); return nodes.get(id); },
    addEventListener: (_, fn) => { document.ready = fn; }};
  document.getElementById('sessionLimitMessage').hidden = true;
  document.getElementById('sessionLimitMessage').textContent = html.match(/id="sessionLimitMessage"[^>]*>([^<]+)/)[1];
  const context = vm.createContext({document, console, Map, Set,
    marked: {parse: value => value},
    localStorage: {getItem: k => store.get(k) ?? null, setItem: (k,v) => store.set(k,v), removeItem: k => store.delete(k)},
    alert: message => { throw new Error('Unexpected modal alert: '+message); },
    fetch: async (url, options={}) => { requests.push({url, method:options.method || 'GET'}); return request(new URL(url, base), options); },
  });
  vm.runInContext(source, context);
  await document.ready();
  return {nodes, run: text => vm.runInContext(text, context)};
}

async function main() {
  const checks = {};
  let page = await boot();
  const initial = Array.from(page.run('sessions.map(s=>s.session_id)'));
  assert.equal(initial.length, 10); checks.initial_ten = true;
  const createsBefore = requests.filter(r => r.method === 'POST').length;
  await page.run('createNewSession()');
  assert.equal(page.run('sessions.length'), 10);
  assert.equal(page.nodes.get('sessionLimitMessage').hidden, false);
  assert.match(page.nodes.get('sessionLimitMessage').innerText, /请先删除/);
  assert.equal(requests.filter(r => r.method === 'POST').length, createsBefore);
  checks.cap_notice_without_create_request = true;

  await page.run(`removeSession(${JSON.stringify(initial[1])})`);
  assert.equal(page.run('sessions.length'), 9);
  await page.run('loadHistory()');
  assert.equal(page.run('sessions.length'), 9);
  assert.equal(page.run(`sessions.some(s=>s.session_id===${JSON.stringify(initial[1])})`), false);
  checks.delete_to_nine_no_refill_after_metadata_refresh = true;

  while (page.run('sessions.length') > 4) await page.run('removeSession(sessions[sessions.length-1].session_id)');
  assert.equal(page.run('sessions.length'), 4);
  await page.run('removeSession(sessions[0].session_id)');
  assert.equal(page.run('sessions.length'), 3);
  checks.delete_available_at_four = true;

  await page.run('createNewSession()');
  assert.equal(page.run('sessions.length'), 4);
  const created = page.run('currentSessionId');
  assert(!initial.includes(created));
  assert.equal(page.run('sessions[0].session_id'), created);
  checks.create_after_removal = true;

  const target = page.run('sessions[1].session_id');
  const expected = await (await request(base+'/api/history/'+target)).json();
  await page.run(`selectSession(${JSON.stringify(target)})`);
  assert.equal(page.run('currentSessionId'), target);
  assert(page.nodes.get('chatHistory').innerText.includes(expected.history[0].question));
  assert(page.nodes.get('chatHistory').innerText.includes(expected.history[0].answer));
  checks.switch_and_restore_history = true;

  page.nodes.get('searchBox').value = target.slice(0,8);
  page.run('searchHistory()');
  assert.equal(page.nodes.get('historyList').children.filter(x => x.style.display !== 'none').length, 1);
  page.nodes.get('searchBox').value = '';
  page.run('searchHistory()');
  assert.equal(page.nodes.get('historyList').children.filter(x => x.style.display !== 'none').length, 4);
  checks.search_filters_entire_row_with_delete_button = true;

  page = await boot();
  assert.deepEqual(Array.from(page.run('sessions.map(s=>s.session_id)')), initial);
  checks.reload_restores_removed_saved_sessions = true;
  assert.deepEqual([...store.keys()], ['darkMode']);
  checks.no_session_ids_in_local_storage = true;
  assert.equal(requests.filter(r => r.method === 'DELETE').length, 0);
  const state = await (await request(base+'/_test/state')).json();
  assert.deepEqual(state.initial, state.current);
  checks.no_backend_delete_and_fixture_unchanged = true;

  const evidence = {mode: offline
    ? 'production JavaScript in Node VM with DOM adapter and synthetic API; no HTTP/MySQL/browser'
    : 'production JavaScript in Node VM with DOM adapter and real isolated HTTP/MySQL; not browser UI',
                    checks, total:Object.keys(checks).length, fixture:state};
  const output = process.env.RAG_RESULT_OUT || path.join(root,'eval/results/session_management_frontend_source_20261122.json');
  fs.writeFileSync(output, JSON.stringify(evidence,null,2), {flag:'wx'});
  console.log(JSON.stringify(evidence,null,2));
}
main().catch(error => {console.error(error); process.exitCode=1;});
