import { predictProba, sampleCare, mulberry32, gauss } from './model.js';
import { photoFeatures } from './imgfeat.js';

const H = 30, N = 400;
const [model, data, metrics] = await Promise.all(['model.json', 'data.json?v=3', 'metrics.json'].map(f => fetch(f).then(r => r.json())));
const { labels, demo, cfg } = data;
cfg.tau30 = metrics.tau_used ?? cfg.tau30;  // 検証で決めた救助者の共通のずれ(実績のある救助者)
cfg.tau30_first = metrics.first_time?.tau ?? cfg.tau30;  // 初めての救助者
// 特徴量は接頭辞つき(b_ 掲載の項目、p_ 写真)。画面では接頭辞なしの名前でも読めるようにする
for (const r of demo) for (const p of r.pets) for (const [k, v] of Object.entries(p.x)) if (k.startsWith('b_')) p.x[k.slice(2)] = v;
const app = document.getElementById('app');
const fmt = n => Math.round(n).toLocaleString('en-MY');
const rm = n => 'RM ' + fmt(n);

// 寄付の記録(このブラウザの中だけ。テストモード)
const store = {
  get(k) { try { return JSON.parse(localStorage.getItem('caredays:' + k)) ?? 0; } catch { return 0; } },
  set(k, v) { try { localStorage.setItem('caredays:' + k, JSON.stringify(v)); } catch { /* 保存できない環境でも動く */ } },
};

function species(x) { return x.Type === 1 ? 'dog' : 'cat'; }
function vetNeeds(x) {
  const out = [];
  if (x.Vaccinated !== 1) out.push(['Vaccination', cfg.vet.vaccine]);
  if (x.Dewormed !== 1) out.push(['Deworming', cfg.vet.deworm]);
  if (x.Sterilized !== 1 && x.Age >= 4) out.push(['Sterilisation', species(x) === 'dog' ? cfg.vet.sterilise_dog : cfg.vet.sterilise_cat]);
  return out;
}

// 救助者ごとの見込み:子ごとに残りの日数を引き、救助者の共通のずれ(τ)を合計に掛ける
function forecast(rescuer, seed = 1) {
  const rnd = mulberry32(seed);
  const pets = rescuer.pets.map(p => {
    const prob = predictProba(model, p.x);
    const care = sampleCare(prob, p.listed_days, H, N, rnd);
    const q = p.x.Quantity || 1;
    const sorted = Float64Array.from(care).sort();
    const mean = care.reduce((a, b) => a + b, 0) / N;
    const home30 = care.filter(c => c < H).length / N;
    return { ...p, prob, care, q, mean, lo: sorted[Math.floor(N * .1)], hi: sorted[Math.floor(N * .9)], home30, vet: vetNeeds(p.x), daily: cfg.daily_cost[species(p.x)] };
  });
  const totals = new Float64Array(N), costs = new Float64Array(N), careCosts = new Float64Array(N);
  const perDay = Array.from({ length: N }, () => new Float64Array(H));
  const vetTotal = pets.reduce((s, p) => s + p.q * p.vet.reduce((a, v) => a + v[1], 0), 0);
  for (let s = 0; s < N; s++) {
    const tau = rescuer.first_time ? cfg.tau30_first : cfg.tau30;
    const m = Math.exp(tau * gauss(rnd) - tau ** 2 / 2);
    let t = 0, c = 0;
    for (const p of pets) {
      const d = p.care[s];
      t += p.q * d; c += p.q * d * p.daily;
      for (let j = 0; j < Math.min(H, Math.ceil(d)); j++) perDay[s][j] += p.q;
    }
    totals[s] = t * m; careCosts[s] = c * m; costs[s] = c * m + vetTotal;
    for (let j = 0; j < H; j++) perDay[s][j] *= m;
  }
  const pct = (arr, q) => Float64Array.from(arr).sort()[Math.min(N - 1, Math.floor(N * q))];
  const dayMean = [], dayHi = [];
  for (let j = 0; j < H; j++) {
    const col = perDay.map(r => r[j]);
    dayMean.push(col.reduce((a, b) => a + b, 0) / N); dayHi.push(pct(col, .9));
  }
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  return {
    pets, vetTotal,
    days: { mean: mean(totals), lo: pct(totals, .1), hi: pct(totals, .9) },
    perDay: mean(careCosts) / Math.max(1, mean(totals)),
    care: { mean: mean(careCosts), lo: pct(careCosts, .1), hi: pct(careCosts, .9), lo95: pct(careCosts, .025), hi95: pct(careCosts, .975) },
    cost: { mean: mean(costs), lo: pct(costs, .1), hi: pct(costs, .9), lo95: pct(costs, .025), hi95: pct(costs, .975) },
    dayMean, dayHi,
  };
}

const cache = new Map();
const fc = i => { if (!cache.has(i)) cache.set(i, forecast(demo[i], i + 1)); return cache.get(i); };

// 格子:列 = 日、下から「世話している子」の数。緑 = 見込み、黄 = 多めに出たとき(80% の上側)、墨 = 寄付で支えられた分
function ledger(f, funded) {
  const rows = Math.max(1, Math.ceil(Math.max(...f.dayHi)));
  let left = funded, html = '';
  for (let j = 0; j < H; j++) {
    const a = Math.round(f.dayMean[j]), b = Math.round(f.dayHi[j]);
    const cells = [];
    for (let r = rows; r >= 1; r--) {
      let cls = r <= a ? 'cell' : r <= b ? 'cell maybe' : 'cell empty';
      cells.push(cls);
    }
    // 寄付の日数は、1 日目の下から順に墨で塗る
    for (let k = cells.length - 1; k >= 0 && left > 0; k--) if (cells[k] === 'cell') { cells[k] = 'cell funded'; left--; }
    html += cells.map(c => `<span class="${c}"></span>`).join('');
  }
  return `<div class="ledger" role="img" aria-label="Animals expected in care on each of the next ${H} days">
    <div class="ledger-grid" style="--rows:${rows}">${html}</div>
    <div class="ledger-axis" style="--days:${H}"><span>Day 1</span><span>Day ${H}</span></div></div>
    <p class="key"><span><i class="a"></i>Expected in care</span><span><i class="b"></i>If adoptions run slow (1 in 10 months)</span><span><i class="c"></i>Already covered by supporters</span></p>`;
}

function rescuerView(idx = 0) {
  const r = demo[idx], f = fc(idx), funded = store.get('funded:' + idx);
  app.innerHTML = `
  <div class="picker"><label for="who">Rescuer</label>
    <select id="who">${demo.map((d, i) => `<option value="${i}" ${i === idx ? 'selected' : ''}>${d.name}, ${d.state}${d.first_time ? ' (new rescuer)' : ''}</option>`).join('')}</select></div>
  <h1>${r.name} will need about ${fmt(f.days.mean)} care days over the next ${H} days</h1>
  <p class="lede">That is food, shelter and daily care for ${f.pets.reduce((s, p) => s + p.q, 0)} animals until they find homes. In 8 months out of 10 the real number should land between ${fmt(f.days.lo)} and ${fmt(f.days.hi)} days.${r.first_time ? ' This rescuer is new, so the range is wider; it narrows as their own adoptions come in.' : ''}</p>
  <div class="overview">${ledger(f, funded)}
  <dl class="facts num">
    <div><dt>Daily care, next ${H} days</dt><dd>${rm(f.care.mean)}</dd><dd class="sub">likely ${rm(f.care.lo)} – ${rm(f.care.hi)}</dd></div>
    <div><dt>Vet work still to do</dt><dd>${rm(f.vetTotal)}</dd><dd class="sub">vaccination, deworming, sterilisation</dd></div>
    <div><dt>Covered by supporters</dt><dd>${fmt(funded)} of ${fmt(f.days.mean)} care days</dd></div>
  </dl></div>
  <h2>Animals in your care</h2>
  <div class="tablewrap"><table class="num"><thead><tr><th>Name</th><th>Animal</th><th class="r">Age</th><th class="r">Listed</th><th class="r">Home within ${H} days</th><th>Care days ahead</th><th>Vet work needed</th></tr></thead><tbody>
  ${f.pets.map(p => `<tr><td>${esc(p.name)}${p.q > 1 ? ` <span class="muted">(${p.q} animals)</span>` : ''}</td>
    <td>${species(p.x) === 'dog' ? 'Dog' : 'Cat'}, ${esc(labels.breed[p.x.Breed1] ?? 'mixed')}</td>
    <td class="r">${p.x.Age} mo</td><td class="r">${p.listed_days} days ago</td>
    <td class="r">${Math.round(p.home30 * 100)}%</td>
    <td><div class="range" title="${fmt(p.lo)}–${fmt(p.hi)} days, about ${fmt(p.mean)}"><span class="band" style="left:${p.lo / H * 100}%;width:${(p.hi - p.lo) / H * 100}%"></span><span class="mid" style="left:${p.mean / H * 100}%"></span></div><span class="muted">${fmt(p.mean)} of ${H}</span></td>
    <td>${p.vet.length ? p.vet.map(v => v[0]).join(', ') : '<span class="muted">Done</span>'}</td></tr>`).join('')}
  </tbody></table></div>
  <h2>Check last month's spending</h2>
  <p>Enter what you spent on these animals. Daily care is compared with the range the model expected; vet bills are compared with the vet work still listed. A number outside the range is not an accusation. It asks for a short note, so supporters can see the money matches the need.</p>
  <div class="check"><label for="spent">Daily care (RM)</label><input id="spent" type="number" min="0" step="10" inputmode="numeric">
    <label for="vetspent">Vet bills (RM)</label><input id="vetspent" type="number" min="0" step="10" inputmode="numeric" value="0">
    <button id="checkbtn">Compare with forecast</button></div>
  <div id="flag" class="flag" aria-live="polite"></div>
  <h2>Add an animal</h2>
  <p>Fill in a new listing to see how long it may stay in care. The model runs in your browser; nothing is sent anywhere.</p>
  ${addForm()}
  <div id="addres" class="result" aria-live="polite"></div>`;
  document.getElementById('who').onchange = e => { location.hash = '#rescuer/' + e.target.value; };
  document.getElementById('checkbtn').onclick = () => {
    const v = +document.getElementById('spent').value, vet = +document.getElementById('vetspent').value, el = document.getElementById('flag');
    if (!v) { el.className = 'flag low'; el.textContent = 'Enter what you spent on daily care, in ringgit.'; return; }
    const range = `${rm(f.care.lo95)} – ${rm(f.care.hi95)}`, msgs = [];
    let cls = 'ok';
    if (v > f.care.hi95) { cls = 'high'; msgs.push(`Daily care of ${rm(v)} is above the expected range (${range}). Add a note for supporters, such as new animals taken in.`); }
    else if (v < f.care.lo95) { cls = 'low'; msgs.push(`Daily care of ${rm(v)} is below the expected range (${range}). Did some animals find homes early? Update their listings so next month's goal is right.`); }
    else msgs.push(`Daily care of ${rm(v)} is within the expected range (${range}).`);
    if (vet > f.vetTotal) { cls = 'high'; msgs.push(`Vet bills of ${rm(vet)} are more than the vet work still listed (${rm(f.vetTotal)}). Attach the receipts.`); }
    el.className = 'flag ' + cls; el.textContent = msgs.join(' ');
  };
  wireForm(idx);
}

function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

const commonBreeds = { cat: [266, 265, 299, 292, 264, 254], dog: [307, 179, 109, 205, 103, 128] };
function addForm() {
  const yn = (id, l) => `<label>${l}<select id="${id}"><option value="1">Yes</option><option value="2" selected>No</option><option value="3">Not sure</option></select></label>`;
  return `<form class="form" id="add" onsubmit="return false">
    <label>Animal<select id="f_Type"><option value="2">Cat</option><option value="1">Dog</option></select></label>
    <label>Age (months)<input id="f_Age" type="number" min="0" max="240" value="3"></label>
    <label>Breed<select id="f_Breed1"></select></label>
    <label>Sex<select id="f_Gender"><option value="1">Male</option><option value="2">Female</option><option value="3">Group, mixed</option></select></label>
    <label>Size when grown<select id="f_MaturitySize"><option value="1">Small</option><option value="2" selected>Medium</option><option value="3">Large</option></select></label>
    <label>Fur<select id="f_FurLength"><option value="1">Short</option><option value="2">Medium</option><option value="3">Long</option></select></label>
    ${yn('f_Vaccinated', 'Vaccinated')}${yn('f_Dewormed', 'Dewormed')}${yn('f_Sterilized', 'Sterilised')}
    <label>Health<select id="f_Health"><option value="1">Healthy</option><option value="2">Minor injury</option><option value="3">Serious injury</option></select></label>
    <label>How many animals<input id="f_Quantity" type="number" min="1" max="20" value="1"></label>
    <label>Adoption fee (RM)<input id="f_Fee" type="number" min="0" max="3000" value="0"></label>
    <label>State<select id="f_State">${Object.entries(labels.state).map(([k, v]) => `<option value="${k}" ${v === 'Selangor' ? 'selected' : ''}>${v}</option>`).join('')}</select></label>
    <label>Photos in the listing<input id="f_PhotoAmt" type="number" min="0" max="30" value="3"></label>
    <label>Main photo (optional)<input id="f_photo" type="file" accept="image/*"></label>
    <label>Rescuer's track record<select id="f_hist"><option value="1">Use this rescuer's past adoptions</option><option value="0">First-time rescuer</option></select></label>
  </form>`;
}
function wireForm(idx = 0) {
  const breedSel = () => {
    const sp = document.getElementById('f_Type').value === '1' ? 'dog' : 'cat';
    document.getElementById('f_Breed1').innerHTML = commonBreeds[sp].map(b => `<option value="${b}">${labels.breed[b]}</option>`).join('');
  };
  breedSel();
  let photo = {};
  const useHist = () => document.getElementById('f_hist').value === '1';
  document.getElementById('f_photo').onchange = async e => {
    const f = e.target.files[0];
    photo = f ? await photoFeatures(f) : {};
    run();
  };
  const run = () => {
    const g = id => +document.getElementById('f_' + id).value;
    // 範囲の外の入力は計算せず、直し方を示す
    const raw = id => document.getElementById('f_' + id).value.trim();
    const checks = [['Age', 0, 240, 'Enter the age in months, from 0 to 240.'], ['Quantity', 1, 20, 'Enter how many animals are in the listing, from 1 to 20.'],
      ['Fee', 0, 3000, 'Enter the adoption fee in ringgit, from 0 to 3,000.'], ['PhotoAmt', 0, 30, 'Enter the number of photos, from 0 to 30.']];
    for (const [id, lo, hi, msg] of checks) {
      const v = raw(id);
      if (v === '' || !Number.isFinite(+v) || +v < lo || +v > hi) { document.getElementById('addres').innerHTML = `<span class="flag low">${msg}</span>`; return; }
    }
    const x = { Type: g('Type'), Age: g('Age'), Breed1: g('Breed1'), Breed2: 0, Gender: g('Gender'), Color1: 1, Color2: 0, Color3: 0,
      MaturitySize: g('MaturitySize'), FurLength: g('FurLength'), Vaccinated: g('Vaccinated'), Dewormed: g('Dewormed'), Sterilized: g('Sterilized'),
      Health: g('Health'), Quantity: g('Quantity'), Fee: g('Fee'), State: g('State'), VideoAmt: 0, PhotoAmt: g('PhotoAmt'), mixed: g('Breed1') === 307 ? 1 : 0, noname: 0, namelen: 5 };
    const xm = Object.fromEntries(Object.entries(x).map(([k, v]) => ['b_' + k, v]));
    for (const [k, v] of Object.entries(photo)) xm['p_' + k] = v;
    if (useHist() && !demo[idx].first_time) Object.assign(xm, demo[idx].hist);  // 救助者の実績(初めての救助者なら使わない)
    const p = predictProba(model, xm);
    const care = sampleCare(p, 0, H, N, mulberry32(7));
    const mean = care.reduce((a, b) => a + b, 0) / N;
    const w = p[0] + p[1], m = p[0] + p[1] + p[2], q3 = 1 - p[4];
    const sp = x.Type === 1 ? 'dog' : 'cat';
    document.getElementById('addres').innerHTML = `Home within a week: ${Math.round(w * 100)}%. Within a month: ${Math.round(m * 100)}%. Within three months: ${Math.round(q3 * 100)}%.<br>
      ${photo.w ? 'Photo read in your browser and used in the forecast. ' : 'Add the main photo to include its brightness, colour and sharpness. '}Expected care in the first ${H} days: ${fmt(mean * x.Quantity)} days, about ${rm(mean * x.Quantity * cfg.daily_cost[sp])} plus ${rm(vetNeeds(x).reduce((a, v) => a + v[1], 0) * x.Quantity)} of vet work.`;
  };
  document.getElementById('f_Type').onchange = () => { breedSel(); run(); };
  document.getElementById('add').oninput = run;
  run();
}

function alertBox(msg) { const p = document.createElement('p'); p.className = 'flag high'; p.textContent = msg; app.prepend(p); }

function supportView(arg) {
  if (arg === 'paid') {  // Stripe から戻ってきた
    const pend = store.get('pending');
    if (pend) { if (pend.vet) store.set('vet:' + pend.i, store.get('vet:' + pend.i) + 50); else store.set('funded:' + pend.i, store.get('funded:' + pend.i) + pend.d); store.set('pending', 0); }
  }
  app.innerHTML = `<h1>Pay for care days, not guesses</h1>
  <p class="lede">Each rescuer's goal is the number of care days their animals are expected to need this month. One care day covers food, shelter and daily care for one animal, about RM 6 for a cat and RM 9 for a dog.</p>
  <div class="supporters">${demo.map((r, i) => {
    const f = fc(i), funded = store.get('funded:' + i), goal = Math.round(f.days.mean), perDay = f.perDay, vetFunded = store.get('vet:' + i);
    return `<section class="rescue-row" aria-labelledby="r${i}">
      <div><h2 id="r${i}" style="margin-top:0">${r.name}, ${r.state}</h2>
      <p class="num">${fmt(funded)} of ${fmt(goal)} care days covered. ${r.pets.length} listings, ${rm(perDay)} per care day on average. Vet work still to do: ${rm(f.vetTotal)}${vetFunded ? `, ${rm(vetFunded)} covered` : ''}.</p>
      <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="${goal}" aria-valuenow="${funded}"><span style="width:${Math.min(100, funded / goal * 100)}%"></span></div></div>
      <div><button data-i="${i}" data-d="5">Cover 5 days (${rm(5 * perDay)})</button> <button class="quiet" data-i="${i}" data-d="30">Cover 30 days</button> <button class="quiet" data-i="${i}" data-vet="1">Pay toward vet work (RM 50)</button></div>
    </section>`;
  }).join('')}</div>
  <dialog id="pay"><form method="dialog"><p class="testbadge">Test mode</p><h3 id="paytitle"></h3><p id="paytext"></p><p class="muted">${cfg.checkout_url ? 'This opens Stripe Checkout in test mode. Use the card 4242 4242 4242 4242; no money moves.' : 'In the live system this opens Stripe Checkout. Here no card is asked for and no money moves.'}</p>
  <button value="ok">Confirm test payment</button> <button class="quiet" value="cancel">Cancel</button></form></dialog>`;
  const dlg = document.getElementById('pay');
  app.querySelectorAll('button[data-i]').forEach(b => b.onclick = () => {
    const i = +b.dataset.i, d = +b.dataset.d, f = fc(i), vet = !!b.dataset.vet;
    document.getElementById('paytitle').textContent = vet ? `Pay RM 50 toward vet work for ${demo[i].name}` : `Cover ${d} care days for ${demo[i].name}`;
    document.getElementById('paytext').textContent = vet ? `RM 50, paid to ${demo[i].name}'s vet fund. Vaccinations, deworming and sterilisation still due: ${rm(f.vetTotal)}.` : `${rm(d * f.perDay)}, paid to ${demo[i].name}'s care fund.`;
    const credit = () => { if (vet) store.set('vet:' + i, store.get('vet:' + i) + 50); else store.set('funded:' + i, store.get('funded:' + i) + d); };
    dlg.onclose = async () => {
      if (dlg.returnValue !== 'ok') return;
      if (!cfg.checkout_url) { credit(); supportView(); return; }
      // Stripe のテストモード:作業員(worker)でセッションを作って移動する。戻ってきたら記録する
      const r = await fetch(cfg.checkout_url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ rescuer: demo[i].name, kind: vet ? 'vet' : 'care', days: d, amount_rm: vet ? 50 : Math.round(d * f.perDay) }) });
      if (!r.ok) { alertBox(`Checkout could not start: ${await r.text()}`); return; }
      store.set('pending', { i, d, vet });
      location.href = (await r.json()).url;
    };
    dlg.showModal();
  });
}

function methodView() {
  // 数字はすべて src/report.py の検証(救助者で分けた 5 分割 × 3 回)が書いた metrics.json から
  const M = metrics, pct = v => Math.round(v * 100) + '%';
  const W = 380, Hh = 280, lo = 20, hi = 85, s = v => 44 + (v - lo) / (hi - lo) * (W - 60), t = v => Hh - 36 - (v - lo) / (hi - lo) * (Hh - 60);
  const ticks = [20, 40, 60, 80];
  const svg = `<svg viewBox="0 0 ${W} ${Hh}" width="100%" style="max-width:440px" role="img" aria-label="Average predicted against observed care days in ten groups of listings">
    ${ticks.map(v => `<line x1="${s(v)}" y1="${t(lo)}" x2="${s(v)}" y2="${t(lo) + 5}" stroke="#4A5A51"/><text x="${s(v)}" y="${t(lo) + 18}" text-anchor="middle">${v}</text>
      <line x1="${s(lo) - 5}" y1="${t(v)}" x2="${s(lo)}" y2="${t(v)}" stroke="#4A5A51"/><text x="${s(lo) - 9}" y="${t(v) + 4}" text-anchor="end">${v}</text>`).join('')}
    <line x1="${s(lo)}" y1="${t(lo)}" x2="${s(hi)}" y2="${t(hi)}" stroke="#B9D6C2" stroke-width="2"/>
    ${M.deciles.map(([p, o]) => `<circle cx="${s(p)}" cy="${t(o)}" r="5" fill="#2F7D4F"><title>predicted ${p}, observed ${o}</title></circle>`).join('')}
    <text x="${(s(lo) + s(hi)) / 2}" y="${Hh - 4}" text-anchor="middle">Predicted care days, first 100 days</text>
    <text x="4" y="14">Observed</text></svg>`;
  const [c1, c2] = M.coverage_shared;
  app.innerHTML = `<h1>How we check the numbers</h1>
  <p class="lede">A fundraising goal is a promise to supporters. These are the tests the forecast passes, measured on ${M.n_listings.toLocaleString('en-MY')} PetFinder.my listings from ${M.n_rescuers.toLocaleString('en-MY')} rescuers.</p>
  <h2>We test on rescuers the model has never seen</h2>
  <p>The same rescuer writes similar listings and finds homes through the same network. If their animals appear in both training and testing, the model looks better than it is. With a random split the model scores a quadratic kappa of ${M.qwk_random}; holding out whole rescuers drops it to ${M.qwk_rescuer}. Every number on this page uses held-out rescuers.</p>
  <h2>Predicted days match observed days</h2>
  <figure>${svg}<figcaption>Listings split into ten groups by predicted care days in the first 100 days. Each dot compares the group's average prediction with what happened. Dots on the line mean the forecast runs neither high nor low.</figcaption></figure>
  <h2>The range means what it says</h2>
  <p>Adding up each animal on its own gave an 80% range that held only ${pct(M.coverage_independent)} of the time. Animals of the same rescuer get adopted faster or slower together, so we add one shared factor per rescuer. Tuned on half of the ${M.rescuers_eval} rescuers with five or more listings and tested on the other half, the range held ${pct(c1.coverage)} and ${pct(c2.coverage)} of the time.</p>
  <h2>A track record makes the goal tighter</h2>
  <p>Most of the error in a rescuer's monthly total comes from the rescuer, not the animal: some networks rehome faster than others. When the forecast also knows how quickly a rescuer's other animals found homes, the typical error in a rescuer's 30-day total falls from ${pct(M.rescuer_error_30_no_history)} to ${pct(M.rescuer_error_30_with_history)} (a flat average for every animal: ${pct(M.rescuer_error_30_prior)}). First-time rescuers get the wider forecast until their own adoptions come in${M.first_time ? `; their range uses a larger shared factor and held ${pct(M.first_time.coverage_shared[0].coverage)} and ${pct(M.first_time.coverage_shared[1].coverage)} of the time on held-out rescuers` : ''}. Littermates listed together are left out of the track record, because their outcomes are not independent.</p>
  <h2>What the data cannot tell you</h2>
  <p>Vaccinated, sterilised and well-photographed animals waited longer, even within the same rescuer. The likely reason is that animals who wait long get vaccinated and photographed while they wait. So we do not claim that paying for a vaccine gets an animal adopted faster. Vet work appears in the budget because it has to be paid for, not because it changes the forecast.</p>
  <p>The listings come from the 2019 PetFinder.my Kaggle dataset and may not reflect today's adoption market. The data stops at 100 days, so longer stays are extrapolated. The cost of a care day is a public average that each rescuer should change to their own. The dataset has no listing dates, so the track record is built from a rescuer's other listings rather than strictly earlier ones; a live system would use only past adoptions.</p>`;
}

function route() {
  const [view, arg] = (location.hash.slice(1) || 'rescuer').split('/');
  document.querySelectorAll('.top nav a').forEach(a => a.toggleAttribute('aria-current', a.dataset.view === view) || a.setAttribute('aria-current', a.dataset.view === view ? 'page' : ''));
  document.querySelectorAll('.top nav a').forEach(a => { if (a.dataset.view === view) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  if (view === 'support') supportView(arg); else if (view === 'method') methodView(); else rescuerView(+(arg || 0));
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);
route();
