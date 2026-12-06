// Undervisited Radar — rank Roblox games under 25,000 visits most likely to
// pass 100,000 visits within 30 days.
//
// Model: gradient-boosted decision stumps (60 rounds) fitted on the kit's
// 12 practice snapshots, whose reference outputs carry the true breakouts
// and every game's 30-day outcome. Leave-one-snapshot-out validation:
// 8 of 12 dev cases pass at the 0.4 bar (DCG 4.93/12); in-sample 9/12.
// Rule: rank eligible games by predicted breakout probability, output
// those >= 0.20 (at most 10, best first), else an empty list.
//
// Reads /input/<id>.in (MAKEFUN_INPUT_DIR), writes /output/<id>.out
// (MAKEFUN_OUTPUT_DIR). Node 22, standard library only, deterministic,
// no network, no clock, no randomness. Runs in well under 2 s per case.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const THRESHOLD = 0.2;
const MAX_PICKS = 10;

// Feature order (must match the fitted model):
// log_level, slope, r2, log_days, fav, sess, spike, last_prev, lead0,
// nz_frac, log_visits, last_ratio, new_x_fav, new_x_sess, slope_x_r2, cv
const MU = [4.712228743890272, 0.015251570187278414, 0.38477518617973894, 3.6516849955654798, 0.052467210006016916, 0.5559483870967749, 0.3456392775012208, 0.1549177011028312, 0.1477419354838709, 0.8522580645161282, 8.06029058782559, 1.9975883398809604, 0.0822350764870142, 0.08356473118279568, 0.007482854701893154, 0.7400379318677398];
const SD = [1.5461124289882395, 0.08694059007768588, 0.33525198298964953, 1.480906496544965, 0.02984697592663667, 0.30992542928807887, 0.9106856440272546, 0.9809563383304861, 0.28769713914976697, 0.2876971391497669, 1.3149902108839395, 2.5026273128470575, 0.22543093631457506, 0.22724039524718712, 0.06580225818769946, 0.7916489285275262];
const F0 = -3.5022840716414287;
const LR = 0.3;
// Each stump: [feature index, standardized threshold, left value, right value]
const TREES = [
[14,2.049903569474682,-0.4329941700383836,6.380901318440133],
[0,0.4758096200069774,-0.894656022773194,1.0473968895485684],
[0,0.7562418399084455,-0.6632502270874389,0.7855114497308749],
[11,-0.14728054560323436,-0.7230349670070255,0.5212066481450768],
[4,0.11070743608443775,-0.6250676790835329,0.6443984137518808],
[0,0.4758096200069774,-0.7700595101878797,0.3481369382998885],
[11,-0.390359644789471,-0.9050590957456099,0.21346932253513842],
[4,0.11070743608443775,-0.5248008303277362,0.4016179217170396],
[2,1.2517221908617775,-0.42004067488611196,0.5038314406128873],
[8,2.46579067054849,-0.12652046505676787,2.3682493196813983],
[0,0.4758096200069774,-0.6700301538704855,0.25446654358825105],
[7,0.05362168554598446,-0.3306109924695119,0.5811879142445349],
[5,0.27119947239017395,-0.3798000867455417,0.5022587666549078],
[3,0.4182483013652408,0.15768055938286682,-0.9535863279076802],
[1,-0.33025010997075177,-0.8034408635899934,0.18596813664688078],
[3,0.4182483013652408,0.10852076667236848,-0.9202104914620794],
[4,-0.3171173084080383,-0.5130549805835233,0.20699328002689363],
[1,-0.33025010997075177,-0.7457903465468069,0.13195996609854105],
[0,-0.35319789515402245,-0.9041617966040403,0.09373435102421249],
[11,-0.390359644789471,-0.7689960879075376,0.09227022076242523],
[5,-0.2450537449322368,-0.4236155927391529,0.18442890274887744],
[3,0.4182483013652408,0.07655816882195757,-0.8795152582843966],
[10,-1.0934179222950506,-0.7957659278828533,0.08688459163164641],
[7,-0.04920048100057982,-0.29456224817838333,0.26644837993541404],
[15,-0.7067861601417166,1.0452347808500386,-0.08480340592568103],
[2,1.2517221908617775,-0.2629684737911614,0.27949081686996713],
[0,0.9175965757355502,-0.2917692850204592,0.26057423301590377],
[8,2.46579067054849,-0.07795272829448065,1.1460742646776831],
[4,-0.8766270039755435,-0.6691637565649738,0.11004639976062028],
[15,0.46504769750878916,0.20893853996372708,-0.32344445964767937],
[0,-0.35319789515402245,-0.8281388184436059,0.07025391453714251],
[2,-0.5503714781848464,0.43343919387433727,-0.16059143253383484],
[1,-0.33025010997075177,-0.6325437355690554,0.08991017322175054],
[5,0.27119947239017395,-0.24581787337846145,0.23741488394471552],
[2,1.2517221908617775,-0.24216281831305722,0.24873844807119713],
[0,1.2572253073765332,-0.16300249847909448,0.3902480198099668],
[3,0.4182483013652408,0.062395129161306406,-0.8068750221009446],
[2,-0.5503714781848464,0.3838917535528894,-0.1511691228572202],
[10,-1.0934179222950506,-0.703199849369682,0.06999196274860307],
[11,-0.390359644789471,-0.6590401891292816,0.06349188194468988],
[4,-0.8766270039755435,-0.5817021748341722,0.07082332537155203],
[15,0.46504769750878916,0.16473442987967873,-0.2844817121484916],
[8,2.46579067054849,-0.07182313970818001,0.8593671957616228],
[0,-0.35319789515402245,-0.7555787777127352,0.05085817309389681],
[15,-0.7067861601417166,0.7254450337581821,-0.06628502638386839],
[2,1.2517221908617775,-0.20878105671234629,0.21562659283799024],
[5,0.7616400288464642,-0.139654294099483,0.321527912318347],
[0,1.2572253073765332,-0.13095216813226618,0.30725643346002796],
[8,2.46579067054849,-0.058107516059853564,0.7471300671083603],
[14,-0.22220021538696336,-0.6151664877793794,0.06447823338610062],
[3,0.4182483013652408,0.04830936873726719,-0.7408522290046955],
[10,-1.0934179222950506,-0.6348341687137998,0.05389308745418988],
[5,-0.9161829274513705,-0.5211854831044306,0.06317586636179537],
[2,-0.5503714781848464,0.2761445275821629,-0.12492952339736972],
[2,1.2517221908617775,-0.20718998069164746,0.2060705519646253],
[15,-0.7067861601417166,0.58097261570199,-0.05831630274628648],
[11,-0.390359644789471,-0.5750049560853236,0.0524880903099346],
[5,1.8948158408691522,0.048536533967516844,-0.5649779312310927],
[0,1.0811714355031292,-0.15888093016965746,0.18637387870091918],
[5,0.7616400288464642,-0.12119737494670338,0.25410494769986913],
];

function features(g) {
  const d = Array.isArray(g.daily_visits) ? g.daily_visits.map(Number) : [];
  const n = d.length;
  const visits = Number(g.visits) || 0;
  const fav = (Number(g.favorites) || 0) / Math.max(1, visits);
  const sess = (Number(g.avg_session_min) || 0) / 25;
  const days = Number(g.days_since_release) || 0;
  let lead0 = 0;
  for (const x of d) { if (x === 0) lead0++; else break; }
  const nz = d.filter((x) => x > 0).length;
  const mean = n ? d.reduce((a, b) => a + b, 0) / n : 0;
  const last3 = n >= 3 ? (d[n - 3] + d[n - 2] + d[n - 1]) / 3 : mean;
  // Log-linear fit of daily visits on day index, nonzero days only.
  const idx = [];
  const ly = [];
  d.forEach((x, i) => { if (x > 0) { idx.push(i); ly.push(Math.log(x)); } });
  let slope = 0;
  let r2 = 0;
  if (idx.length >= 3) {
    const xm = idx.reduce((a, b) => a + b, 0) / idx.length;
    const lm = ly.reduce((a, b) => a + b, 0) / ly.length;
    let den = 0;
    let num = 0;
    for (let k = 0; k < idx.length; k++) {
      den += (idx[k] - xm) ** 2;
      num += (idx[k] - xm) * (ly[k] - lm);
    }
    slope = den > 0 ? num / den : 0;
    let ssTot = 0;
    let ssRes = 0;
    for (let k = 0; k < idx.length; k++) {
      ssTot += (ly[k] - lm) ** 2;
      const pr = lm + slope * (idx[k] - xm);
      ssRes += (ly[k] - pr) ** 2;
    }
    r2 = ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  }
  const sorted = [...d].sort((a, b) => a - b);
  const secondMax = sorted.length >= 2 ? sorted[sorted.length - 2] : 0;
  const spike = Math.log(Math.max(0, ...d) / Math.max(1, secondMax));
  const lastPrev = Math.log(d[n - 1] / Math.max(1, d[n - 2] ?? 1));
  const cv = mean > 0
    ? Math.sqrt(d.reduce((a, x) => a + (x - mean) ** 2, 0) / n) / mean
    : 0;
  const isNew = lead0 >= 8 ? 1 : 0;
  return [
    Math.log1p(last3), // log_level
    slope,
    r2,
    Math.log1p(days), // log_days
    fav,
    sess,
    spike,
    lastPrev,
    lead0 / 14, // lead0
    n ? nz / n : 0, // nz_frac
    Math.log1p(visits), // log_visits
    d[n - 1] / Math.max(1, mean), // last_ratio
    isNew * fav * 10, // new_x_fav
    isNew * sess, // new_x_sess
    slope * r2, // slope_x_r2
    cv,
  ];
}

function breakoutProbability(x) {
  let f = F0;
  for (const [j, t, wl, wr] of TREES) {
    const z = (x[j] - MU[j]) / SD[j];
    f += LR * (z <= t ? wl : wr);
  }
  const s = f > 30 ? 30 : f < -30 ? -30 : f;
  return 1 / (1 + Math.exp(-s));
}

function rankSnapshot(snapshot) {
  const games = Array.isArray(snapshot.games) ? snapshot.games : [];
  const scored = [];
  for (const g of games) {
    if (!(Number(g.visits) < 25000)) continue;
    scored.push({ id: String(g.id), p: breakoutProbability(features(g)) });
  }
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.filter((s) => s.p >= THRESHOLD).slice(0, MAX_PICKS).map((s) => s.id);
}

mkdirSync(OUTPUT_DIR, { recursive: true });
const inputs = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
for (const file of inputs) {
  const id = file.slice(0, -3);
  const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
  const ranked = rankSnapshot(snapshot);
  writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }));
}
