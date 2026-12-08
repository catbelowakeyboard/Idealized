'use strict';
// The Warnings tab: warning polygons drawn by hand on the running model (warnings_auto.add_manual), and every
// warning in force (the automatic ones too), each one deletable.

const Warn = (() => {
  // each product the tab offers: code, name, and the valid minutes, wind gust (mph) and hail (in) it starts with
  const PRODUCTS = [['SPS', 'Special weather statement', 30, 50, 0.5],
    ['SVR', 'Severe thunderstorm warning', 45, 60, 1], ['SVRC', 'Severe thunderstorm (considerable)', 45, 70, 1.75],
    ['SVRD', 'Severe thunderstorm (destructive)', 45, 80, 2.75], ['TOR', 'Tornado warning (radar indicated)', 30, 60, 0.75],
    ['TORR', 'Tornado warning (observed)', 30, 60, 1], ['TORP', 'Tornado warning (PDS)', 30, 70, 1.75],
    ['TORE', 'Tornado emergency', 30, 80, 2.75]];
  const NAME = Object.fromEntries(PRODUCTS.map(p => [p[0], p[1]]));
  const color = code => S.warnColors[(WARN_STYLE[code] || WARN_STYLE.SVR)[0]] || '#ff0';
  let draft = null;              // the corners clicked so far (km), while drawing

  function init() {
    $('wnCode').innerHTML = PRODUCTS.map(([c, l]) => `<option value="${c}">${l}</option>`).join('');
    $('wnCode').value = 'SVR';
    $('wnCode').onchange = defaults;
    defaults();
    $('toolWarn').onclick = () => { draft = []; setTool('warnpoly'); };
    $('wnDeleteMine').onclick = () => removeWhere(w => w.manual, 'drawn ');
    $('wnDeleteAll').onclick = () => removeWhere(() => true, '');
    $('wnList').addEventListener('click', e => {
      const b = e.target.closest('button[data-wdel]');
      if (b) remove([+b.dataset.wdel]);
    });
    onPoll();
  }

  function defaults() {
    const p = PRODUCTS.find(p => p[0] === $('wnCode').value) || PRODUCTS[1];
    $('wnMinutes').value = p[2]; $('wnMph').value = p[3]; $('wnHail').value = p[4];
  }

  const inForce = () => (runActive() && S.run && S.run.warnings ? S.run.warnings.filter(w => w.active) : []);

  // ---------------------------------------------------------------- drawing
  function click(x, y) { (draft = draft || []).push([x, y]); map.redraw(); }

  function cancel() { draft = null; }

  async function finish() {
    const P = (draft || []).filter((p, i, a) => !i || Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) > 0.2);
    draft = null;
    setTool('pan');
    if (P.length < 3) { alert('A warning polygon needs at least three corners.'); return; }
    if (!runActive()) { alert('Warnings go on a running model: launch a run first.'); return; }
    const num = (id, lo, hi) => Math.min(hi, Math.max(lo, +$(id).value || 0));
    try {
      await api('/api/run/warning', { code: $('wnCode').value, poly: P, minutes: num('wnMinutes', 5, 240),
        mph: num('wnMph', 0, 200), hail: num('wnHail', 0, 6) });
    } catch (e) { alert('Warning: ' + e.message); }
  }

  function draw(g, m) {
    if (!draft || !draft.length) return;
    const pts = draft.map(([x, y]) => m.toScreen(x, y));
    g.save(); g.strokeStyle = g.fillStyle = color($('wnCode').value); g.lineWidth = 2; g.setLineDash([6, 4]);
    g.beginPath(); pts.forEach(([a, b], i) => i ? g.lineTo(a, b) : g.moveTo(a, b)); g.stroke();
    g.setLineDash([]);
    for (const [a, b] of pts) { g.beginPath(); g.arc(a, b, 3, 0, 2 * Math.PI); g.fill(); }
    g.restore();
  }

  // ---------------------------------------------------------------- the list, deleting
  async function remove(ids) {
    if (!ids.length) return;
    try { await api('/api/run/warning/remove', { ids }); } catch (e) { alert('Delete warning: ' + e.message); }
  }

  function removeWhere(keep, what) {
    const ids = inForce().filter(keep).map(w => w.id);
    if (ids.length && confirm(`Delete ${ids.length} ${what}warning${ids.length === 1 ? '' : 's'}?`)) remove(ids);
  }

  function onPoll() {
    const list = inForce().sort((a, b) => b.t0 - a.t0);
    const left = w => Math.max(0, Math.round((w.t1 - (S.run.t || 0)) / 60));
    setHTML('wnList', !runActive() ? '<div class="hint">Warnings go on a running model: launch a run first.</div>'
      : list.map(w => `<div class="item"><div><b style="color:${color(w.code)}">${w.code}</b> #${w.id} ` +
        `<span class="meta">${esc(NAME[w.code] || w.code)} · ${w.manual ? 'drawn' : 'automatic'} · ${left(w)} min left · ` +
        `${esc(w.hazard)}</span></div><button data-wdel="${w.id}">Delete</button></div>`).join('')
        || '<div class="hint">No warnings in force.</div>');
    $('wnDeleteMine').disabled = !list.some(w => w.manual);
    $('wnDeleteAll').disabled = !list.length;
  }

  return { init, onPoll, click, cancel, finish, draw };
})();
