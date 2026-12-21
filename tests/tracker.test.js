const assert = require('assert');
// The tracker lives inside index.html so the page works as one file; pull it out.
const html = require('fs').readFileSync(require('path').join(__dirname, '../index.html'), 'utf8');
const src = html.slice(html.indexOf('// TRACKER START'), html.indexOf('// TRACKER END'));
const mod = { exports: {} };
new Function('module', src)(mod);
const Tracker = mod.exports;
const t = new Tracker({ confirmHits: 3 });
let r;
// A still cup and a person walking right, 10 fps
for (let i = 0; i < 20; i++) {
  r = t.update([
    { label: 'cup', score: 0.8, bbox: [100, 100, 50, 60] },
    { label: 'person', score: 0.9, bbox: [200 + i * 15, 50, 100, 300] },
  ], i * 100);
  if (i === 2) assert.strictEqual(r.appeared.length, 2, 'both confirmed on 3rd frame');
}
assert.strictEqual(r.tracks.length, 2);
const cup = r.tracks.find(x => x.label === 'cup');
const person = r.tracks.find(x => x.label === 'person');
assert.strictEqual(cup.id, 1); assert.strictEqual(person.id, 2);
assert.strictEqual(cup.moving, false, 'cup still');
assert.strictEqual(person.moving, true, 'person moving');
// Brief dropout of the cup keeps its id
r = t.update([{ label: 'person', score: 0.9, bbox: [500, 50, 100, 300] }], 2000);
r = t.update([{ label: 'cup', score: 0.8, bbox: [102, 101, 50, 60] }, { label: 'person', score: 0.9, bbox: [515, 50, 100, 300] }], 2300);
assert.strictEqual(r.tracks.find(x => x.label === 'cup').id, 1, 'cup kept id after dropout');
// Long absence drops the track and reports it as left
r = t.update([], 5000);
assert.strictEqual(r.left.length, 2); assert.strictEqual(r.tracks.length, 0);
// Two cups side by side get separate ids
const t2 = new Tracker({ confirmHits: 1 });
for (let i = 0; i < 5; i++) r = t2.update([
  { label: 'cup', score: 0.8, bbox: [100, 100, 50, 60] },
  { label: 'cup', score: 0.8, bbox: [300, 100, 50, 60] }], i * 100);
assert.deepStrictEqual(r.tracks.map(x => x.id).sort(), [1, 2]);
// One-frame false positive never shows
const t3 = new Tracker({ confirmHits: 3 });
r = t3.update([{ label: 'dog', score: 0.5, bbox: [0, 0, 10, 10] }], 0);
r = t3.update([], 100);
assert.strictEqual(r.tracks.length, 0); assert.strictEqual(r.left.length, 0);
console.log('all tracker tests passed');
// Jittery but still box is not "moving"; slow steady drift is
const t4 = new Tracker({ confirmHits: 1 });
let s = 7;
const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280 - 0.5);
for (let i = 0; i < 40; i++) r = t4.update([{ label: 'cup', score: 0.8, bbox: [100 + rnd() * 8, 100 + rnd() * 8, 80, 80] }], i * 66);
assert.strictEqual(r.tracks[0].moving, false, 'jitter is still');
const t5 = new Tracker({ confirmHits: 1 });
for (let i = 0; i < 40; i++) r = t5.update([{ label: 'cat', score: 0.9, bbox: [100 + i * 2.5, 100, 100, 100] }], i * 66);
assert.strictEqual(r.tracks[0].moving, true, 'slow drift (~0.4 sizes/s) is moving');
console.log('motion tests passed');
// Label flicker on the same object keeps one id and settles on the stronger name
const t6 = new Tracker({ confirmHits: 1 });
for (let i = 0; i < 10; i++) r = t6.update([{ label: i % 3 ? 'Bottle' : 'Drink', score: 0.6, bbox: [50, 50, 40, 120] }], i * 100);
assert.strictEqual(r.tracks.length, 1); assert.strictEqual(r.tracks[0].label, 'Bottle');
// trackId is written back on detections
const dets = [{ label: 'cup', score: 0.9, bbox: [0, 0, 10, 10] }];
new Tracker({ confirmHits: 1 }).update(dets, 0);
assert.strictEqual(dets[0].trackId, 1);
console.log('label tests passed');
