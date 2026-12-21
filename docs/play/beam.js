// Beam search, as in rl/search.py: keep the most promising cubes open at once until one is solved.
import { ACTIONS, TURNS } from "./rules.js";

const MOVES = ACTIONS.map(([circle, direction]) => TURNS[circle][direction]);

// Rename colours by the face their centre is on, for cubes whose centres have moved.
function relative(state) {
  const names = [];
  for (let face = 0; face < 6; face++) names[state[face * 9 + 4]] = face;
  return Uint8Array.from(state, colour => names[colour]);
}

function solvedAt(states, start) {
  for (let i = 0; i < 54; i++) if (states[start + i] !== (i / 9 | 0)) return false;
  return true;
}

const random = () => Uint32Array.from({ length: 54 * 6 }, () => Math.random() * 2 ** 32);
const [KEYS_A, KEYS_B] = [random(), random()];

// One number per cube, to spot the same cube reached in two ways.
function fingerprint(states, start) {
  let a = 0, b = 0;
  for (let i = 0; i < 54; i++) {
    const at = i * 6 + states[start + i];
    a ^= KEYS_A[at];
    b ^= KEYS_B[at];
  }
  return (a >>> 0) * 2 ** 21 + (b >>> 11);
}

// `score` takes a Uint8Array of cubes (54 colours each) and resolves to the estimated turns left.
// `onTurn` hears about each turn, and stops the search by returning false.
// Resolves to a list of actions, or null if there's no solution.
export async function beamSearch(score, state, width, onTurn = () => true, maxTurns = 40) {
  let beam = relative(state);
  if (solvedAt(beam, 0)) return [];
  const seen = new Set([fingerprint(beam, 0)]), steps = [];
  for (let turn = 1; turn <= maxTurns; turn++) {
    const parents = beam.length / 54;
    const children = new Uint8Array(parents * 12 * 54), picks = [], found = new Set();
    let count = 0;
    for (let child = 0; child < parents * 12; child++) {
      const from = (child / 12 | 0) * 54, to = count * 54, move = MOVES[child % 12];
      for (let i = 0; i < 54; i++) children[to + i] = beam[from + move[i]];
      if (solvedAt(children, to)) return trace(steps, child);
      const print = fingerprint(children, to);
      if (found.has(print) || seen.has(print)) continue;      // the next child overwrites this one
      found.add(print);
      picks.push(child);
      count++;
    }
    if (!count) return null;
    const guesses = await score(children.subarray(0, count * 54));
    const best = Uint32Array.from({ length: count }, (_, i) => i)
      .sort((a, b) => guesses[a] - guesses[b]).subarray(0, width);
    if (onTurn(turn, guesses[best[0]], count) === false) return null;
    beam = new Uint8Array(best.length * 54);
    best.forEach((child, i) => {
      beam.set(children.subarray(child * 54, child * 54 + 54), i * 54);
      seen.add(fingerprint(beam, i * 54));
    });
    steps.push(Uint32Array.from(best, child => picks[child]));
  }
  return null;
}

// Follow a solved child back to the start. Pick = parent's place in the beam * 12 + action.
function trace(steps, pick) {
  const actions = [pick % 12];
  for (let i = steps.length - 1; i >= 0; i--) {
    pick = steps[i][pick / 12 | 0];
    actions.push(pick % 12);
  }
  return actions.reverse();
}
