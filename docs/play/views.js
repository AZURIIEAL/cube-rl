// Draws the cube as nine circles and in 3D, and works out what the pointer is doing to each.
// The same geometry as game/view_circles.py and game/view_cube.py.
import { CIRCLE_DOTS, NAMES, STICKERS } from "./rules.js";

const PANEL = "#151b2b", LINE = "#54628a", MUTED = "#9aa7c2", GOLD = "#ffcd60", TEXT = "#ecf1fa";
const PLASTIC = [9, 11, 18], GOLD_RGB = [255, 205, 96];
// Up, front, right, back, left, down
const COLOURS = [[38, 176, 92], [232, 58, 66], [242, 244, 248], [255, 142, 38], [250, 218, 60], [48, 112, 240]];
const GROUP_AXIS = [1, 2, 0];
const TAU = Math.PI * 2;

const rgb = (colour, shade = 1) => `rgb(${colour.map(part => Math.round(part * shade)).join()})`;
const mix = (a, b, t) => a.map((part, i) => part + (b[i] - part) * t);
const slice = circle => [GROUP_AXIS[circle / 3 | 0], 1 - circle % 3];       // [axis, layer]
const circleAt = (axis, layer) => GROUP_AXIS.indexOf(axis) * 3 + 1 - layer;
const distance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const add = (p, q) => [p[0] + q[0], p[1] + q[1], p[2] + q[2]];

class Canvas {
  constructor(element) {
    this.element = element;
    this.context = element.getContext("2d");
    this.fit();
  }

  fit() {
    this.size = this.element.clientWidth || 400;
    const sharp = Math.min(3, window.devicePixelRatio || 1);
    this.element.width = this.element.height = Math.round(this.size * sharp);
    this.context.setTransform(sharp, 0, 0, sharp, 0, 0);
  }
}

// ---- Circles ----

const CENTRES = [[280, 260], [220, 160], [160, 260]];       // for the x, y and z axes
const MIDDLE = [220, 207], DOT = 10.5;
const LABEL_ANGLE = [30, -90, 150];
const radiusOf = layer => 130 - 30 * layer;

// Where a sticker sits: where its two circles cross. Also works part-way through a face's spin.
function crossing(place, normal) {
  const axis = normal.findIndex(Boolean);
  const [one, two] = [0, 1, 2].filter(i => i !== axis);
  const [x1, y1] = CENTRES[one], [x2, y2] = CENTRES[two];
  const r1 = radiusOf(place[one]), r2 = radiusOf(place[two]);
  const dx = x2 - x1, dy = y2 - y1, apart = Math.hypot(dx, dy);
  const along = (r1 * r1 - r2 * r2 + apart * apart) / (2 * apart);
  const across = Math.sqrt(r1 * r1 - along * along);
  const x = x1 + along * dx / apart, y = y1 + along * dy / apart;
  const options = [1, -1].map(s => [x + s * across * dy / apart, y - s * across * dx / apart]);
  options.sort((p, q) => distance(p, CENTRES[axis]) - distance(q, CENTRES[axis]));
  return options[normal[axis] > 0 ? 0 : 1];
}

const HOME = STICKERS.map(([place, normal]) => crossing(place, normal));

// The angle of each dot on each circle, always increasing clockwise
const ANGLES = CIRCLE_DOTS.map((dots, circle) => {
  const [cx, cy] = CENTRES[slice(circle)[0]];
  let last = null;
  return dots.map(i => {
    let angle = Math.atan2(HOME[i][1] - cy, HOME[i][0] - cx);
    while (last !== null && angle < last) angle += TAU;
    return last = angle;
  });
});

// The angle of a circle's dot after sliding it by `amount` quarter turns
function slidAngle(circle, index, amount) {
  const at = i => ANGLES[circle][((i % 12) + 12) % 12] + TAU * Math.floor(i / 12);
  const whole = Math.floor(amount), start = index + 3 * whole;
  return at(start) + (at(start + 3) - at(start)) * (amount - whole);
}

export class CirclesView extends Canvas {
  fit() {
    super.fit();
    this.scale = this.size / 490;
  }

  toScreen([x, y]) {
    return [this.size / 2 + (x - MIDDLE[0]) * this.scale, this.size / 2 + (y - MIDDLE[1]) * this.scale];
  }

  toDesign([x, y]) {
    return [(x - this.size / 2) / this.scale + MIDDLE[0], (y - this.size / 2) / this.scale + MIDDLE[1]];
  }

  // Where every dot is now, in design units
  dots(turn) {
    if (!turn) return HOME;
    const points = [...HOME], [axis, layer] = slice(turn.circle);
    const [cx, cy] = CENTRES[axis], radius = radiusOf(layer);
    CIRCLE_DOTS[turn.circle].forEach((sticker, index) => {
      const angle = slidAngle(turn.circle, index, turn.amount);
      points[sticker] = [cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)];
    });
    if (layer) {
      const rotate = spin(axis, turn.amount);
      STICKERS.forEach(([place, normal], sticker) => {
        if (normal[axis] === layer) points[sticker] = crossing(rotate(place), normal);
      });
    }
    return points;
  }

  draw(state, turn, hover) {
    const c = this.context;
    c.clearRect(0, 0, this.size, this.size);
    const lit = turn ? turn.circle : hover?.circle;
    for (let circle = 0; circle < 9; circle++) {
      const [axis, layer] = slice(circle);
      c.beginPath();
      c.arc(...this.toScreen(CENTRES[axis]), radiusOf(layer) * this.scale, 0, TAU);
      c.strokeStyle = circle === lit ? GOLD : LINE;
      c.lineWidth = circle === lit ? 3 : 1.5;
      c.stroke();
    }

    const small = Math.max(10, 13 * Math.min(1, this.scale));
    c.font = `600 ${small}px system-ui, sans-serif`;
    c.textAlign = "center";
    c.textBaseline = "middle";
    for (let circle = 0; circle < 9; circle++) {
      const [axis, layer] = slice(circle), angle = LABEL_ANGLE[axis] * Math.PI / 180;
      const [x, y] = this.toScreen([CENTRES[axis][0] + radiusOf(layer) * Math.cos(angle),
                                    CENTRES[axis][1] + radiusOf(layer) * Math.sin(angle)]);
      c.beginPath();
      c.arc(x, y, small * 0.8, 0, TAU);
      c.fillStyle = circle === lit ? GOLD : PANEL;
      c.fill();
      c.strokeStyle = circle === lit ? GOLD : LINE;
      c.lineWidth = 1;
      c.stroke();
      c.fillStyle = circle === lit ? PANEL : MUTED;
      c.fillText(NAMES[circle], x, y + 0.5);
    }

    this.dots(turn).forEach((point, sticker) => {
      const colour = COLOURS[state[sticker]], [x, y] = this.toScreen(point);
      const pointed = hover?.sticker === sticker;
      c.beginPath();
      c.arc(x, y, DOT * this.scale + 0.5, 0, TAU);
      c.fillStyle = rgb(colour);
      c.fill();
      c.strokeStyle = pointed ? TEXT : rgb(colour, 0.4);
      c.lineWidth = pointed ? 3 : 1.5;
      c.stroke();
    });
  }

  // What is under the pointer: {sticker}, {circle} or null. `reach` is larger for fingers.
  pick(point, reach = 3) {
    const at = this.toDesign(point);
    const gaps = HOME.map(home => distance(home, at)), nearest = Math.min(...gaps);
    if (nearest <= DOT + reach) return { sticker: gaps.indexOf(nearest) };
    let best = { gap: Infinity };
    for (let circle = 0; circle < 9; circle++) {
      const [axis, layer] = slice(circle);
      const gap = Math.abs(distance(CENTRES[axis], at) - radiusOf(layer));
      if (gap < best.gap) best = { gap, circle };
    }
    return best.gap <= 4 + reach ? { circle: best.circle } : null;
  }

  drag(hit, point) {
    return new CircleDrag(this, hit, point);
  }
}

// Follows the pointer around a circle.
class CircleDrag {
  constructor(view, hit, point) {
    this.view = view;
    this.start = view.toDesign(point);
    this.sticker = hit.sticker;
    if (hit.circle !== undefined) this.hold(hit.circle);
  }

  angle(at) {
    const [cx, cy] = CENTRES[slice(this.circle)[0]];
    return Math.atan2(at[1] - cy, at[0] - cx);
  }

  hold(circle) {
    this.circle = circle;
    this.last = this.angle(this.start);
    this.dragged = 0;
    // Follow the dot that was grabbed, or the one nearest to where the line was grabbed
    const gaps = CIRCLE_DOTS[circle].map(i => distance(HOME[i], this.start));
    this.index = gaps.indexOf(Math.min(...gaps));
  }

  // Of the dot's two circles, the one that runs closest to the drag direction
  choose(at) {
    const [place, normal] = STICKERS[this.sticker];
    const move = [at[0] - this.start[0], at[1] - this.start[1]];
    const match = axis => {
      const x = HOME[this.sticker][0] - CENTRES[axis][0], y = HOME[this.sticker][1] - CENTRES[axis][1];
      return Math.abs(move[1] * x - move[0] * y) / Math.hypot(x, y);
    };
    const [one, two] = [0, 1, 2].filter(axis => !normal[axis]);
    const axis = match(one) >= match(two) ? one : two;
    return circleAt(axis, place[axis]);
  }

  // The turn so far, or null until the direction is clear
  move(point) {
    const at = this.view.toDesign(point);
    if (this.circle === undefined) {
      if (distance(at, this.start) < 5) return null;
      this.hold(this.choose(at));
    }
    const angle = this.angle(at), step = angle - this.last + Math.PI;
    this.dragged += step - TAU * Math.floor(step / TAU) - Math.PI;
    this.last = angle;
    // Which amount slides the grabbed dot this far? The angle always grows with the amount.
    const home = slidAngle(this.circle, this.index, 0);
    let low = -8, high = 8;
    for (let i = 0; i < 24; i++) {
      const middle = (low + high) / 2;
      if (slidAngle(this.circle, this.index, middle) - home < this.dragged) low = middle;
      else high = middle;
    }
    return { circle: this.circle, amount: (low + high) / 2 };
  }
}

// ---- 3D cube ----

const DISTANCE = 11;                    // from the camera to the middle of the cube, in cubies
const LIGHT = [0.35, 0.85, 0.55].map(part => part / Math.hypot(0.35, 0.85, 0.55));
const CUBIES = [-1, 0, 1].flatMap(x => [-1, 0, 1].flatMap(y => [-1, 0, 1].map(z => [x, y, z])));
const NORMALS = [0, 1, 2].flatMap(axis => [1, -1].map(s => [0, 1, 2].map(i => i === axis ? s : 0)));
const STICKER_AT = new Map(STICKERS.map((sticker, i) => [sticker.join(), i]));

// A rounded square on one side of a cubie
function faceShape(normal, half, corner, lift) {
  const axis = normal.findIndex(Boolean), points = [];
  for (let quarter = 0; quarter < 4; quarter++) {
    const middle = Math.PI / 4 + quarter * Math.PI / 2;
    for (let k = 0; k < 5; k++) {
      const angle = (quarter + k / 4) * Math.PI / 2, point = [0, 0, 0];
      point[(axis + 1) % 3] = Math.sign(Math.cos(middle)) * (half - corner) + corner * Math.cos(angle);
      point[(axis + 2) % 3] = Math.sign(Math.sin(middle)) * (half - corner) + corner * Math.sin(angle);
      point[axis] = normal[axis] * lift;
      points.push(point);
    }
  }
  return points;
}

const SIDES = NORMALS.map(normal => faceShape(normal, 0.5, 0.07, 0.5));
const LABELS = NORMALS.map(normal => faceShape(normal, 0.42, 0.12, 0.505));

// Returns a function that turns a point by `amount` quarter turns, clockwise on the circles
function spin(axis, amount) {
  const a = (axis + 1) % 3, b = (axis + 2) % 3;
  const cos = Math.cos(amount * Math.PI / 2), sin = Math.sin(amount * Math.PI / 2);
  return point => {
    const moved = [...point];
    moved[a] = point[a] * cos + point[b] * sin;
    moved[b] = point[b] * cos - point[a] * sin;
    return moved;
  };
}

const still = point => point;

export class CubeView extends Canvas {
  constructor(element) {
    super(element);
    this.shown = [];                    // what was drawn, back to front, for finding the pointer
    this.aim(0.62, 0.5);
  }

  aim(yaw, pitch) {
    this.yaw = yaw;
    this.pitch = Math.max(-1.5, Math.min(1.5, pitch));
    const [sy, cy, sp, cp] = [Math.sin(yaw), Math.cos(yaw), Math.sin(this.pitch), Math.cos(this.pitch)];
    this.look = [[cy, 0, -sy], [-sp * sy, cp, -sp * cy], [cp * sy, sp, cp * cy]];
    this.eye = this.look[2].map(part => part * DISTANCE);
  }

  orbit(dx, dy) {
    this.aim(this.yaw - dx * 0.01, this.pitch + dy * 0.01);
  }

  project(point) {
    const size = this.size * 0.152 * DISTANCE / (DISTANCE - dot(this.look[2], point));
    return [this.size / 2 + dot(this.look[0], point) * size, this.size / 2 - dot(this.look[1], point) * size];
  }

  polygon(points, fill, edge) {
    const c = this.context;
    c.beginPath();
    points.forEach(point => c.lineTo(...point));
    c.closePath();
    c.fillStyle = fill;
    c.fill();
    if (edge) {
      c.strokeStyle = edge;
      c.lineWidth = 3;
      c.stroke();
    }
  }

  draw(state, turn, hover) {
    this.context.clearRect(0, 0, this.size, this.size);
    this.shown = [];
    const [axis, layer] = turn ? slice(turn.circle) : [1, null];
    const turned = turn ? spin(axis, turn.amount) : still;
    const lit = turn ? turn.circle : hover?.circle;
    const [litAxis, litLayer] = lit === undefined ? [0, null] : slice(lit);

    // Slices can't cut through each other, so draw whole slices from the farthest to the nearest
    const order = CUBIES.map(cubie => {
      const rotate = cubie[axis] === layer ? turned : still, centre = rotate(cubie);
      return { cubie, rotate, slice: Math.abs(cubie[axis] - this.eye[axis]),
               far: Math.hypot(...centre.map((part, i) => part - this.eye[i])) };
    }).sort((p, q) => q.slice - p.slice || q.far - p.far);

    for (const { cubie, rotate } of order) {
      const plastic = cubie[litAxis] === litLayer ? mix(PLASTIC, GOLD_RGB, 0.75) : PLASTIC;
      NORMALS.forEach((normal, n) => {
        const sticker = STICKER_AT.get([cubie, normal].join());
        if (sticker === undefined && !turn) return;             // an inside wall, hidden
        const facing = rotate(normal);
        const face = rotate(cubie.map((part, i) => part + normal[i] / 2));
        if (dot(facing, this.eye.map((part, i) => part - face[i])) <= 0) return;      // facing away
        const shade = 0.72 + 0.28 * Math.max(0, dot(facing, LIGHT));
        const side = SIDES[n].map(point => this.project(rotate(add(point, cubie))));
        this.polygon(side, rgb(sticker === undefined ? PLASTIC : plastic, shade));
        this.shown.push({ side, sticker });
        if (sticker === undefined) return;
        const label = LABELS[n].map(point => this.project(rotate(add(point, cubie))));
        this.polygon(label, rgb(COLOURS[state[sticker]], shade), hover?.sticker === sticker ? TEXT : null);
      });
    }
  }

  // The sticker under the pointer, as {sticker}, or null
  pick([x, y]) {
    for (const { side, sticker } of [...this.shown].reverse()) {
      const crosses = side.map(([px, py], i) => {
        const [qx, qy] = side[(i + 1) % side.length];
        return (qx - px) * (y - py) - (qy - py) * (x - px);
      });
      if (crosses.every(cross => cross >= 0) || crosses.every(cross => cross <= 0)) {
        return sticker === undefined ? null : { sticker };
      }
    }
    return null;
  }

  drag(hit, point) {
    return new CubeDrag(this, hit, point);
  }
}

// Pulls a sticker across the cube's face.
class CubeDrag {
  constructor(view, hit, point) {
    this.start = point;
    const [place, normal] = STICKERS[hit.sticker];
    const surface = place.map((part, i) => part + normal[i] / 2);
    this.options = [0, 1, 2].filter(axis => !normal[axis]).map(axis => {
      // Which way, and how far, the sticker moves on screen in a clockwise quarter turn
      const along = spin(axis, 1)(normal);
      const [before, after] = [-0.5, 0.5].map(s => view.project(surface.map((part, i) => part + s * along[i])));
      const pull = [0, 1].map(i => (after[i] - before[i]) * 1.5 * Math.PI / 2);
      return { circle: circleAt(axis, place[axis]), pull, length: Math.hypot(...pull) };
    });
  }

  move(point) {
    const move = [point[0] - this.start[0], point[1] - this.start[1]];
    const along = ({ pull }) => move[0] * pull[0] + move[1] * pull[1];
    if (!this.held) {
      if (Math.hypot(...move) < 6) return null;
      const match = option => Math.abs(along(option)) / option.length;
      this.held = match(this.options[0]) >= match(this.options[1]) ? this.options[0] : this.options[1];
    }
    return { circle: this.held.circle, amount: along(this.held) / this.held.length ** 2 };
  }
}
