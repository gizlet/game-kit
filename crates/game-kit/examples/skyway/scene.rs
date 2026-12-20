use crate::{
    course::{Course, Point},
    mesh::Mesh,
    motion::Walker,
};
use std::f32::consts::TAU;

const INK: u32 = 0x233751;
const WHITE: u32 = 0xfff4d5;
const ORANGE: u32 = 0xff633e;
const GOLD: u32 = 0xffc039;
const MINT: u32 = 0x60f5c2;

fn pine(m: &mut Mesh, [x, y, z]: Point, size: f32) {
    m.spire([x, y, z], [0.13 * size, 0.09 * size, 0.6 * size], 0x885556);
    for (i, color) in [0x1d696b, 0x188379, 0x36a17e].into_iter().enumerate() {
        let layer = i as f32;
        m.spire(
            [x, y, z + size * (0.42 + 0.54 * layer)],
            [size * (0.72 - 0.14 * layer), 0., 1.25 * size],
            color,
        );
    }
}

fn islands(m: &mut Mesh) {
    for i in 0..28 {
        let t = i as f32 * 2.4;
        let r = 24. + (i * 17 % 28) as f32;
        let (x, y) = (14. + r * t.sin(), r * t.cos());
        let z = (i * 19 % 17) as f32 - 8.;
        let w = (i % 4) as f32 + 2.;
        m.spire([x, y, -38.], [w * 1.9, w, z + 38.], 0x527899);
        m.spire([x, y, z], [w * 1.02, w * 0.94, 0.7], 0x6ec99f);
        pine(m, [x, y, z + 0.7], 1.9);
        pine(m, [x - 1., y + 1.4, z + 0.7], 1.2);
        m.spire(
            [x + 4., y, -9. + t.sin() * 4.],
            [w * 1.7, w * 1.5, 1.6],
            0xfffcf1,
        );
    }
    // A small red and white beacon stands clear of the playable islands.
    for (i, color) in [WHITE, ORANGE, WHITE, ORANGE].into_iter().enumerate() {
        let r = 1.35 - i as f32 * 0.14;
        m.spire([36., -6., i as f32 * 1.75], [r, r - 0.14, 1.75], color);
    }
    m.spire([36., -6., -23.], [4., 2., 23.], 0x42697a);
    m.spire([36., -6., 7.], [1.23, 1.23, 0.3], INK);
    m.spire([36., -6., 7.3], [0.83, 0.83, 1.3], 0xffdc79);
    m.spire([36., -6., 8.6], [1.25, 0., 1.3], ORANGE);
}

pub fn landscape(c: &Course, decorated: bool) -> Mesh {
    let mut m = Mesh::default();
    m.sky();
    if decorated {
        islands(&mut m);
    }
    for b in &c.blocks {
        let [x, y, z] = b.top();
        let [w, d, h]: Point = std::array::from_fn(|i| b.max[i] - b.min[i]);
        let island = w > 4. && d > 4.;
        let step = d > 4. && w <= 2.;
        let cap = h.min(0.17);
        m.cuboid(
            [x, y, z - h * 0.5],
            [w, d, h],
            if island { 0x456579 } else { 0x43627c },
        );
        m.cuboid(
            [x, y, z - cap * 0.5 + 0.002],
            [w + 0.01, d + 0.01, cap],
            if island {
                0x87cb86
            } else if step {
                0xffdf99
            } else {
                ORANGE
            },
        );
        if !decorated {
            continue;
        }
        if island {
            // Paving, painted edge lines and grass run along the same walkable surface.
            let count = w.round() as usize;
            for j in 0..count {
                let px = b.min[0] + (j as f32 + 0.5) * w / count as f32;
                let color = [0xeedaa8, 0xf7e6bb, 0xf5dfae][j % 3];
                m.cuboid(
                    [px, y, z + 0.004],
                    [w / count as f32 - 0.018, 3.65, 0.003],
                    color,
                );
                for side in [-1., 1.] {
                    m.cuboid(
                        [px, y + side * 1.92, z + 0.005],
                        [0.82, 0.075, 0.004],
                        WHITE,
                    );
                    let py = y + side * (d * 0.5 - 0.4);
                    for k in 0..3 {
                        let v = ((j * 5 + k * 4) % 7) as f32;
                        m.spire(
                            [px + 0.15 * k as f32, py - 0.06 * v, z + 0.003],
                            [0.055, 0., 0.1 + v * 0.03],
                            0x399469,
                        );
                    }
                    if j % 4 == 1 {
                        m.spire([px, py + 0.21, z + 0.06], [0.105, 0.06, 0.12], GOLD);
                    }
                }
            }
            for side in [-1., 1.] {
                let px = x + side * (w * 0.5 - 0.5);
                let py = y + side * (d * 0.5 - 0.7);
                m.spire([px, py, z + 0.004], [0.83, 0.77, 0.004], 0x529670);
                pine(&mut m, [px, py, z], if side > 0. { 1.24 } else { 0.86 });
            }
            for sign in [-1., 1.] {
                let py = y + sign * 0.68;
                m.quad(
                    [
                        [x + 1., py, z + 0.01],
                        [x + 1.35, py, z + 0.01],
                        [x + 1.85, y, z + 0.01],
                        [x + 1.5, y, z + 0.01],
                    ],
                    0xf7993c,
                    1.,
                );
            }
        } else if !step {
            m.cuboid([x, y, z - h * 0.32], [w + 0.015, d + 0.015, 0.1], WHITE);
            for side in [-1., 1.] {
                m.cuboid(
                    [x, y + side * (d * 0.5 - 0.12), z - h * 0.5],
                    [w + 0.02, 0.13, h],
                    INK,
                );
            }
        }
    }
    m
}

fn courier(m: &mut Mesh, w: &Walker, t: f32) {
    let start = m.0.len();
    let pace = (w.speed() / 5.).min(1.);
    let swing = if w.grounded {
        w.stride.sin() * pace
    } else {
        0.85
    };
    let bob = if w.grounded { 0.048 * swing.abs() } else { 0.0 };
    let z = 0.57 + bob;
    // Boots, knees and counter-swinging arms rotate about their hip/shoulder joints.
    for side in [-1., 1.] {
        let y = 0.122 * side;
        let leg = m.0.len();
        m.cuboid([0., y, z - 0.23], [0.155, 0.16, 0.42], INK);
        m.cuboid([0.035, y, z - 0.43], [0.28, 0.2, 0.19], ORANGE);
        m.cuboid([0.04, y, z - 0.54], [0.3, 0.21, 0.06], INK);
        m.swing(leg, side * swing * 0.8, z);
        let arm = m.0.len();
        m.cuboid([0., side * 0.32, z + 0.19], [0.19, 0.16, 0.36], WHITE);
        m.cuboid([0.03, side * 0.32, z - 0.02], [0.2, 0.17, 0.17], INK);
        m.swing(arm, -side * swing * 0.93, z + 0.36);
    }
    m.spire([0., 0., z - 0.04], [0.23, 0.29, 0.47], 0x299899);
    m.spire([0., 0., z + 0.38], [0.30, 0.31, 0.1], ORANGE);
    // Backpack, safety stripe and a free end of the scarf.
    m.cuboid([-0.25, 0., z + 0.17], [0.18, 0.42, 0.4], INK);
    m.cuboid([-0.35, 0., z + 0.2], [0.065, 0.35, 0.26], GOLD);
    m.cuboid([-0.387, 0., z + 0.21], [0.02, 0.15, 0.047], WHITE);
    let tail = m.0.len();
    m.cuboid([-0.25, 0.22, z + 0.42], [0.51, 0.12, 0.055], ORANGE);
    m.swing(tail, 0.82 - 0.74 * pace + 0.1 * (t * 10.).sin(), z + 0.42);
    let head = z + 0.46 + 0.012 * (t * 3.).sin();
    m.spire([0., 0., head], [0.27, 0.37, 0.11], INK);
    m.spire([0., 0., head + 0.11], [0.37, 0.37, 0.27], WHITE);
    m.spire([0., 0., head + 0.38], [0.37, 0.23, 0.13], WHITE);
    m.cuboid([0.30, 0., head + 0.225], [0.20, 0.57, 0.25], INK);
    for s in [-1., 1.] {
        m.cuboid([0.405, 0.132 * s, head + 0.23], [0.02, 0.06, 0.115], MINT);
        m.cuboid([0., 0.367 * s, head + 0.2], [0.2, 0.07, 0.22], ORANGE);
    }
    m.cuboid([-0.371, 0., head + 0.24], [0.016, 0.13, 0.26], GOLD);
    m.rotate(start, w.heading, w.feet);
}

pub fn moving(m: &mut Mesh, course: &Course, w: &Walker, eye: Point, time: f32, aspect: f32) {
    m.0.clear();
    if (eye[0] - w.feet[0]).hypot(eye[1] - w.feet[1]) > 0.59 {
        courier(m, w, time);
    }
    for (i, &[x, y, z]) in course.pads.iter().enumerate().skip(1) {
        let color = if i <= w.checkpoint { MINT } else { GOLD };
        m.spire([x, y, z + 0.009], [0.82, 0.78, 0.018], INK);
        m.spire([x, y, z + 0.028], [0.71, 0.71, 0.005], color);
        m.spire([x, y, z + 0.035], [0.59, 0.59, 0.005], 0x307987);
        if i > w.checkpoint {
            let first = m.0.len();
            m.spire([0., 0., 0.], [0.32, 0., 0.46], 0xffed86);
            m.spire([0., 0., -0.42], [0., 0.32, 0.42], GOLD);
            m.rotate(
                first,
                time * 2.,
                [x, y, z + 1.15 + 0.12 * (time * 3.).sin()],
            );
        } else {
            for k in 0..8 {
                let angle = k as f32 * TAU / 8. + time;
                let t = (time + 0.37 * k as f32).fract();
                m.cuboid(
                    [x + 0.68 * angle.cos(), y + 0.68 * angle.sin(), z + t * 1.55],
                    [0.055; 3],
                    MINT,
                );
            }
        }
    }
    // HUD coordinates use half the viewport height as a unit.
    let n = course.pads.len() - 1;
    if n == 0 || n > 10 {
        return;
    }
    let x = -aspect + 0.055;
    let finished = w.checkpoint == n;
    m.panel([x, 0.826], [0.167 + n as f32 * 0.077, 0.123], INK);
    m.panel([x + 0.036, 0.85], [0.011, 0.076], WHITE);
    m.panel(
        [x + 0.046, 0.893],
        [0.055, 0.033],
        if finished { MINT } else { ORANGE },
    );
    for i in 0..n {
        let tint = if i < w.checkpoint {
            MINT
        } else if i == w.checkpoint {
            GOLD
        } else {
            0x617c8c
        };
        m.panel([x + 0.142 + 0.077 * i as f32, 0.865], [0.046, 0.046], tint);
    }
}
