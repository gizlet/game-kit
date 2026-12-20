//! Untextured, flat-shaded geometry. Static scenery is uploaded once, the courier and
//! markers share one small streaming buffer. Coordinates are X forward, Y right, Z up.
use crate::course::Point;
use std::f32::consts::TAU;

type Color = u32;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pos: Point,
    rgb_kind: [u8; 4],
}
game_kit::gfx::impl_gfx_pod!(Vertex);

#[derive(Default)]
pub struct Mesh(pub Vec<Vertex>);

impl Mesh {
    fn face(&mut self, points: &[Point], color: Color, light: f32, kind: u8) {
        let [_, r, g, b] = color.to_be_bytes();
        let [r, g, b] = [r, g, b].map(|v| (v as f32 * light) as u8);
        for &pos in points {
            self.0.push(Vertex {
                pos,
                rgb_kind: [r, g, b, kind],
            });
        }
    }
    pub fn sky(&mut self) {
        self.face(&[[-1., -1., 0.], [3., -1., 0.], [-1., 3., 0.]], 0, 1., 0);
    }
    pub fn panel(&mut self, [x, y]: [f32; 2], [w, h]: [f32; 2], color: Color) {
        let a = [x, y, 0.];
        let b = [x + w, y + h, 0.];
        self.face(&[a, [x + w, y, 0.], b, a, b, [x, y + h, 0.]], color, 1., 1);
    }
    pub fn quad(&mut self, [a, b, c, d]: [Point; 4], color: Color, light: f32) {
        self.face(&[a, b, c, a, c, d], color, light, 255);
    }
    pub fn cuboid(&mut self, center: Point, size: Point, color: Color) {
        let v: [Point; 8] = std::array::from_fn(|n| {
            std::array::from_fn(|k| {
                center[k] + if n & (1 << k) == 0 { -0.5 } else { 0.5 } * size[k]
            })
        });
        for (ids, tint) in [
            ([4, 5, 7, 6], 1.),
            ([0, 1, 3, 2], 0.55),
            ([0, 1, 5, 4], 0.7),
            ([2, 3, 7, 6], 0.94),
            ([0, 2, 6, 4], 0.83),
            ([1, 3, 7, 5], 0.63),
        ] {
            self.quad(ids.map(|i: usize| v[i]), color, tint);
        }
    }
    pub fn spire(&mut self, [x, y, z]: Point, [base, top, h]: Point, color: Color) {
        let at = |i: usize, radius: f32, dz: f32| {
            let (s, c) = (TAU * (i % 10) as f32 / 10.).sin_cos();
            [x + c * radius, y + s * radius, z + dz]
        };
        for i in 0..10 {
            let a = at(i, top, h);
            let b = at(i + 1, top, h);
            let light = 0.79 + 0.2 * (TAU * (i as f32 - 3.) / 10.).cos();
            let lo = at(i, base, 0.);
            let hi = at(i + 1, base, 0.);
            // A cone needs one triangle per side. Avoid submitting a zero-area second half.
            if top == 0. {
                self.face(&[lo, hi, a], color, light, 255);
            } else if base == 0. {
                self.face(&[lo, b, a], color, light, 255);
            } else {
                self.quad([lo, hi, b, a], color, light);
            }
            if top > 0. {
                self.face(&[a, b, [x, y, z + h]], color, 1., 255);
            }
        }
    }
    pub fn rotate(&mut self, start: usize, yaw: f32, origin: Point) {
        let (s, c) = yaw.sin_cos();
        for v in &mut self.0[start..] {
            let [x, y, z] = v.pos;
            v.pos = [
                origin[0] + x * c - y * s,
                origin[1] + x * s + y * c,
                origin[2] + z,
            ];
        }
    }
    pub fn swing(&mut self, start: usize, angle: f32, joint_z: f32) {
        let (s, c) = angle.sin_cos();
        for v in &mut self.0[start..] {
            let [x, y, z] = v.pos;
            v.pos = [
                x * c - (z - joint_z) * s,
                y,
                joint_z + x * s + (z - joint_z) * c,
            ];
        }
    }
}
