use crate::course::{Block, Course, Point};
use std::f32::consts::{PI, TAU};

pub const DT: f32 = 1. / 120.;
const RADIUS: f32 = 0.28;
const HEIGHT: f32 = 1.60;
const STEP: f32 = 0.24;
const EPS: f32 = 0.0001;

#[derive(Default, Clone, Copy)]
pub struct Controls {
    pub forward: f32,
    pub right: f32,
    pub run: bool,
    pub turn: f32,
    pub tilt: f32,
}

pub struct Walker {
    pub feet: Point,
    pub yaw: f32,
    pub pitch: f32,
    pub heading: f32,
    pub stride: f32,
    pub grounded: bool,
    pub checkpoint: usize,
    velocity: Point,
    grace: f32,
    buffer: f32,
}

fn inside(p: Point, b: Block) -> bool {
    b.overlaps(p, RADIUS - EPS) && p[2] < b.max[2] - EPS && p[2] + HEIGHT > b.min[2] + EPS
}

pub fn validate_pads(course: &Course) -> Result<(), String> {
    for (i, &p) in course.pads.iter().enumerate() {
        if course.blocks.iter().any(|&b| inside(p, b)) {
            return Err(format!("spawn or checkpoint {i} is obstructed at {p:?}"));
        }
    }
    Ok(())
}

impl Walker {
    pub fn spawn(course: &Course, checkpoint: usize) -> Self {
        Self {
            feet: course.pads[checkpoint],
            yaw: 0.,
            pitch: 0.32,
            heading: 0.,
            stride: 0.,
            grounded: true,
            checkpoint,
            velocity: [0.; 3],
            grace: 0.,
            buffer: 0.,
        }
    }

    pub fn jump(&mut self) {
        self.buffer = 0.11;
    }

    pub fn speed(&self) -> f32 {
        self.velocity[0].hypot(self.velocity[1])
    }

    pub fn look(&mut self, yaw: f32, pitch: f32) {
        self.yaw = (self.yaw + yaw).rem_euclid(TAU);
        self.pitch = (self.pitch + pitch).clamp(-0.10, 1.15);
    }

    pub fn tick(&mut self, c: &Course, input: Controls) {
        self.look(input.turn * 2.6 * DT, input.tilt * 1.9 * DT);
        let (s, co) = self.yaw.sin_cos();
        let length = input.forward.hypot(input.right);
        let speed = (if input.run { 6.8 } else { 4.3 }) / length.max(1.);
        let desired = [
            (co * input.forward - s * input.right) * speed,
            (s * input.forward + co * input.right) * speed,
        ];
        if length > 0.04 {
            let turn = (desired[1].atan2(desired[0]) - self.heading + PI).rem_euclid(TAU) - PI;
            self.heading += turn.clamp(-14. * DT, 14. * DT);
        }
        if self.grounded {
            self.grace = 0.09;
        }
        if self.buffer > 0. && self.grace > 0. {
            self.velocity[2] = 7.45;
            self.grounded = false;
            self.buffer = 0.;
            self.grace = 0.;
        }
        self.grace -= DT;
        self.buffer -= DT;

        // At 120 Hz even a sprint advances less than 6 cm per tick. Resolve one
        // horizontal axis at a time so pushing into a wall still allows sliding.
        for (axis, target) in desired.into_iter().enumerate() {
            let dv = if self.grounded { 34. } else { 13. } * DT;
            self.velocity[axis] += (target - self.velocity[axis]).clamp(-dv, dv);
            let delta = self.velocity[axis] * DT;
            if delta == 0. {
                continue;
            }
            let mut next = self.feet;
            next[axis] += delta;
            for &b in &c.blocks {
                if !inside(next, b) {
                    continue;
                }
                let raised = [next[0], next[1], b.max[2]];
                if self.grounded
                    && b.max[2] <= self.feet[2] + STEP
                    && !c.blocks.iter().any(|&t| inside(raised, t))
                {
                    next = raised;
                } else {
                    next[axis] = if delta > 0. {
                        b.min[axis] - RADIUS
                    } else {
                        b.max[axis] + RADIUS
                    };
                    self.velocity[axis] = 0.;
                }
            }
            self.feet = next;
        }
        self.stride += self.speed() * DT * 2.45;
        self.velocity[2] = (self.velocity[2] - 20. * DT).max(-36.);
        let old = self.feet[2];
        let mut new = old + self.velocity[2] * DT;
        self.grounded = false;
        for &b in &c.blocks {
            if !b.overlaps(self.feet, RADIUS - EPS) {
                continue;
            }
            if new <= b.max[2] && old >= b.max[2] - EPS {
                new = b.max[2];
                self.grounded = true;
                self.velocity[2] = 0.;
            } else if old + HEIGHT <= b.min[2] + EPS && new + HEIGHT >= b.min[2] {
                new = b.min[2] - HEIGHT;
                self.velocity[2] = 0.;
            }
        }
        self.feet[2] = new;
        if let Some(&[x, y, z]) = c.pads.get(self.checkpoint + 1) {
            if self.grounded
                && (new - z).abs() < 0.05
                && (self.feet[0] - x).hypot(self.feet[1] - y) < 1.35
            {
                self.checkpoint += 1;
            }
        }
        if new < c.floor - 3. {
            *self = Self::spawn(c, self.checkpoint);
        }
    }

    // Clip the camera boom against the same boxes the character walks on.
    pub fn camera(&self, c: &Course) -> (Point, Point, Point, Point) {
        let (s, co) = self.yaw.sin_cos();
        let (st, ct) = self.pitch.sin_cos();
        let forward = [co * ct, s * ct, -st];
        let right = [-s, co, 0.];
        let up = [co * st, s * st, ct];
        let [x, y, z] = self.feet;
        let pivot = [x, y, z + 1.23];
        let mut distance = 4.65;
        for b in &c.blocks {
            let mut near: f32 = 0.;
            let mut far: f32 = distance;
            for i in 0..3 {
                let lo = pivot[i] - b.max[i] - 0.16;
                let hi = pivot[i] - b.min[i] + 0.16;
                if forward[i].abs() < EPS {
                    if lo > 0. || hi < 0. {
                        far = -1.;
                        break;
                    }
                } else {
                    let a = lo / forward[i];
                    let b = hi / forward[i];
                    near = near.max(a.min(b));
                    far = far.min(a.max(b));
                }
            }
            if near <= far {
                distance = near;
            }
        }
        let eye = std::array::from_fn(|i| pivot[i] - forward[i] * distance);
        (eye, right, up, forward)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn flat() -> Course {
        Course {
            blocks: vec![Block {
                min: [-8., -8., -1.],
                max: [8., 8., 0.],
            }],
            pads: vec![[0.; 3]],
            floor: -1.,
        }
    }
    const RUN: Controls = Controls {
        forward: 1.,
        right: 0.,
        run: true,
        turn: 0.,
        tilt: 0.,
    };
    #[test]
    fn jumps_land_and_do_not_stack_in_air() {
        let c = flat();
        let mut w = Walker::spawn(&c, 0);
        w.jump();
        for i in 0..120 {
            if i == 30 {
                w.jump();
            }
            w.tick(&c, Controls::default());
            assert!(w.feet[2] < 1.4);
            if i == 45 {
                assert!(w.feet[2] > 1.3);
            }
        }
        assert!(w.grounded && w.feet[2] == 0.);
    }
    #[test]
    fn slides_along_wall_and_camera_stays_in_front_of_it() {
        let mut c = flat();
        c.blocks.push(Block {
            min: [1., -6., 0.],
            max: [1.1, 6., 3.],
        });
        let mut w = Walker::spawn(&c, 0);
        for _ in 0..90 {
            w.tick(&c, Controls { right: 1., ..RUN });
        }
        assert!((w.feet[0] - (1. - RADIUS)).abs() < EPS && w.feet[1] > 2.);
        w.yaw = PI;
        assert!(w.camera(&c).0[0] < 1.);
    }
    #[test]
    fn camera_relative_diagonal_speed_is_limited() {
        let c = flat();
        let mut w = Walker::spawn(&c, 0);
        w.yaw = PI / 2.;
        for _ in 0..80 {
            w.tick(&c, Controls { right: 1., ..RUN });
        }
        assert!((w.speed() - 6.8).abs() < EPS);
        assert!(w.feet[0] < -1. && w.feet[1] > 1.);
    }
    #[test]
    fn blocked_spawn_and_steps_under_a_low_ceiling() {
        let mut c = flat();
        c.blocks.push(Block {
            min: [0.8, -1., 0.],
            max: [2., 1., 0.2],
        });
        c.blocks.push(Block {
            min: [0., -1., 1.68],
            max: [2., 1., 2.],
        });
        validate_pads(&c).unwrap();
        let mut w = Walker::spawn(&c, 0);
        for _ in 0..60 {
            w.tick(&c, RUN);
        }
        assert!((w.feet[0] - (0.8 - RADIUS)).abs() < EPS && w.feet[2] == 0.);
        c.pads.push([1., 0., 0.2]);
        assert!(validate_pads(&c).is_err());
    }
    #[test]
    fn ceiling_and_recovery() {
        let mut c = flat();
        c.blocks.push(Block {
            min: [-1., -1., 2.],
            max: [1., 1., 2.1],
        });
        let mut w = Walker::spawn(&c, 0);
        w.jump();
        for _ in 0..120 {
            w.tick(&c, Controls::default());
            assert!(w.feet[2] <= 0.401);
        }
        w.feet = [12., 0., -8.];
        w.tick(&c, RUN);
        assert_eq!(w.feet, c.pads[0]);
    }
}
