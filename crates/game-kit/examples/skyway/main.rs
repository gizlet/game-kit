//! Skyway — tiny third-person course for the game-kit facade.
mod course;
mod mesh;
mod motion;
mod render;
mod scene;

use course::Course;
use game_kit::{
    gfx::{GfxDevice, RenderTargetDesc},
    host::{
        gl::Gl,
        input::{Button, InputHost},
        sdl::*,
    },
};
use motion::{Controls, Walker, DT};
use render::Renderer;
use std::{env, fs, path::Path, time::Instant};

const ISLANDS: &str = include_str!("islands.t3d");
const HELP: &str = "Skyway  |  WASD move   Shift run   Space jump   Arrows / mouse drag look   R restart   Esc quit";

// Exercise the actual controller at a fixed rate, never set the position directly.
fn replay_tick(w: &mut Walker, c: &Course, tick: usize) {
    if matches!(tick, 268 | 376) {
        w.jump();
    }
    let running = (120..646).contains(&tick);
    let input = Controls {
        forward: if running { 1. } else { 0. },
        run: running,
        ..Default::default()
    };
    if tick < 120 {
        w.yaw = -0.65 * (1. - tick as f32 / 120.).powi(2);
    } else if tick >= 675 {
        w.look(1.65 * DT, 0.);
    }
    w.tick(c, input);
}

fn capture(
    dir: &Path,
    gpu: &mut GfxDevice,
    renderer: &mut Renderer,
    course: &Course,
) -> Result<(), String> {
    let (width, height) = (960, 600);
    let target = gpu.create_render_target(&RenderTargetDesc {
        width,
        height,
        with_depth: true,
        ..Default::default()
    })?;
    fs::create_dir(dir)
        .map_err(|e| format!("create new capture directory {}: {e}", dir.display()))?;
    let mut w = Walker::spawn(course, 0);
    for tick in 0..960 {
        replay_tick(&mut w, course, tick);
        if tick % 4 == 0 {
            renderer.draw(
                gpu,
                Some(target),
                course,
                &w,
                tick as f32 * DT,
                width as f32 / height as f32,
            );
            gpu.commit();
            gpu.save_target_ppm(
                target,
                width,
                height,
                dir.join(format!("{:03}.ppm", tick / 4)),
            )?;
        }
    }
    gpu.destroy_render_target(target);
    println!(
        "Captured 240 frames, reached {}/{} gates, {} triangles in last frame",
        w.checkpoint,
        course.pads.len() - 1,
        renderer.triangles()
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (text, capture_dir) = match args.as_slice() {
        [] => (None, None),
        [flag, path] if flag == "--capture" => (None, Some(Path::new(path))),
        [flag, path] if flag == "--level" => (
            Some(fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?),
            None,
        ),
        _ => {
            return Err(format!(
                "{HELP}\nUsage: skyway [--level FILE.t3d | --capture NEW_DIRECTORY]"
            ))
        }
    };
    let course = Course::parse(text.as_deref().unwrap_or(ISLANDS))?;
    motion::validate_pads(&course)?;
    let handheld = cfg!(all(target_os = "linux", target_arch = "aarch64"));
    let (width, height) = if handheld { (640, 480) } else { (1024, 640) };
    let mut cfg = WindowConfig::new(HELP, width, height);
    cfg.hidden = capture_dir.is_some();
    cfg.high_dpi = false;
    let mut win = SdlWindow::create_with_config(&cfg)?;
    let (width, height) = win.drawable_size();
    let mut gpu = GfxDevice::from_gl(Gl::load(&win)?, win.is_gles, width as u32, height as u32);
    let mut renderer = Renderer::new(&mut gpu, scene::landscape(&course, text.is_none()))?;
    println!(
        "{} | {} cubes | {}",
        gpu.caps().renderer_name,
        course.blocks.len(),
        HELP
    );
    if let Some(dir) = capture_dir {
        return capture(dir, &mut gpu, &mut renderer, &course);
    }

    let mut input = InputHost::new();
    let mut w = Walker::spawn(&course, 0);
    let start = Instant::now();
    let mut last = start;
    let mut debt = 0.;
    let mut previous = usize::MAX;
    loop {
        while let Some(event) = win.poll_event() {
            match event {
                SdlEvent::Quit
                | SdlEvent::KeyDown {
                    scancode: SCANCODE_ESCAPE,
                    ..
                } => return Ok(()),
                SdlEvent::ControllerAdded { index } => win.open_controller(index),
                SdlEvent::ControllerRemoved { .. } => win.prune_detached_controllers(),
                SdlEvent::KeyDown {
                    scancode: SCANCODE_SPACE,
                    repeat: false,
                } => w.jump(),
                SdlEvent::KeyDown {
                    scancode: SCANCODE_R,
                    repeat: false,
                } => w = Walker::spawn(&course, 0),
                SdlEvent::MouseMotion {
                    state, xrel, yrel, ..
                } if state != 0 => w.look(xrel as f32 * 0.005, yrel as f32 * 0.005),
                SdlEvent::WindowResized(..) => {
                    let (x, y) = win.drawable_size();
                    gpu.resize(x.max(1) as u32, y.max(1) as u32);
                }
                _ => {}
            }
        }
        let now = Instant::now();
        debt += now.duration_since(last).as_secs_f32().min(0.1);
        last = now;
        let time = now.duration_since(start).as_secs_f64();
        // The example supplies desktop bindings. Keep system pad remapping and dead zones.
        let frame = input.read_filtered(&win, time, |keys| *keys = 0);
        let pad = frame.mapped;
        if frame.guide || (pad.down(Button::Start) && pad.down(Button::Select)) {
            return Ok(());
        }
        if frame.presses[Button::A as usize] {
            w.jump();
        }
        if frame.presses[Button::Y as usize] {
            w = Walker::spawn(&course, 0);
        }
        let axis = |pos, neg| (pos as i8 - neg as i8) as f32;
        let key = |k| win.key_down(k);
        let [(lx, ly), (rx, ry)] = pad.sticks;
        let controls = Controls {
            forward: axis(
                key(SCANCODE_W) || pad.down(Button::Up),
                key(SCANCODE_S) || pad.down(Button::Down),
            ) - ly,
            right: axis(
                key(SCANCODE_D) || pad.down(Button::Right),
                key(SCANCODE_A) || pad.down(Button::Left),
            ) + lx,
            turn: axis(key(SCANCODE_RIGHT), key(SCANCODE_LEFT)) + rx,
            tilt: axis(key(SCANCODE_DOWN), key(SCANCODE_UP)) + ry,
            run: key(SCANCODE_LSHIFT) || key(SCANCODE_RSHIFT) || pad.down(Button::R1),
        };
        while debt >= DT {
            w.tick(&course, controls);
            debt -= DT;
        }
        if w.checkpoint != previous {
            previous = w.checkpoint;
            let total = course.pads.len() - 1;
            if total > 0 && previous == total {
                win.set_title("Skyway   |   Course complete!    R / Y to run again");
            } else {
                win.set_title(HELP);
            }
        }
        let (x, y) = win.drawable_size();
        let aspect = x.max(1) as f32 / y.max(1) as f32;
        renderer.draw(&mut gpu, None, &course, &w, time as f32, aspect);
        gpu.commit();
        win.swap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn run_course_with_two_jump_presses() {
        let c = Course::parse(ISLANDS).unwrap();
        let mut w = Walker::spawn(&c, 0);
        for i in 0..960 {
            replay_tick(&mut w, &c, i);
        }
        assert_eq!(w.checkpoint, 3);
        assert!(w.grounded && (w.feet[0] - 29.8).abs() < 0.25);
        w.feet[2] = c.floor - 5.;
        w.tick(&c, Controls::default());
        assert_eq!(w.feet, c.pads[3]);
    }
    #[test]
    fn landscape_and_runner_fit_triangle_budget() {
        let c = Course::parse(ISLANDS).unwrap();
        let mut mesh = mesh::Mesh::default();
        let fixed = scene::landscape(&c, true).0.len();
        for i in 0..c.pads.len() {
            let w = Walker::spawn(&c, i);
            scene::moving(&mut mesh, &c, &w, w.camera(&c).0, 0., 4. / 3.);
            assert!(!mesh.0.is_empty() && fixed + mesh.0.len() <= 22_000 * 3);
        }
    }
}
