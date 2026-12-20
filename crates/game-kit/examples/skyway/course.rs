//! Small, deliberately strict subset of UE4 editor clipboard text. All runtime units are metres.
use std::array;

pub type Point = [f32; 3];

#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub min: Point,
    pub max: Point,
}

impl Block {
    pub fn top(self) -> Point {
        let [x, y, _] = array::from_fn(|i| (self.min[i] + self.max[i]) * 0.5);
        [x, y, self.max[2]]
    }

    pub fn overlaps(self, p: Point, radius: f32) -> bool {
        (0..2).all(|i| p[i] > self.min[i] - radius && p[i] < self.max[i] + radius)
    }
}

pub struct Course {
    pub blocks: Vec<Block>,
    // The first cube is the spawn. Subsequent cubes labelled Gate* are checkpoints in file order.
    pub pads: Vec<Point>,
    pub floor: f32,
}

fn triple(text: &str, keys: [&str; 3], default: f32) -> Result<Point, String> {
    let mut out = [default; 3];
    let text = text
        .trim()
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .ok_or("expected a triple")?;
    for field in text.split(',') {
        let (key, value) = field.trim().split_once('=').ok_or("missing component")?;
        let i = keys
            .iter()
            .position(|k| *k == key.trim())
            .ok_or("unexpected component")?;
        out[i] = value.trim().parse().map_err(|_| "invalid number")?;
        if !out[i].is_finite() {
            return Err("non-finite transform".into());
        }
    }
    Ok(out)
}

impl Course {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut blocks = Vec::new();
        let mut pads = Vec::new();
        let mut floor = f32::INFINITY;
        let mut lines = text.trim_start_matches('\u{feff}').lines().map(str::trim);
        while let Some(begin) = lines.next() {
            if !begin.starts_with("Begin Actor ") {
                continue;
            }
            let mut pos = [0.; 3];
            let mut size = [1.; 3];
            let mut gate = false;
            let mut cube = false;
            let mut closed = false;
            let mut swap = false;
            for line in &mut lines {
                if line == "End Actor" {
                    closed = true;
                    break;
                }
                if line.starts_with("Begin Actor ") {
                    return Err("nested actor".into());
                }
                let Some((key, val)) = line.split_once('=') else {
                    continue;
                };
                let xyz = ["X", "Y", "Z"];
                match key {
                    "StaticMesh" => {
                        cube = val
                            .trim_end_matches(['\'', '"'])
                            .ends_with("/Engine/BasicShapes/Cube.Cube")
                    }
                    "RelativeLocation" => pos = triple(val, xyz, 0.)?.map(|x| x * 0.01),
                    "RelativeScale3D" => size = triple(val, xyz, 1.)?.map(f32::abs),
                    "RelativeRotation" => {
                        let [pitch, yaw, roll] = triple(val, ["Pitch", "Yaw", "Roll"], 0.)?;
                        let turns = yaw / 90.;
                        if pitch != 0. || roll != 0. || (turns - turns.round()).abs() > 0.0001 {
                            return Err(
                                "only upright cubes with 90-degree yaw increments are supported"
                                    .into(),
                            );
                        }
                        swap = turns.round().rem_euclid(2.) > 0.5;
                    }
                    "ActorLabel" => gate = val.trim_matches('"').starts_with("Gate"),
                    "AttachParent" | "ParentActor" => {
                        return Err("attached actors are unsupported".into())
                    }
                    _ => {}
                }
            }
            if !closed || !cube || !begin.contains("StaticMeshActor") {
                return Err(format!(
                    "expected a complete BasicShapes cube actor, got {begin}"
                ));
            }
            if swap {
                size.swap(0, 1);
            }
            if size.iter().any(|v| !(0.01..=500.).contains(v))
                || pos.iter().any(|v| v.abs() > 5000.)
            {
                return Err("cube outside the example's size or coordinate limits".into());
            }
            let block = Block {
                min: array::from_fn(|i| pos[i] - 0.5 * size[i]),
                max: array::from_fn(|i| pos[i] + 0.5 * size[i]),
            };
            if pads.is_empty() || gate {
                pads.push(block.top());
            }
            floor = floor.min(block.min[2]);
            blocks.push(block);
        }
        if blocks.is_empty() || blocks.len() > 512 {
            return Err("provide 1 to 512 cube actors".into());
        }
        Ok(Self {
            blocks,
            pads,
            floor,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BOX: &str = "Begin Actor Class=/Script/Engine.StaticMeshActor Name=Box\r\n Begin Object Name=\"StaticMeshComponent0\"\r\n StaticMesh=StaticMesh'\"/Engine/BasicShapes/Cube.Cube\"'\r\n RelativeLocation=(X=250,Y=-100,Z=50)\r\n RelativeRotation=(Yaw=90)\r\n RelativeScale3D=(X=4,Y=2,Z=1)\r\n End Object\r\nEnd Actor";
    #[test]
    fn editor_units_and_quarter_turn() {
        let c = Course::parse(BOX).unwrap();
        assert_eq!(c.pads, [[2.5, -1., 1.]]);
        assert_eq!(c.blocks[0].min, [1.5, -3., 0.]);
    }
    #[test]
    fn reject_unsupported_geometry() {
        for bad in [
            "",
            "StaticMeshActor",
            &BOX.replace("90", "22"),
            &BOX.replace("Cube.Cube", "Sphere.Sphere"),
            &BOX.replace("250", "NaN"),
            &BOX.replace("End Actor", ""),
        ] {
            assert!(Course::parse(bad).is_err());
        }
    }
}
