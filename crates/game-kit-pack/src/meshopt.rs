//! Vertex welding, UV/seam/silhouette-preserving QEM half-edge decimation, and
//! generic key-based static mesh re-batching.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::Hash;

use crate::Aabb;

/// Compact 36-byte vertex layout shared by `meshopt` algorithms.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [u8; 4],
}

impl Default for MeshVertex {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            uv: [0.0; 2],
            color: [255; 4],
        }
    }
}

/// Quantization parameters for exact-attribute vertex welding.
#[derive(Clone, Copy, Debug)]
pub struct WeldConfig {
    pub pos_scale: f32,
    pub normal_scale: f32,
    pub uv_scale: f32,
}

impl Default for WeldConfig {
    fn default() -> Self {
        Self {
            pos_scale: 50.0,
            normal_scale: 16.0,
            uv_scale: 512.0,
        }
    }
}

/// Quantization parameters for smooth-normal vertex welding.
#[derive(Clone, Copy, Debug)]
pub struct SmoothWeldConfig {
    pub pos_scale: f32,
    pub uv_scale: f32,
    /// Right-shift applied to each RGBA8 channel before bucketing (`3` keeps top 5 bits).
    pub color_shift: u8,
    /// Minimum dot product between two normals to merge them (`0.65` ≈ 49°).
    pub min_normal_dot: f32,
}

impl Default for SmoothWeldConfig {
    fn default() -> Self {
        Self {
            pos_scale: 25.0,
            uv_scale: 256.0,
            color_shift: 3,
            min_normal_dot: 0.65,
        }
    }
}

/// Parameters controlling UV- and silhouette-preserving QEM half-edge decimation.
#[derive(Clone, Copy, Debug)]
pub struct QemConfig {
    /// Target fraction of surviving triangles (`0.1..=1.0`).
    pub target_ratio: f32,
    /// Maximum allowed RMS quadric surface error distance (in caller world units).
    pub max_err_dist: f64,
    /// Local coordinate origin subtracted before `f64` quadric evaluation (avoids
    /// catastrophic cancellation on large world coordinates).
    pub origin: [f32; 3],
    /// Maximum allowed half-edge length for a single collapse (world units).
    /// Set to `0.0` to auto-derive from the mesh bounding-box diagonal (`0.08 * diag`).
    pub max_edge_len: f64,
    /// Quantization multiplier used to pair coincident 3D seam vertices (`20.0` = 0.05u bins).
    pub pos_quant_scale: f64,
    /// Tie-breaking penalty multiplied by squared edge length.
    pub edge_len_penalty: f64,
    /// Minimum dot product between old and new triangle normals after a collapse.
    pub min_normal_dot: f64,
    /// Minimum surviving twice-triangle-area after a collapse.
    pub min_tri_area2: f64,
    /// Perpendicular constraint-plane weight multiplier on open boundary edges.
    pub boundary_weight_mul: f64,
    /// Meshes with fewer triangles than this are left untouched.
    pub min_tris: usize,
}

impl QemConfig {
    pub fn new(target_ratio: f32, max_err_dist: f64) -> Self {
        Self {
            target_ratio,
            max_err_dist,
            ..Self::default()
        }
    }
}

impl Default for QemConfig {
    fn default() -> Self {
        Self {
            target_ratio: 0.65,
            max_err_dist: 10.5,
            origin: [0.0; 3],
            max_edge_len: 220.0,
            pos_quant_scale: 20.0,
            edge_len_penalty: 0.0005,
            min_normal_dot: 0.35,
            min_tri_area2: 1e-4,
            boundary_weight_mul: 24.0,
            min_tris: 12,
        }
    }
}

/// Optional per-vertex bone-group signature slice passed to [`decimate_qem_skinned`].
/// Two vertices with different bone-group signatures will never collapse across each other,
/// keeping skeletal joint boundaries intact during LOD reduction.
#[inline]
pub fn pack_bone_group_signature(joints: [u16; 4], weights: [f32; 4]) -> u64 {
    let mut pairs = [(0u16, 0u8); 4];
    for i in 0..4 {
        let w = (weights[i].clamp(0.0, 1.0) * 15.0).round() as u8;
        pairs[i] = if w > 0 { (joints[i], w) } else { (0, 0) };
    }
    pairs.sort_unstable();
    // FNV-1a 64-bit hash over quantized sorted (joint, weight) pairs.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (j, w) in pairs {
        for b in [j as u8, (j >> 8) as u8, w] {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// A simple indexed mesh buffer paired with arbitrary caller metadata `M`.
#[derive(Clone, Debug)]
pub struct MeshBatch<M> {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub aabb: Aabb,
    pub meta: M,
}

/// Merge meshes that map to the same grouping key `K` (e.g. `(bucket_x, bucket_y, material_id)`).
/// Empty batches are dropped. When merging, the first batch's `meta` is kept and `aabb` is merged.
pub fn rebatch_by_key<M, K, F>(batches: Vec<MeshBatch<M>>, mut key_fn: F) -> Vec<MeshBatch<M>>
where
    K: Eq + Hash,
    F: FnMut(&MeshBatch<M>) -> K,
{
    let mut map: HashMap<K, usize> = HashMap::with_capacity(batches.len());
    let mut out: Vec<MeshBatch<M>> = Vec::with_capacity(batches.len());

    for b in batches {
        if b.indices.is_empty() || b.vertices.is_empty() {
            continue;
        }
        let key = key_fn(&b);
        if let Some(&dst_idx) = map.get(&key) {
            let dst = &mut out[dst_idx];
            let base = dst.vertices.len() as u32;
            dst.vertices.extend_from_slice(&b.vertices);
            dst.indices.reserve(b.indices.len());
            for &idx in &b.indices {
                dst.indices.push(base + idx);
            }
            dst.aabb.merge(b.aabb);
        } else {
            let idx = out.len();
            map.insert(key, idx);
            out.push(b);
        }
    }

    out
}

#[derive(Hash, PartialEq, Eq)]
struct WeldKey {
    px: i32,
    py: i32,
    pz: i32,
    nx: i8,
    ny: i8,
    nz: i8,
    u: i32,
    v: i32,
    color: [u8; 4],
}

/// Weld duplicate vertices that share identical quantized position, normal, UV, and color,
/// drop degenerate triangles, compact unused vertices, and return the resulting [`Aabb`].
pub fn weld_vertices(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    cfg: WeldConfig,
) -> Aabb {
    if vertices.is_empty() || indices.is_empty() {
        return Aabb::EMPTY;
    }
    let mut map: HashMap<WeldKey, u32> = HashMap::with_capacity(vertices.len());
    let mut remap = vec![0u32; vertices.len()];
    let mut new_verts = Vec::with_capacity(vertices.len());

    for (i, v) in vertices.iter().enumerate() {
        let key = WeldKey {
            px: (v.pos[0] * cfg.pos_scale).round() as i32,
            py: (v.pos[1] * cfg.pos_scale).round() as i32,
            pz: (v.pos[2] * cfg.pos_scale).round() as i32,
            nx: (v.normal[0] * cfg.normal_scale)
                .round()
                .clamp(-127.0, 127.0) as i8,
            ny: (v.normal[1] * cfg.normal_scale)
                .round()
                .clamp(-127.0, 127.0) as i8,
            nz: (v.normal[2] * cfg.normal_scale)
                .round()
                .clamp(-127.0, 127.0) as i8,
            u: (v.uv[0] * cfg.uv_scale).round() as i32,
            v: (v.uv[1] * cfg.uv_scale).round() as i32,
            color: v.color,
        };
        if let Some(&existing) = map.get(&key) {
            remap[i] = existing;
        } else {
            let id = new_verts.len() as u32;
            map.insert(key, id);
            new_verts.push(*v);
            remap[i] = id;
        }
    }

    let (final_verts, final_indices, aabb) = compact_remapped(&new_verts, indices, &remap);
    *vertices = final_verts;
    *indices = final_indices;
    aabb
}

#[derive(Hash, PartialEq, Eq)]
struct SmoothWeldKey {
    px: i32,
    py: i32,
    pz: i32,
    u: i32,
    v: i32,
    c: [u8; 4],
}

/// Weld vertices sharing position, UV, and quantized vertex color whenever their normals
/// agree within `cfg.min_normal_dot`, averaging merged normals while keeping hard creases split.
pub fn weld_vertices_smooth(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    cfg: SmoothWeldConfig,
) -> Aabb {
    if vertices.is_empty() || indices.is_empty() {
        return Aabb::EMPTY;
    }
    let shift = cfg.color_shift.min(7);
    let mut buckets: HashMap<SmoothWeldKey, Vec<u32>> = HashMap::with_capacity(vertices.len());
    let mut remap = vec![0u32; vertices.len()];
    let mut new_verts: Vec<MeshVertex> = Vec::with_capacity(vertices.len());
    let mut norm_acc: Vec<[f32; 3]> = Vec::with_capacity(vertices.len());

    for (i, v) in vertices.iter().enumerate() {
        let key = SmoothWeldKey {
            px: (v.pos[0] * cfg.pos_scale).round() as i32,
            py: (v.pos[1] * cfg.pos_scale).round() as i32,
            pz: (v.pos[2] * cfg.pos_scale).round() as i32,
            u: (v.uv[0] * cfg.uv_scale).round() as i32,
            v: (v.uv[1] * cfg.uv_scale).round() as i32,
            c: [
                v.color[0] >> shift,
                v.color[1] >> shift,
                v.color[2] >> shift,
                v.color[3] >> shift,
            ],
        };
        let list = buckets.entry(key).or_default();
        let mut matched = None;
        for &cand_id in list.iter() {
            let cv = &new_verts[cand_id as usize];
            let dot = cv.normal[0] * v.normal[0]
                + cv.normal[1] * v.normal[1]
                + cv.normal[2] * v.normal[2];
            if dot >= cfg.min_normal_dot {
                matched = Some(cand_id);
                break;
            }
        }
        if let Some(id) = matched {
            remap[i] = id;
            let acc = &mut norm_acc[id as usize];
            acc[0] += v.normal[0];
            acc[1] += v.normal[1];
            acc[2] += v.normal[2];
        } else {
            let id = new_verts.len() as u32;
            list.push(id);
            new_verts.push(*v);
            norm_acc.push(v.normal);
            remap[i] = id;
        }
    }

    for (v, acc) in new_verts.iter_mut().zip(norm_acc.iter()) {
        let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
        if len > 1e-5 {
            v.normal = [acc[0] / len, acc[1] / len, acc[2] / len];
        }
    }

    let (final_verts, final_indices, aabb) = compact_remapped(&new_verts, indices, &remap);
    *vertices = final_verts;
    *indices = final_indices;
    aabb
}

fn compact_remapped(
    verts: &[MeshVertex],
    indices: &[u32],
    remap: &[u32],
) -> (Vec<MeshVertex>, Vec<u32>, Aabb) {
    let mut new_indices = Vec::with_capacity(indices.len());
    for tri in indices.as_chunks::<3>().0 {
        let a = remap[tri[0] as usize];
        let b = remap[tri[1] as usize];
        let c = remap[tri[2] as usize];
        if a != b && b != c && c != a {
            new_indices.push(a);
            new_indices.push(b);
            new_indices.push(c);
        }
    }

    let mut used = vec![u32::MAX; verts.len()];
    let mut final_verts = Vec::with_capacity(verts.len());
    let mut aabb = Aabb::EMPTY;
    for idx in &mut new_indices {
        let old = *idx as usize;
        if used[old] == u32::MAX {
            let nv = final_verts.len() as u32;
            used[old] = nv;
            let vert = verts[old];
            aabb.expand(vert.pos);
            final_verts.push(vert);
        }
        *idx = used[old];
    }
    (final_verts, new_indices, aabb)
}

/// Symmetric 4×4 error quadric stored in 10 `f64` entries in local coordinates,
/// plus accumulated plane weight for scale-invariant RMS distance error evaluation.
#[derive(Clone, Copy, Default)]
struct Quadric {
    q: [f64; 10],
    weight_sum: f64,
}

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64, weight: f64, count_weight: bool) -> Self {
        Self {
            q: [
                a * a * weight,
                a * b * weight,
                a * c * weight,
                a * d * weight,
                b * b * weight,
                b * c * weight,
                b * d * weight,
                c * c * weight,
                c * d * weight,
                d * d * weight,
            ],
            weight_sum: if count_weight { weight } else { 0.0 },
        }
    }

    #[inline]
    fn add_assign(&mut self, o: &Self) {
        for i in 0..10 {
            self.q[i] += o.q[i];
        }
        self.weight_sum += o.weight_sum;
    }

    #[inline]
    fn sum(&self, o: &Self) -> Self {
        let mut out = [0.0f64; 10];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.q[i] + o.q[i];
        }
        Self {
            q: out,
            weight_sum: self.weight_sum + o.weight_sum,
        }
    }

    #[inline]
    fn eval_rms_sq(&self, x: f64, y: f64, z: f64) -> f64 {
        let q = &self.q;
        let raw = (q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9])
            .max(0.0);
        raw / self.weight_sum.max(1.0)
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    cost: f64,
    u: u32,
    v: u32,
    u_ver: u32,
    v_ver: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.u == other.u && self.v == other.v
    }
}
impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}
impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// UV-preserving, seam-preserving, silhouette-preserving QEM half-edge decimation.
///
/// Half-edge collapse `u -> v` removes `u` and reconnects its triangles to `v`, preserving
/// `v`'s exact position, normal, UV, and color. Returns the updated [`Aabb`].
pub fn decimate_qem(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    cfg: QemConfig,
) -> Aabb {
    let (aabb, _) = decimate_qem_inner(vertices, indices, cfg, None);
    aabb
}

/// Variant of [`decimate_qem`] that prevents collapses across differing per-vertex bone-group
/// signatures and returns `(new_aabb, old_vertex_indices)` so callers can remap parallel
/// skinning arrays (`joints`, `weights`) without bloating [`MeshVertex`].
pub fn decimate_qem_skinned(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    cfg: QemConfig,
    bone_groups: &[u64],
) -> (Aabb, Vec<u32>) {
    assert_eq!(
        bone_groups.len(),
        vertices.len(),
        "bone_groups length must match vertices length"
    );
    decimate_qem_inner(vertices, indices, cfg, Some(bone_groups))
}

fn decimate_qem_inner(
    vertices: &mut Vec<MeshVertex>,
    indices: &mut Vec<u32>,
    cfg: QemConfig,
    bone_groups: Option<&[u64]>,
) -> (Aabb, Vec<u32>) {
    let orig_tris = indices.len() / 3;
    let target_tris = ((orig_tris as f32) * cfg.target_ratio.clamp(0.1, 1.0)).round() as usize;
    if orig_tris <= target_tris || orig_tris < cfg.min_tris {
        let mut aabb = Aabb::EMPTY;
        for v in vertices.iter() {
            aabb.expand(v.pos);
        }
        let identity = (0..vertices.len() as u32).collect();
        return (aabb, identity);
    }

    let n_verts = vertices.len();
    let ox = cfg.origin[0] as f64;
    let oy = cfg.origin[1] as f64;
    let oz = cfg.origin[2] as f64;

    let mut local_aabb = Aabb::EMPTY;
    let local_pos: Vec<[f64; 3]> = vertices
        .iter()
        .map(|v| {
            local_aabb.expand(v.pos);
            [
                v.pos[0] as f64 - ox,
                v.pos[1] as f64 - oy,
                v.pos[2] as f64 - oz,
            ]
        })
        .collect();

    let mut pos_map: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(n_verts);
    let mut pos_id = vec![0u32; n_verts];
    let mut pos_verts: Vec<Vec<u32>> = Vec::with_capacity(n_verts);
    for (vi, p) in local_pos.iter().enumerate() {
        let key = (
            (p[0] * cfg.pos_quant_scale).round() as i32,
            (p[1] * cfg.pos_quant_scale).round() as i32,
            (p[2] * cfg.pos_quant_scale).round() as i32,
        );
        let pid = *pos_map.entry(key).or_insert_with(|| {
            let id = pos_verts.len() as u32;
            pos_verts.push(Vec::new());
            id
        });
        pos_id[vi] = pid;
        pos_verts[pid as usize].push(vi as u32);
    }

    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(orig_tris);
    let mut tri_alive: Vec<bool> = Vec::with_capacity(orig_tris);
    let mut v_tris: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    let mut pos_edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(orig_tris * 2);

    for chunk in indices.as_chunks::<3>().0 {
        let (a, b, c) = (chunk[0], chunk[1], chunk[2]);
        if a == b || b == c || c == a {
            continue;
        }
        let ti = tris.len() as u32;
        tris.push([a, b, c]);
        tri_alive.push(true);
        v_tris[a as usize].push(ti);
        v_tris[b as usize].push(ti);
        v_tris[c as usize].push(ti);

        for &(e0, e1) in &[(a, b), (b, c), (c, a)] {
            let p0 = pos_id[e0 as usize];
            let p1 = pos_id[e1 as usize];
            let ek = if p0 < p1 { (p0, p1) } else { (p1, p0) };
            *pos_edge_counts.entry(ek).or_insert(0) += 1;
        }
    }

    let mut quadrics = vec![Quadric::default(); n_verts];
    let mut is_boundary = vec![false; n_verts];

    for &[a, b, c] in &tris {
        let pa = local_pos[a as usize];
        let pb = local_pos[b as usize];
        let pc = local_pos[c as usize];
        let Some((nx, ny, nz, area2)) = tri_normal_f64(pa, pb, pc) else {
            continue;
        };
        let weight = area2.sqrt().clamp(0.25, 250.0);
        let d = -(nx * pa[0] + ny * pa[1] + nz * pa[2]);
        let q = Quadric::from_plane(nx, ny, nz, d, weight, true);
        quadrics[a as usize].add_assign(&q);
        quadrics[b as usize].add_assign(&q);
        quadrics[c as usize].add_assign(&q);

        for &(e0, e1) in &[(a, b), (b, c), (c, a)] {
            let p0 = pos_id[e0 as usize];
            let p1 = pos_id[e1 as usize];
            let ek = if p0 < p1 { (p0, p1) } else { (p1, p0) };
            if pos_edge_counts.get(&ek).copied().unwrap_or(0) == 1 {
                is_boundary[e0 as usize] = true;
                is_boundary[e1 as usize] = true;
                let v0 = local_pos[e0 as usize];
                let v1 = local_pos[e1 as usize];
                let ex = v1[0] - v0[0];
                let ey = v1[1] - v0[1];
                let ez = v1[2] - v0[2];
                let bx = ey * nz - ez * ny;
                let by = ez * nx - ex * nz;
                let bz = ex * ny - ey * nx;
                let blen = (bx * bx + by * by + bz * bz).sqrt();
                if blen > 1e-8 {
                    let bnx = bx / blen;
                    let bny = by / blen;
                    let bnz = bz / blen;
                    let bd = -(bnx * v0[0] + bny * v0[1] + bnz * v0[2]);
                    let bq = Quadric::from_plane(
                        bnx,
                        bny,
                        bnz,
                        bd,
                        weight * cfg.boundary_weight_mul,
                        false,
                    );
                    quadrics[e0 as usize].add_assign(&bq);
                    quadrics[e1 as usize].add_assign(&bq);
                }
            }
        }
    }

    let max_edge_len = if cfg.max_edge_len > 0.0 {
        cfg.max_edge_len
    } else {
        let s = local_aabb.size();
        let diag = ((s[0] as f64).powi(2) + (s[1] as f64).powi(2) + (s[2] as f64).powi(2)).sqrt();
        (diag * 0.08).max(1e-3)
    };
    let max_edge_len_sq = max_edge_len * max_edge_len;
    let max_qem_cost = cfg.max_err_dist * cfg.max_err_dist;

    let eval_half_edge =
        |u: u32, v: u32, quadrics: &[Quadric], is_boundary: &[bool]| -> Option<f64> {
            let pu_id = pos_id[u as usize] as usize;
            let pv_id = pos_id[v as usize] as usize;
            if pu_id == pv_id {
                return None;
            }
            if let Some(bg) = bone_groups {
                if bg[u as usize] != bg[v as usize] {
                    return None;
                }
            }
            let mult_u = pos_verts[pu_id].len();
            let mult_v = pos_verts[pv_id].len();
            if mult_u > 2 || (mult_u == 2 && mult_v != 2) {
                return None;
            }
            if is_boundary[u as usize] && !is_boundary[v as usize] {
                return None;
            }
            let pu = local_pos[u as usize];
            let pv = local_pos[v as usize];
            let dx = pv[0] - pu[0];
            let dy = pv[1] - pu[1];
            let dz = pv[2] - pu[2];
            let len_sq = dx * dx + dy * dy + dz * dz;
            if len_sq > max_edge_len_sq {
                return None;
            }
            let qsum = quadrics[u as usize].sum(&quadrics[v as usize]);
            let mut qerr = qsum.eval_rms_sq(pv[0], pv[1], pv[2]);
            if mult_u == 2 {
                let u2 = if pos_verts[pu_id][0] == u {
                    pos_verts[pu_id][1]
                } else {
                    pos_verts[pu_id][0]
                };
                let v2 = if pos_verts[pv_id][0] == v {
                    pos_verts[pv_id][1]
                } else {
                    pos_verts[pv_id][0]
                };
                if let Some(bg) = bone_groups {
                    if bg[u2 as usize] != bg[v2 as usize] {
                        return None;
                    }
                }
                if is_boundary[u2 as usize] && !is_boundary[v2 as usize] {
                    return None;
                }
                let pv2 = local_pos[v2 as usize];
                let qsum2 = quadrics[u2 as usize].sum(&quadrics[v2 as usize]);
                qerr = qerr.max(qsum2.eval_rms_sq(pv2[0], pv2[1], pv2[2]));
            }
            let cost = qerr + len_sq * cfg.edge_len_penalty;
            if cost <= max_qem_cost {
                Some(cost)
            } else {
                None
            }
        };

    let mut v_alive = vec![true; n_verts];
    let mut v_ver = vec![0u32; n_verts];
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(orig_tris * 3);
    let mut seen_he: HashSet<(u32, u32)> = HashSet::with_capacity(orig_tris * 3);

    for &[a, b, c] in &tris {
        for &(u, v) in &[(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)] {
            if seen_he.insert((u, v)) {
                if let Some(cost) = eval_half_edge(u, v, &quadrics, &is_boundary) {
                    heap.push(HeapEntry {
                        cost,
                        u,
                        v,
                        u_ver: 0,
                        v_ver: 0,
                    });
                }
            }
        }
    }

    let check_single_collapse =
        |u: u32, v: u32, tris: &[[u32; 3]], tri_alive: &[bool], v_tris: &[Vec<u32>]| -> bool {
            let mut shared_tris = 0usize;
            let pv = local_pos[v as usize];
            for &ti in &v_tris[u as usize] {
                if !tri_alive[ti as usize] {
                    continue;
                }
                let t = tris[ti as usize];
                if t[0] == v || t[1] == v || t[2] == v {
                    shared_tris += 1;
                    continue;
                }
                let pa = local_pos[t[0] as usize];
                let pb = local_pos[t[1] as usize];
                let pc = local_pos[t[2] as usize];
                let na = if t[0] == u { pv } else { pa };
                let nb = if t[1] == u { pv } else { pb };
                let nc = if t[2] == u { pv } else { pc };

                if let Some((oxn, oyn, ozn, _)) = tri_normal_f64(pa, pb, pc) {
                    match tri_normal_f64(na, nb, nc) {
                        Some((nxn, nyn, nzn, new_area2)) => {
                            if new_area2 < cfg.min_tri_area2
                                || (oxn * nxn + oyn * nyn + ozn * nzn) < cfg.min_normal_dot
                            {
                                return false;
                            }
                        }
                        None => return false,
                    }
                }
            }
            shared_tris > 0
        };

    let mut live_tris = tris.len();
    let mut neighbors_buf: Vec<u32> = Vec::with_capacity(48);

    while live_tris > target_tris {
        let Some(entry) = heap.pop() else {
            break;
        };
        let u = entry.u as usize;
        let v = entry.v as usize;
        if !v_alive[u]
            || !v_alive[v]
            || v_ver[u] != entry.u_ver
            || v_ver[v] != entry.v_ver
            || u == v
        {
            continue;
        }

        let pu_id = pos_id[u] as usize;
        let pv_id = pos_id[v] as usize;
        let twin_pair: Option<(u32, u32)> = if pos_verts[pu_id].len() == 2 {
            if pos_verts[pv_id].len() != 2 {
                continue;
            }
            let u2 = if pos_verts[pu_id][0] == entry.u {
                pos_verts[pu_id][1]
            } else {
                pos_verts[pu_id][0]
            };
            let v2 = if pos_verts[pv_id][0] == entry.v {
                pos_verts[pv_id][1]
            } else {
                pos_verts[pv_id][0]
            };
            if !v_alive[u2 as usize] || !v_alive[v2 as usize] || u2 == v2 {
                continue;
            }
            Some((u2, v2))
        } else {
            None
        };

        if !check_single_collapse(entry.u, entry.v, &tris, &tri_alive, &v_tris) {
            continue;
        }
        if let Some((u2, v2)) = twin_pair {
            if !check_single_collapse(u2, v2, &tris, &tri_alive, &v_tris) {
                continue;
            }
        }

        let mut collapsed_targets = [entry.v, u32::MAX];
        let mut target_count = 1usize;

        #[allow(clippy::too_many_arguments)]
        let apply_one = |cu: u32,
                         cv: u32,
                         v_alive: &mut [bool],
                         v_ver: &mut [u32],
                         quadrics: &mut [Quadric],
                         tris: &mut [[u32; 3]],
                         tri_alive: &mut [bool],
                         v_tris: &mut [Vec<u32>],
                         live_tris: &mut usize| {
            v_alive[cu as usize] = false;
            v_ver[cv as usize] = v_ver[cv as usize].wrapping_add(1);
            let qu = quadrics[cu as usize];
            quadrics[cv as usize].add_assign(&qu);

            let moved_tris = std::mem::take(&mut v_tris[cu as usize]);
            for ti in moved_tris {
                if !tri_alive[ti as usize] {
                    continue;
                }
                let t = &mut tris[ti as usize];
                if t[0] == cv || t[1] == cv || t[2] == cv {
                    tri_alive[ti as usize] = false;
                    *live_tris = live_tris.saturating_sub(1);
                    continue;
                }
                for corner in t.iter_mut() {
                    if *corner == cu {
                        *corner = cv;
                    }
                }
                if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
                    tri_alive[ti as usize] = false;
                    *live_tris = live_tris.saturating_sub(1);
                    continue;
                }
                v_tris[cv as usize].push(ti);
            }
        };

        apply_one(
            entry.u,
            entry.v,
            &mut v_alive,
            &mut v_ver,
            &mut quadrics,
            &mut tris,
            &mut tri_alive,
            &mut v_tris,
            &mut live_tris,
        );
        if let Some((u2, v2)) = twin_pair {
            apply_one(
                u2,
                v2,
                &mut v_alive,
                &mut v_ver,
                &mut quadrics,
                &mut tris,
                &mut tri_alive,
                &mut v_tris,
                &mut live_tris,
            );
            collapsed_targets[1] = v2;
            target_count = 2;
        }

        for &tv in &collapsed_targets[..target_count] {
            neighbors_buf.clear();
            for &ti in &v_tris[tv as usize] {
                if !tri_alive[ti as usize] {
                    continue;
                }
                for &c in &tris[ti as usize] {
                    if c != tv && v_alive[c as usize] {
                        neighbors_buf.push(c);
                    }
                }
            }
            neighbors_buf.sort_unstable();
            neighbors_buf.dedup();

            let tv_ver = v_ver[tv as usize];
            for &nb in &neighbors_buf {
                let nb_ver = v_ver[nb as usize];
                if let Some(cost) = eval_half_edge(tv, nb, &quadrics, &is_boundary) {
                    heap.push(HeapEntry {
                        cost,
                        u: tv,
                        v: nb,
                        u_ver: tv_ver,
                        v_ver: nb_ver,
                    });
                }
                if let Some(cost) = eval_half_edge(nb, tv, &quadrics, &is_boundary) {
                    heap.push(HeapEntry {
                        cost,
                        u: nb,
                        v: tv,
                        u_ver: nb_ver,
                        v_ver: tv_ver,
                    });
                }
            }
        }
    }

    let mut remap = vec![u32::MAX; n_verts];
    let mut new_verts = Vec::with_capacity(n_verts);
    let mut old_indices = Vec::with_capacity(n_verts);
    let mut new_indices = Vec::with_capacity(live_tris * 3);
    let mut new_aabb = Aabb::EMPTY;

    for (ti, &t) in tris.iter().enumerate() {
        if !tri_alive[ti] || t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            continue;
        }
        for &vi in &t {
            let vu = vi as usize;
            if remap[vu] == u32::MAX {
                let id = new_verts.len() as u32;
                remap[vu] = id;
                let vert = vertices[vu];
                new_aabb.expand(vert.pos);
                new_verts.push(vert);
                old_indices.push(vi);
            }
            new_indices.push(remap[vu]);
        }
    }

    *vertices = new_verts;
    *indices = new_indices;
    (new_aabb, old_indices)
}

#[inline]
fn tri_normal_f64(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<(f64, f64, f64, f64)> {
    let e1x = b[0] - a[0];
    let e1y = b[1] - a[1];
    let e1z = b[2] - a[2];
    let e2x = c[0] - a[0];
    let e2y = c[1] - a[1];
    let e2z = c[2] - a[2];
    let cx = e1y * e2z - e1z * e2y;
    let cy = e1z * e2x - e1x * e2z;
    let cz = e1x * e2y - e1y * e2x;
    let area2 = (cx * cx + cy * cy + cz * cz).sqrt();
    if !area2.is_finite() || area2 < 1e-8 {
        return None;
    }
    Some((cx / area2, cy / area2, cz / area2, area2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bumpy_grid(n: usize) -> (Vec<MeshVertex>, Vec<u32>, Aabb) {
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        let mut aabb = Aabb::EMPTY;
        for y in 0..=n {
            for x in 0..=n {
                let fx = x as f32 * 10.0;
                let fy = y as f32 * 10.0;
                let fz = ((fx * 0.05).sin() * (fy * 0.05).cos()) * 6.0;
                aabb.expand([fx, fy, fz]);
                verts.push(MeshVertex {
                    pos: [fx, fy, fz],
                    normal: [0.0, 0.0, 1.0],
                    uv: [x as f32 / n as f32, y as f32 / n as f32],
                    color: [255; 4],
                });
            }
        }
        let stride = (n + 1) as u32;
        for y in 0..n as u32 {
            for x in 0..n as u32 {
                let i00 = y * stride + x;
                let i10 = i00 + 1;
                let i01 = i00 + stride;
                let i11 = i01 + 1;
                indices.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }
        (verts, indices, aabb)
    }

    #[test]
    fn qem_reduces_dense_mesh_preserving_bounds() {
        let (mut verts, mut indices, orig_aabb) = make_bumpy_grid(20);
        let cfg = QemConfig {
            origin: orig_aabb.center(),
            ..QemConfig::new(0.50, 8.0)
        };
        let new_aabb = decimate_qem(&mut verts, &mut indices, cfg);
        let new_tris = indices.len() / 3;
        assert!(
            (350..=460).contains(&new_tris),
            "expected ~400 tris, got {new_tris}"
        );
        assert!((new_aabb.min[0] - orig_aabb.min[0]).abs() < 1e-3);
        assert!((new_aabb.max[0] - orig_aabb.max[0]).abs() < 1e-3);
    }

    #[test]
    fn qem_skinned_respects_bone_group_seams() {
        let (mut verts, mut indices, orig_aabb) = make_bumpy_grid(12);
        // Every vertex gets a distinct bone group -> zero collapses allowed!
        let groups: Vec<u64> = (0..verts.len() as u64).collect();
        let cfg = QemConfig {
            origin: orig_aabb.center(),
            ..QemConfig::new(0.30, 20.0)
        };
        let (_, old_map) = decimate_qem_skinned(&mut verts, &mut indices, cfg, &groups);
        assert_eq!(indices.len() / 3, 288);
        assert_eq!(old_map.len(), verts.len());
    }

    #[test]
    fn weld_deduplicates_identical_vertices() {
        let (mut verts, mut indices, _) = make_bumpy_grid(4);
        let dup_base = verts.len() as u32;
        let orig_len = verts.len();
        verts.extend_from_within(..);
        indices[0] += dup_base;
        let aabb = weld_vertices(&mut verts, &mut indices, WeldConfig::default());
        assert_eq!(verts.len(), orig_len);
        assert!(aabb.is_valid());
    }

    #[test]
    fn rebatch_merges_matching_keys() {
        let (v1, i1, a1) = make_bumpy_grid(2);
        let (v2, i2, a2) = make_bumpy_grid(2);
        let merged = rebatch_by_key(
            vec![
                MeshBatch {
                    vertices: v1,
                    indices: i1,
                    aabb: a1,
                    meta: "rock",
                },
                MeshBatch {
                    vertices: v2,
                    indices: i2,
                    aabb: a2,
                    meta: "rock",
                },
            ],
            |b| b.meta,
        );
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].indices.len() / 3, 16);
    }
}
