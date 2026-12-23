//! Deterministic synthetic sky clouds and a fixed scalar lighting basis.
//! Density and empty-space hierarchy are independent of lighting. Hosts supply
//! pre-lit samples and retain textures, bindings and source colours; [`bake`]
//! builds those samples from a density grid through the shared transmittance.

mod lit;
pub use lit::{bake, bake_sample, trilinear};

use crate::volume::{
    RaySegment, SampleRequest, SegmentCursor, VOLUME_EMPTY, VolumeIntegral, VolumeSample, accumulate_weighted,
};

/// Fixed procedural cloud families. Coordinates are normalized to the grid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CloudKind {
    Stratus,
    Cumulus,
    Congestus,
    Dome,
    Cumulonimbus,
}

/// Three scalar illumination patterns: direct sun, diffuse sky and overcast.
/// Directions point toward the source. Source colours and powers stay outside.
#[derive(Clone, Copy, Debug)]
pub struct SkyBasis {
    sun_toward: [f32; 3],
    direct_lobe_power: u32,
}

impl SkyBasis {
    pub fn new(sun_toward: [f32; 3], direct_lobe_power: u32) -> Self {
        assert!(direct_lobe_power > 0 && direct_lobe_power <= i32::MAX as u32);
        Self { sun_toward: normalize(sun_toward), direct_lobe_power }
    }

    /// Evaluate `[direct_sun, diffuse_sky, overcast]` in one direction.
    pub fn evaluate(&self, toward_source: [f32; 3]) -> [f32; 3] {
        let direction = normalize(toward_source);
        let sun = dot(direction, self.sun_toward).max(0.).powi(self.direct_lobe_power as i32);
        [sun, 0.41 + 0.38 * direction[1], 1.]
    }

    /// The normalized direction toward the sun.
    pub fn sun_toward(&self) -> [f32; 3] {
        self.sun_toward
    }
}

impl Default for SkyBasis {
    fn default() -> Self {
        Self::new([-0.75, 0.9, -0.34], 8)
    }
}

struct Node {
    min: [usize; 3],
    max: [usize; 3],
    occupied: bool,
    children: Option<Box<[usize; 8]>>,
}

/// A deterministic density grid with a filter-conservative occupancy octree.
/// Grid samples sit at integer coordinates from zero through `side - 1`.
pub struct Cloud {
    side: usize,
    densities: Vec<f32>,
    nodes: Vec<Node>,
}

impl Cloud {
    /// Build a fixed preset. `side` must be a power of two in `8..=128`.
    pub fn new(side: usize, kind: CloudKind, seed: u32) -> Self {
        assert!(side >= 8 && side <= 128 && side.is_power_of_two(), "side must be a power of two in 8..=128");
        let last = side - 1;
        let mut densities = Vec::with_capacity(side.pow(3));
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let p = [x as f32 / last as f32, y as f32 / last as f32, z as f32 / last as f32];
                    densities.push(match kind {
                        CloudKind::Stratus => stratus(p, seed),
                        CloudKind::Cumulus => cumulus(p, seed),
                        CloudKind::Congestus => congestus(p, seed),
                        CloudKind::Dome => dome(p, seed),
                        CloudKind::Cumulonimbus => cumulonimbus(p, seed),
                    });
                }
            }
        }
        let mut cloud = Self { side, densities, nodes: Vec::new() };
        cloud.build_node([0; 3], [last; 3]);
        cloud
    }

    pub fn side(&self) -> usize {
        self.side
    }

    /// Extinction samples with x fastest, then y, then z, for host bakers.
    pub fn densities(&self) -> &[f32] {
        &self.densities
    }

    /// Trilinearly filtered extinction per grid unit. Outside the grid is vacuum.
    pub fn density(&self, p: [f32; 3]) -> f32 {
        assert!(p.iter().all(|value| value.is_finite()));
        let last = self.side - 1;
        if p.iter().any(|value| *value < 0. || *value > last as f32) {
            return 0.;
        }
        let base = p.map(|value| (value.floor() as usize).min(last - 1));
        let fraction: [f32; 3] = std::array::from_fn(|axis| p[axis] - base[axis] as f32);
        let mut result = 0.;
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let offset = [x, y, z];
                    let weight = (0..3)
                        .map(|axis| if offset[axis] == 0 { 1. - fraction[axis] } else { fraction[axis] })
                        .product::<f32>();
                    let cell: [usize; 3] = std::array::from_fn(|axis| base[axis] + offset[axis]);
                    let index = cell[0] + self.side * (cell[1] + self.side * cell[2]);
                    result += self.densities[index] * weight;
                }
            }
        }
        result
    }

    /// Integrate pre-lit samples through occupied nodes in front-to-back order.
    /// The callback must return zero wherever [`Cloud::density`] is zero. The
    /// original ray lattice, fractional coverage and accumulation order are
    /// identical to [`crate::volume::integrate_segment`].
    pub fn integrate(&self, ray: RaySegment, mut sample: impl FnMut(SampleRequest) -> VolumeSample) -> VolumeIntegral {
        let mut integral = VOLUME_EMPTY;
        let mut cursor = ray.cursor();
        if ray.end <= ray.start {
            return integral;
        }
        self.integrate_node(0, &ray, &mut cursor, &mut sample, &mut integral);
        integral
    }

    /// Sun-ray transmittance through the same hierarchy and shared accumulation.
    /// Density is converted using the nominal physical step, including direction
    /// length; the shared cursor then applies fractional linear coverage once.
    pub fn transmittance(&self, ray: RaySegment) -> f32 {
        let nominal_length = physical_step(ray.step, ray.direction);
        self.integrate(ray, |request| {
            let optical_depth = f64::from(self.density(request.position)) * nominal_length;
            let opacity = (1. - (-optical_depth).exp()) as f32;
            [0., 0., 0., opacity]
        })[3]
    }

    fn region_occupied(&self, min: [usize; 3], max: [usize; 3]) -> bool {
        let last = self.side - 1;
        let lo = min.map(|value| value.saturating_sub(1));
        let hi = max.map(|value| (value + 1).min(last));
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    if self.densities[x + self.side * (y + self.side * z)] > 0. {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn build_node(&mut self, min: [usize; 3], max: [usize; 3]) -> usize {
        let occupied = self.region_occupied(min, max);
        let index = self.nodes.len();
        self.nodes.push(Node { min, max, occupied, children: None });
        if occupied && max[0] - min[0] >= 2 {
            let mid: [usize; 3] = std::array::from_fn(|axis| min[axis] + (max[axis] - min[axis]) / 2);
            let mut children = [0; 8];
            for z in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        let offset = [x, y, z];
                        let child_min: [usize; 3] =
                            std::array::from_fn(|axis| if offset[axis] == 0 { min[axis] } else { mid[axis] + 1 });
                        let child_max: [usize; 3] =
                            std::array::from_fn(|axis| if offset[axis] == 0 { mid[axis] } else { max[axis] });
                        let child = self.build_node(child_min, child_max);
                        children[x + 2 * y + 4 * z] = child;
                    }
                }
            }
            self.nodes[index].children = Some(Box::new(children));
        }
        index
    }

    fn integrate_node(
        &self,
        index: usize,
        ray: &RaySegment,
        cursor: &mut SegmentCursor,
        sample: &mut impl FnMut(SampleRequest) -> VolumeSample,
        integral: &mut VolumeIntegral,
    ) {
        let node = &self.nodes[index];
        let Some((entry, exit)) = intersection(ray, node.min, node.max) else { return };
        let entry = entry.max(ray.start);
        let exit = exit.min(ray.end);
        if exit < entry {
            return;
        }
        cursor.skip_before(entry);
        if !node.occupied {
            cursor.skip_before(exit);
            return;
        }
        let Some(children) = &node.children else {
            loop {
                let mut next = *cursor;
                let Some(request) = next.next() else { break };
                if request.distance < entry {
                    *cursor = next;
                    continue;
                }
                if request.distance > exit {
                    break;
                }
                *cursor = next;
                accumulate_weighted(integral, sample(request), request.coverage);
            }
            return;
        };
        let mut order = Vec::with_capacity(8);
        for &child in children.iter() {
            let child_node = &self.nodes[child];
            if let Some((entry, _)) = intersection(ray, child_node.min, child_node.max) {
                order.push((entry, child));
            }
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, child) in order {
            self.integrate_node(child, ray, cursor, sample, integral);
        }
    }
}

fn intersection(ray: &RaySegment, min: [usize; 3], max: [usize; 3]) -> Option<(f32, f32)> {
    let mut entry = ray.start;
    let mut exit = ray.end;
    for axis in 0..3 {
        let origin = ray.origin[axis];
        let direction = ray.direction[axis];
        let lo = min[axis] as f32;
        let hi = max[axis] as f32 + 1.;
        if direction == 0. {
            if origin < lo || origin > hi {
                return None;
            }
            continue;
        }
        let a = (lo - origin) / direction;
        let b = (hi - origin) / direction;
        entry = entry.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (exit >= entry).then_some((entry, exit))
}

/// A soft upper hemisphere with its base at normalized Y = 0.5. The host
/// places that base on the floor and scales the normalized grid to world size.
fn dome(p: [f32; 3], seed: u32) -> f32 {
    let q = [p[0] - 0.5, p[1] - 0.5, p[2] - 0.5];
    if q[1] < 0. {
        return 0.;
    }
    let radius = dot(q, q).sqrt();
    if radius >= 0.5 {
        return 0.;
    }
    let cap = ((0.5 - radius) / 0.08).clamp(0., 1.);
    let base = (q[1] / 0.10).clamp(0., 1.);
    let billow = fbm([p[0] * 4., p[1] * 4., p[2] * 4.], seed);
    let wisps = fbm([p[0] * 9. + q[1] * 2., p[1] * 9. - q[0] * 3., p[2] * 9. + 4.7], seed ^ 0x68bc21eb);
    0.14 * cap * base * (0.18 + 0.82 * billow) * (0.72 + 0.28 * wisps)
}

/// A towering cumulonimbus with a narrow rising body and a broad anvil.
/// Normalized Y = 0.5 is the floor and Y = 1 is the top of the anvil.
/// Two noise scales billow the tower's surface into cauliflower lumps, the
/// anvil's noise is stretched sideways into fibres, and the base and top
/// fade in over noise-varying heights so their edges stay ragged.
fn cumulonimbus(p: [f32; 3], seed: u32) -> f32 {
    let height = (p[1] - 0.5) * 2.;
    if !(0. ..=1.).contains(&height) {
        return 0.;
    }
    let billow = fbm([p[0] * 4., height * 2.6, p[2] * 4.], seed);
    let lumps = fbm([p[0] * 9. + height * 1.5, height * 6., p[2] * 9. - 2.3], seed ^ 0x68bc21eb);
    let fibre = fbm([p[0] * 2.2, height * 9., p[2] * 7. + 4.7], seed ^ 0x1b873593);
    let anvil_t = ((height - 0.58) / 0.22).clamp(0., 1.);
    let anvil = anvil_t * anvil_t * (3. - 2. * anvil_t);
    let tower_radius = 0.17 + 0.05 * (1. - height);
    let billows = (billow - 0.5) * 0.10 + (lumps - 0.5) * 0.05;
    let radius = tower_radius + (0.46 - tower_radius) * anvil + billows * (1. - 0.5 * anvil) + (fibre - 0.5) * 0.06 * anvil;
    let dx = p[0] - (0.5 + 0.06 * height);
    let dz = p[2] - (0.5 - 0.03 * height);
    let radial = (dx * dx + dz * dz).sqrt();
    let edge = 0.03 + 0.05 * lumps;
    let horizontal = ((radius - radial) / edge).clamp(0., 1.);
    let base = (height / (0.05 + 0.06 * billow)).clamp(0., 1.);
    let top = ((1. - height) / (0.04 + 0.05 * fibre)).clamp(0., 1.);
    let body = 1. - 0.30 * anvil;
    let core = 0.30 + 0.70 * (1. - (radial / radius.max(1e-3)).min(1.));
    0.20 * horizontal * base * top * body * core * (0.55 + 0.45 * billow) * (0.80 + 0.20 * lumps)
}

/// A towering cumulus: a flat ragged base, a wide mound of rounded
/// cauliflower lobes with a few taller turrets, and no anvil. Normalized
/// Y = 0.5 is the floor. The core is dense and the edges billow softly;
/// a border fade keeps the grid boundary clean.
fn congestus(p: [f32; 3], seed: u32) -> f32 {
    const LOBES: [([f32; 3], [f32; 3]); 7] = [
        ([0.50, 0.68, 0.50], [0.30, 0.20, 0.28]),
        ([0.30, 0.72, 0.46], [0.16, 0.17, 0.15]),
        ([0.70, 0.645, 0.54], [0.17, 0.115, 0.16]),
        ([0.465, 0.83, 0.50], [0.145, 0.12, 0.13]),
        ([0.48, 0.62, 0.68], [0.15, 0.12, 0.13]),
        ([0.55, 0.63, 0.32], [0.14, 0.12, 0.13]),
        ([0.22, 0.60, 0.55], [0.10, 0.09, 0.10]),
    ];
    if p[1] < 0.5 {
        return 0.;
    }
    // Start at negative infinity: seeding the max-reduction with 0 would pin
    // the field at zero outside every lobe, leaving the noise band open
    // across the whole grid as a fog box.
    let mut field = f32::NEG_INFINITY;
    for (centre, radii) in LOBES {
        let q: [f32; 3] = std::array::from_fn(|axis| (p[axis] - centre[axis]) / radii[axis]);
        field = field.max(1. - dot(q, q).sqrt());
    }
    // Displace the shared envelope in grid-independent coordinates. Keep
    // the interior continuous and leave genuine vacuum outside the fringe.
    if field < -0.48 {
        return 0.;
    }
    let warp = p.map(|x| x * 5.);
    let q: [f32; 3] = std::array::from_fn(|i| {
        p[i] + 0.085 * (fbm(warp, seed ^ [17, 43, 97][i]) - 0.5)
    });
    let plume = fbm(q.map(|x| x * 7.), seed ^ 0x68bc21eb);
    let curl = fbm(q.map(|x| x * 23.), seed ^ 0x1b873593);
    // Nested rounded cells break the silhouette into turrets and scallops.
    // They share the plume displacement, so smaller lobes follow larger ones.
    let coarse = billows(q, 9., seed);
    let fine = billows(q, 21., seed ^ 0x7feb352d);
    let edge = field + 0.88 * (plume - 0.5) + 0.48 * (coarse - 0.5)
        + 0.26 * (fine - 0.5) + 0.46 * (curl - 0.5);
    let cover = (edge * 5.).clamp(0., 1.) * ((field + 0.48) * 5.).clamp(0., 1.);
    let base = ((p[1] - 0.5) * 30. - 0.85 * curl).clamp(0., 1.);
    let top = ((1. - p[1]) * 28.).clamp(0., 1.);
    0.34 * cover * base * top * (0.28 + plume) * (0.45 + curl)
}

// Distance to the nearest jittered cell centre, with a smooth crown.
fn billows(p: [f32; 3], frequency: f32, seed: u32) -> f32 {
    let q = p.map(|x| x * frequency);
    let [i, j, k] = q.map(|v| v.floor() as i32);
    let mut nearest = 1.;
    for x in i - 1..=i + 1 {
        for y in j - 1..=j + 1 {
            for z in k - 1..=k + 1 {
                let cell = [x, y, z];
                let delta = std::array::from_fn(|axis| {
                    let jitter = hash(x, y, z, seed ^ [13, 79, 151][axis]);
                    q[axis] - cell[axis] as f32 - (0.12 + 0.76 * jitter)
                });
                nearest = f32::min(nearest, dot(delta, delta));
            }
        }
    }
    1. - 1.8 * nearest
}

fn stratus(p: [f32; 3], seed: u32) -> f32 {
    const BASES: [f32; 3] = [0.28, 0.50, 0.72];
    const THICKNESS: [f32; 3] = [0.055, 0.045, 0.035];
    let mut density = 0.;
    for layer in 0..3 {
        let base = BASES[layer];
        let thickness = THICKNESS[layer];
        if p[1] < base || p[1] > base + thickness {
            continue;
        }
        let height = (p[1] - base) / thickness;
        let vertical = if height < 0.7 { 1. } else { (1. - height) / 0.3 };
        let q = [p[0] * 3.2 + layer as f32 * 7.1, p[1] * 2., p[2] * 3.2 - layer as f32 * 3.7];
        let billow = fbm(q, seed.wrapping_add(layer as u32 * 101));
        let dx = p[0] - 0.5;
        let dz = p[2] - 0.5;
        let radius = (dx * dx + dz * dz).sqrt();
        let edge = 0.40 + 0.12 * (billow - 0.5);
        let horizontal = ((edge - radius) / 0.07).clamp(0., 1.);
        let core = (1. - radius / edge).clamp(0., 1.);
        density += 0.10 * vertical * horizontal * (0.35 + 0.65 * core);
    }
    density
}

fn cumulus(p: [f32; 3], seed: u32) -> f32 {
    const BASE: f32 = 0.26;
    const BLOBS: [([f32; 3], [f32; 3]); 6] = [
        ([0.50, 0.45, 0.50], [0.22, 0.20, 0.22]),
        ([0.32, 0.37, 0.48], [0.15, 0.12, 0.16]),
        ([0.68, 0.38, 0.52], [0.16, 0.13, 0.15]),
        ([0.48, 0.36, 0.32], [0.17, 0.11, 0.14]),
        ([0.52, 0.39, 0.68], [0.16, 0.13, 0.17]),
        ([0.53, 0.60, 0.51], [0.13, 0.12, 0.13]),
    ];
    if p[1] < BASE {
        return 0.;
    }
    let mut field = f32::NEG_INFINITY;
    for (centre, radii) in BLOBS {
        let q: [f32; 3] = std::array::from_fn(|axis| (p[axis] - centre[axis]) / radii[axis]);
        field = field.max(1. - dot(q, q).sqrt());
    }
    field += 0.22 * (fbm([p[0] * 4., p[1] * 4., p[2] * 4.], seed) - 0.5);
    let envelope = (field * 3.).clamp(0., 1.);
    let core = field.clamp(0., 1.);
    0.075 * envelope * (0.30 + 0.70 * core)
}

fn fbm(p: [f32; 3], seed: u32) -> f32 {
    let mut q = p;
    let mut amplitude = 0.5;
    let mut result = 0.;
    for octave in 0..4u32 {
        result += amplitude * noise(q, seed.wrapping_add(octave.wrapping_mul(0x9e3779b9)));
        q = [q[1] * 2.03 + q[2] * 0.17 + 4.7, q[2] * 2.03 + q[0] * 0.11 + 1.3, q[0] * 2.03 + q[1] * 0.13 + 7.1];
        amplitude *= 0.5;
    }
    result / 0.9375
}

fn noise(p: [f32; 3], seed: u32) -> f32 {
    let base = p.map(|value| value.floor() as i32);
    let fraction: [f32; 3] = std::array::from_fn(|axis| p[axis] - base[axis] as f32);
    let weight = fraction.map(|value| value * value * (3. - 2. * value));
    let mut result = 0.;
    for z in 0..2 {
        for y in 0..2 {
            for x in 0..2 {
                let offset = [x, y, z];
                let w = (0..3)
                    .map(|axis| if offset[axis] == 0 { 1. - weight[axis] } else { weight[axis] })
                    .product::<f32>();
                let cell: [i32; 3] = std::array::from_fn(|axis| base[axis] + offset[axis] as i32);
                result += w * hash(cell[0], cell[1], cell[2], seed);
            }
        }
    }
    result
}

fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut n = (x as u32).wrapping_mul(0x8da6b343)
        ^ (y as u32).wrapping_mul(0xd8163841)
        ^ (z as u32).wrapping_mul(0xcb1ab31f)
        ^ seed;
    n = (n ^ (n >> 16)).wrapping_mul(0x7feb352d);
    n = (n ^ (n >> 15)).wrapping_mul(0x846ca68b);
    (n ^ (n >> 16)) as f32 / u32::MAX as f32
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn physical_step(step: f32, direction: [f32; 3]) -> f64 {
    let scale = direction.iter().fold(0f64, |scale, value| scale.max(f64::from(*value).abs()));
    if scale == 0. {
        return 0.;
    }
    let scaled = direction.map(|value| f64::from(value) / scale);
    let norm = scale * scaled.iter().map(|value| value * value).sum::<f64>().sqrt();
    f64::from(step) * norm
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    assert!(v.iter().all(|value| value.is_finite()));
    let scale = v.iter().fold(0f32, |scale, value| scale.max(value.abs()));
    assert!(scale > 0., "direction must be finite and nonzero");
    let scaled = v.map(|value| value / scale);
    let scaled_length = dot(scaled, scaled).sqrt();
    scaled.map(|value| value / scaled_length)
}

#[cfg(test)]
mod tests;
