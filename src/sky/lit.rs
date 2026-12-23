//! The cheap pre-lit bake: single scattering with self-shadowing, built
//! entirely from the shared operations. Hosts supply a density grid (any
//! cloud, any source); this module lights it. Rayloom's research renderer
//! keeps its 26-direction multiple-scattering solver as the reference to
//! compare against; this is the path for hosts that re-light continuously.
//!
//! A sample is [`VolumeSample`]: three premultiplied responses and the
//! opacity of the nominal full step, in [`SkyBasis`] order (direct sun,
//! diffuse sky, overcast). The sun channel is the transmittance from the
//! sample toward the sun through the grid, so bases sit in their own shade
//! and tops catch the light. The sky channel is the transmittance straight
//! up, weighted by the basis's diffuse pattern at the zenith. The overcast
//! channel averages the transmittance toward up and the four horizontal
//! axes, standing in for uniform dome light; light from below (the ground's
//! bounce) stays the host's to add. Source colours and powers stay outside:
//! hosts recolour the three channels at compose, and a moving sun changes
//! only the sun channel, so the other two stay reusable.
//!
//! Units are grid units throughout: density is extinction per grid unit,
//! `step` is the nominal full step the host's march will use, and samples
//! sit at integer coordinates with vacuum outside, as [`trilinear`]
//! filters them. Shadow rays start at the sample position and march with
//! the same nominal step (a midpoint rule; a sample's own cell contributes
//! its outer half to its own shadow, consistently for every sample).

use crate::volume::{RaySegment, VolumeSample, transmittance_segment};

use super::SkyBasis;

const UP: [f32; 3] = [0., 1., 0.];
/// The overcast channel averages these five directions (no down: the
/// ground's bounce is the host's).
const AROUND: [[f32; 3]; 5] = [UP, [1., 0., 0.], [-1., 0., 0.], [0., 0., 1.], [0., 0., -1.]];

/// Trilinearly filtered extinction per grid unit at `p`: samples sit at
/// integer coordinates from zero through `side - 1`, vacuum outside, the
/// same filtering the GPU's linear sampler applies to the uploaded grid.
pub fn trilinear(side: usize, densities: &[f32], p: [f32; 3]) -> f32 {
    assert!(side >= 2 && densities.len() == side.pow(3));
    assert!(p.iter().all(|v| v.is_finite()));
    let last = side - 1;
    if p.iter().any(|v| *v < 0. || *v > last as f32) {
        return 0.;
    }
    let base = p.map(|v| (v.floor() as usize).min(last - 1));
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
                let index = cell[0] + side * (cell[1] + side * cell[2]);
                result += densities[index] * weight;
            }
        }
    }
    result
}

/// The remaining transmittance from `p` along unit `direction` to the
/// grid's edge, by the shared `transmittance_segment` over [`trilinear`].
fn shadow(side: usize, densities: &[f32], p: [f32; 3], direction: [f32; 3], step: f32) -> f32 {
    let last = (side - 1) as f32;
    let mut end = f32::INFINITY;
    for axis in 0..3 {
        let d = direction[axis];
        if d > 0. {
            end = end.min((last - p[axis]) / d);
        } else if d < 0. {
            end = end.min(-p[axis] / d);
        }
    }
    if !(end > 0.) {
        return 1.;
    }
    let ray = RaySegment { origin: p, direction, start: 0., end, step };
    transmittance_segment(ray, |request| {
        let sigma = trilinear(side, densities, request.position);
        (1. - (-(f64::from(sigma) * f64::from(step))).exp()) as f32
    })
}

/// The lighting rule at one position: opacity for the nominal full step,
/// and the three basis responses premultiplied by it.
fn lit(side: usize, densities: &[f32], basis: &SkyBasis, step: f32, p: [f32; 3]) -> VolumeSample {
    let sigma = trilinear(side, densities, p);
    if !(sigma > 0.) {
        return [0.; 4];
    }
    let opacity = (1. - (-(f64::from(sigma) * f64::from(step))).exp()) as f32;
    let direct = shadow(side, densities, p, basis.sun_toward(), step);
    let up = shadow(side, densities, p, UP, step);
    let diffuse = basis.evaluate(UP)[1];
    let around = AROUND.iter().map(|&d| shadow(side, densities, p, d, step)).sum::<f32>() / AROUND.len() as f32;
    [opacity * direct, opacity * up * diffuse, opacity * around, opacity]
}

/// One pre-lit sample of the grid at `index` (x fastest, then y, then z).
/// Hosts baking large grids a slab at a time call this per sample and
/// parallelise the calls themselves; the operation is std-only and
/// deterministic.
pub fn bake_sample(side: usize, densities: &[f32], basis: &SkyBasis, step: f32, index: usize) -> VolumeSample {
    assert!(side >= 2 && densities.len() == side.pow(3) && index < densities.len());
    assert!(step.is_finite() && step > 0.);
    let x = index % side;
    let y = index / side % side;
    let z = index / side / side;
    lit(side, densities, basis, step, [x as f32, y as f32, z as f32])
}

/// Bake every sample of the grid, x fastest, then y, then z, ready for a
/// host to upload as the volume its shared march reads. Densities must be
/// finite and non-negative; `step` is the nominal full step of the march
/// that will read the result.
pub fn bake(side: usize, densities: &[f32], basis: &SkyBasis, step: f32) -> Vec<VolumeSample> {
    assert!(densities.iter().all(|v| v.is_finite() && *v >= 0.));
    (0..densities.len()).map(|i| bake_sample(side, densities, basis, step, i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::integrate_segment;

    fn grid(side: usize, sigma: f32) -> Vec<f32> {
        vec![sigma; side.pow(3)]
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }

    #[test]
    fn vacuum_bakes_to_zero() {
        let basis = SkyBasis::default();
        for sample in bake(8, &grid(8, 0.), &basis, 1.) {
            assert_eq!(sample, [0.; 4]);
        }
    }

    #[test]
    fn constant_slab_sun_channel_matches_the_analytic_transmittance() {
        // Sun along +x, sample at x = 3 of an 8-grid: the shadow ray runs
        // 4 units to the edge, so T = exp(-sigma * 4) exactly (constant
        // density makes the shared cursor's linear coverage exact).
        let sigma = 0.1f32;
        let basis = SkyBasis::new([1., 0., 0.], 8);
        let densities = grid(8, sigma);
        let sample = bake_sample(8, &densities, &basis, 1., 3 + 8 * (3 + 8 * 3));
        let opacity = 1. - (-0.1f64).exp() as f32;
        close(sample[3], opacity);
        close(sample[0], opacity * (-0.4f64).exp() as f32);
    }

    #[test]
    fn deeper_samples_are_more_shadowed_toward_the_sun() {
        let sigma = 0.1f32;
        let basis = SkyBasis::new([1., 0., 0.], 8);
        let densities = grid(8, sigma);
        let near = bake_sample(8, &densities, &basis, 1., 5 + 8 * (3 + 8 * 3));
        let far = bake_sample(8, &densities, &basis, 1., 1 + 8 * (3 + 8 * 3));
        // Four units more depth toward +x: the ratio is exp(-sigma * 4).
        close(far[0] / near[0], (-0.4f64).exp() as f32);
    }

    #[test]
    fn the_sky_channel_darkens_with_depth_below_the_top() {
        let sigma = 0.1f32;
        let basis = SkyBasis::new([1., 0., 0.], 8);
        let densities = grid(8, sigma);
        let top = bake_sample(8, &densities, &basis, 1., 3 + 8 * (6 + 8 * 3));
        let deep = bake_sample(8, &densities, &basis, 1., 3 + 8 * (1 + 8 * 3));
        let diffuse = basis.evaluate(UP)[1];
        let opacity = 1. - (-0.1f64).exp() as f32;
        close(top[1], opacity * (-0.1f64).exp() as f32 * diffuse);
        close(deep[1], opacity * (-0.6f64).exp() as f32 * diffuse);
    }

    #[test]
    fn the_overcast_channel_averages_the_five_directions() {
        let sigma = 0.1f32;
        let basis = SkyBasis::new([1., 0., 0.], 8);
        let densities = grid(8, sigma);
        let sample = bake_sample(8, &densities, &basis, 1., 3 + 8 * (3 + 8 * 3));
        // From the centre: up, +x, +z run 4 units; -x, -z run 3.
        let mean = (3. * (-0.4f64).exp() + 2. * (-0.3f64).exp()) / 5.;
        let opacity = 1. - (-0.1f64).exp() as f32;
        close(sample[2], opacity * mean as f32);
    }

    #[test]
    fn a_moving_sun_changes_only_the_sun_channel() {
        let densities = grid(8, 0.1);
        let east = bake(8, &densities, &SkyBasis::new([1., 0., 0.], 8), 1.);
        let west = bake(8, &densities, &SkyBasis::new([-1., 0., 0.], 8), 1.);
        for (a, b) in east.iter().zip(&west) {
            assert_eq!(a[1].to_bits(), b[1].to_bits(), "sky channel moved with the sun");
            assert_eq!(a[2].to_bits(), b[2].to_bits(), "overcast channel moved with the sun");
        }
        assert!(east.iter().zip(&west).any(|(a, b)| a[0] != b[0]), "sun channel ignored the sun");
    }

    #[test]
    fn baked_then_marched_matches_the_dense_reference() {
        // A smooth blob; the march through the baked, filtered samples
        // against the same march evaluating the rule at each step directly.
        let side = 8usize;
        let mut densities = vec![0f32; side.pow(3)];
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let p = [x as f32, y as f32, z as f32];
                    let r = ((p[0] - 3.5).powi(2) + (p[1] - 3.5).powi(2) + (p[2] - 3.5).powi(2)).sqrt();
                    densities[x + side * (y + side * z)] = 0.25 * (1. - r / 3.5).max(0.);
                }
            }
        }
        let basis = SkyBasis::new([0.6, 0.8, 0.], 8);
        let baked = bake(side, &densities, &basis, 1.);
        let ray = RaySegment { origin: [-2., 3.5, 3.5], direction: [1., 0., 0.], start: 0., end: 12., step: 0.5 };
        let filtered = |data: &[VolumeSample], p: [f32; 3]| {
            let last = side - 1;
            if p.iter().any(|v| *v < 0. || *v > last as f32) {
                return [0.; 4];
            }
            let base = p.map(|v| (v.floor() as usize).min(last - 1));
            let f: [f32; 3] = std::array::from_fn(|axis| p[axis] - base[axis] as f32);
            let mut out = [0.; 4];
            for z in 0..2 {
                for y in 0..2 {
                    for x in 0..2 {
                        let o = [x, y, z];
                        let w = (0..3).map(|axis| if o[axis] == 0 { 1. - f[axis] } else { f[axis] }).product::<f32>();
                        let cell: [usize; 3] = std::array::from_fn(|axis| base[axis] + o[axis]);
                        let s = data[cell[0] + side * (cell[1] + side * cell[2])];
                        for c in 0..4 {
                            out[c] += s[c] * w;
                        }
                    }
                }
            }
            out
        };
        let through_baked = integrate_segment(ray, |request| filtered(&baked, request.position));
        let dense = integrate_segment(ray, |request| lit(side, &densities, &basis, 1., request.position));
        for c in 0..4 {
            let error = (through_baked[c] - dense[c]).abs();
            assert!(error <= 0.02 + 0.05 * dense[c].abs(), "channel {}: {} vs {}", c, through_baked[c], dense[c]);
        }
    }

    #[test]
    fn results_are_deterministic_bits() {
        let densities = grid(8, 0.1);
        let basis = SkyBasis::default();
        let a = bake(8, &densities, &basis, 1.);
        let b = bake(8, &densities, &basis, 1.);
        assert_eq!(a, b);
        for (i, sample) in a.iter().enumerate() {
            assert_eq!(*sample, bake_sample(8, &densities, &basis, 1., i));
        }
    }
}
