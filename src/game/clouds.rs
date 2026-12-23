//! The same cloud texture is shared by all instances, including reflections.
//! These are media only. Neither the ball solver nor player contact sees them.
use super::gallery::{BYTES, SIZE};
use glam::Vec3;

pub(crate) struct Cloud {
    pub centre: Vec3,
    pub size: f32,
    pub yaw: f32,
    pub dusk: f32,
    pub layer: f32,
    /// Compose multipliers for the baked sky, key-sun and rim-sun channels.
    /// The small bunny cloud keeps the historic unity gains; the room-sized
    /// storm integrates near-full opacity per ray, so it needs its own gains
    /// or the compose saturates every channel to flat white.
    pub gain: Vec3,
}

// Local incident directions shared by the offline solve and both viewers.
pub(crate) const KEY: Vec3 = Vec3::new(0.41, 0.65, -0.82);
pub(crate) const RIM: Vec3 = Vec3::new(-0.9, 0.33, 0.62);
pub(crate) const STORM: usize = 1;
pub(crate) const ASYMMETRY: f32 = 0.52;
pub(crate) const DIRECT_FRACTION: f32 = 0.28;

// Approximate the direct fraction with a unit-mean Henyey-Greenstein
// lobe. The multiply scattered remainder stays diffuse.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn phase(mu: f32) -> f32 {
    let g = ASYMMETRY;
    let t = 1. + g*g - 2.*g*mu.clamp(-1., 1.);
    1. + DIRECT_FRACTION * ((1. - g*g) / (t * t.sqrt()) - 1.)
}

pub(crate) const CLOUDS: [Cloud; 2] = [
    // The court's bunny cloud, unchanged.
    Cloud {
        centre: Vec3::new(3.1, 1.94, -2.1),
        size: 3.55,
        yaw: -0.72,
        dusk: 0.05,
        layer: 0.,
        gain: Vec3::ONE,
    },
    // The left room's storm cumulus: centred so the player walks around the
    // puffy body and through its soft edges, flat base on the floor, top
    // below the ceiling.
    Cloud {
        centre: Vec3::new(-17., 0., 0.),
        size: 12.,
        yaw: 0.,
        dusk: 0.15,
        layer: 1.,
        gain: Vec3::new(0.30, 0.17, 0.05),
    },
];

const _: () = assert!(CLOUDS.len() <= 32);

// Project four horizontal bands onto XZ while decoding the shared asset.
// The extra texel on either side covers the trilinear footprint.
pub(crate) type Support = [[f32; 4]; 5];
pub(crate) type Supports = [Support; 2];
#[cfg(any(test, target_arch = "wasm32"))]
const FULL_SUPPORT: Support = [[0.; 4], [1.; 4], [0.; 4], [1.; 4], [0., 0.25, 0., 0.]];
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) const FULL: Supports = [FULL_SUPPORT, FULL_SUPPORT];

// Fit the four bands to occupied rows once at decode time. Row zero
// can hold an atlas projection with zero alpha, outside the medium.
fn support(bytes: &[u8], skip_projection: bool) -> Support {
    let mut low = SIZE;
    let mut high = 0;
    for (row, masks) in bytes.chunks_exact(SIZE / 8).enumerate() {
        let y = row % SIZE;
        if (skip_projection && y == 0) || (low <= y && y < high) { continue; }
        if masks.iter().any(|&m| m != 0) {
            low = low.min(y);
            high = high.max(y + 1);
        }
    }
    bands(bytes, low, high.saturating_sub(low).div_ceil(4).max(1))
}

fn bands(bytes: &[u8], low: usize, stride: usize) -> Support {
    let n = SIZE as f32;
    let mut bounds = [[1.; 4], [0.; 4], [1.; 4], [0.; 4], [low as f32 / n, stride as f32 / n, 1. / n, 0.]];
    for (row, masks) in bytes.chunks_exact(SIZE / 8).enumerate() {
        let Some(a) = masks.iter().position(|&m| m != 0) else { continue };
        let b = masks.iter().rposition(|&m| m != 0).unwrap();
        let x0 = a * 8 + masks[a].trailing_zeros() as usize;
        let x1 = b * 8 + 7 - masks[b].leading_zeros() as usize;
        let y = row % SIZE;
        if y < low { continue; }
        let band = (y - low) / stride;
        let z = (row / SIZE) as f32;
        bounds[0][band] = bounds[0][band].min((x0 as f32 - 0.5) / n);
        bounds[1][band] = bounds[1][band].max((x1 as f32 + 1.5) / n);
        bounds[2][band] = bounds[2][band].min((z - 0.5) / n);
        bounds[3][band] = bounds[3][band].max((z + 1.5) / n);
    }
    bounds
}

// One occupancy bit per voxel, then little-endian RGBA16F in set-bit order.
pub(crate) fn unpack(bytes: &[u8]) -> Option<(Vec<u8>, Support)> {
    let (masks, mut packed) = bytes.split_at_checked(BYTES / 8)?;
    let mut dense = vec![0; BYTES * 8];
    for (block, &bits) in dense.chunks_exact_mut(64).zip(masks) {
        let mut mask = bits;
        while mask != 0 {
            let offset = mask.trailing_zeros() as usize * 8;
            let (texel, rest) = packed.split_at_checked(8)?;
            block[offset..offset + 8].copy_from_slice(texel);
            packed = rest;
            mask &= mask - 1;
        }
    }
    if !packed.is_empty() {
        return None;
    }
    let projection = dense.chunks_exact(SIZE * SIZE * 8).all(|plane| {
        plane[..SIZE * 8].chunks_exact(8).all(|v| v[6..8] == [0, 0])
    });
    Some((dense, support(masks, projection)))
}

#[cfg(test)]
pub(super) fn fixed_support(bytes: &[u8]) -> Support {
    let mut bounds = bands(&bytes[..BYTES / 8], 0, SIZE / 4);
    bounds[4] = [1. / SIZE as f32; 4];
    bounds
}

#[test]
fn fitted_bands_exclude_projection_and_keep_sparse_extremes() {
    let mut masks = vec![0u8; BYTES / 8];
    masks[0] = 1;
    let empty = support(&masks, true);
    assert!((0..4).all(|i| empty[0][i] > empty[1][i]));
    for (x, y, z) in [(0, 64, 127), (127, 126, 0)] {
        let i = x + SIZE * (y + SIZE * z);
        masks[i / 8] |= 1 << (i % 8);
    }
    let b = support(&masks, true);
    assert_eq!(b[4][0], 0.5);
    assert_eq!(b[4][1], 0.125);
    assert!(b[0][0] < 0. && b[3][0] > 1.);
    assert!(b[1][3] > 1. && b[2][3] < 0.);
    assert!(b[0][1] > b[1][1] && b[0][2] > b[1][2]);
}
