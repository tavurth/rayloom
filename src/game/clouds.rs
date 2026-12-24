//! The same cloud texture is shared by all instances, including reflections.
//! These are media only. Neither the ball solver nor player contact sees them.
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
        // Retuned against the solver bake's channel magnitudes (per-texel
        // responses reach 1.0): sunlit sides compose to about 1.0-1.2,
        // shade sides to 0.4 and the base to 0.25 instead of clipping white.
        gain: Vec3::new(0.20, 0.14, 0.05),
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

/// The shared cloud atlas side. Bakes run at twice this side and are
/// block-averaged down, then stored as one occupancy bit plus four
/// quantized bytes per occupied voxel — a small fraction of the old
/// RGBA16F footprint. The runtime volume stays dense RGBA16F, so the
/// shader and its filtering are unchanged apart from the texture size,
/// which it reads from the texture itself.
pub(crate) const CLOUD_SIDE: usize = 64;
const MAGIC: &[u8; 4] = b"CLD2";
const HEADER: usize = 4 + 4 + 4 + 16; // magic, side, projection flag, per-channel max

/// Fit the four bands to occupied rows once at decode time. Row zero
/// can hold an atlas projection with zero alpha, outside the medium.
fn support(masks: &[u8], skip_projection: bool, side: usize) -> Support {
    let mut low = side;
    let mut high = 0;
    for (row, masks) in masks.chunks_exact(side / 8).enumerate() {
        let y = row % side;
        if (skip_projection && y == 0) || (low <= y && y < high) { continue; }
        if masks.iter().any(|&m| m != 0) {
            low = low.min(y);
            high = high.max(y + 1);
        }
    }
    bands(masks, low, high.saturating_sub(low).div_ceil(4).max(1), side)
}

fn bands(masks: &[u8], low: usize, stride: usize, side: usize) -> Support {
    let n = side as f32;
    let mut bounds = [[1.; 4], [0.; 4], [1.; 4], [0.; 4], [low as f32 / n, stride as f32 / n, 1. / n, 0.]];
    for (row, masks) in masks.chunks_exact(side / 8).enumerate() {
        let Some(a) = masks.iter().position(|&m| m != 0) else { continue };
        let b = masks.iter().rposition(|&m| m != 0).unwrap();
        let x0 = a * 8 + masks[a].trailing_zeros() as usize;
        let x1 = b * 8 + 7 - masks[b].leading_zeros() as usize;
        let y = row % side;
        if y < low { continue; }
        let band = (y - low) / stride;
        let z = (row / side) as f32;
        bounds[0][band] = bounds[0][band].min((x0 as f32 - 0.5) / n);
        bounds[1][band] = bounds[1][band].max((x1 as f32 + 1.5) / n);
        bounds[2][band] = bounds[2][band].min((z - 0.5) / n);
        bounds[3][band] = bounds[3][band].max((z + 1.5) / n);
    }
    bounds
}

/// Round-to-nearest-even f32 to IEEE binary16 bits, subnormals included.
/// The wasm adapter builds without the `half` crate, so this stays std-only.
fn f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let e = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if e == 255 {
        return sign | if mantissa != 0 { 0x7e00 } else { 0x7c00 };
    }
    let exp = e - 127 + 15;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mantissa | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = (m >> shift) as u16;
        let remainder = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = remainder > halfway || (remainder == halfway && half & 1 == 1);
        return sign | half.wrapping_add(u16::from(round));
    }
    let mut half = ((exp as u16) << 10) | (mantissa >> 13) as u16;
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1) {
        half = half.wrapping_add(1);
    }
    // A carry out of the largest finite exponent rounds to the largest
    // finite value below the overflow midpoint, infinity above it.
    if half & 0x7c00 == 0x7c00 && value.abs() < 65520. {
        half = 0x7bff;
    }
    sign | half
}

/// Decode the shared asset: header, occupancy mask, then four quantized
/// bytes per occupied voxel in set-bit order. Returns the dense RGBA16F
/// volume (CLOUD_SIDE³ texels, 8 bytes each) and its fitted support bands.
pub(crate) fn unpack(bytes: &[u8]) -> Option<(Vec<u8>, Support)> {
    let (header, rest) = bytes.split_at_checked(HEADER)?;
    if &header[..4] != MAGIC {
        return None;
    }
    let side = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
    if side != CLOUD_SIDE {
        return None;
    }
    let projection = u32::from_le_bytes(header[8..12].try_into().ok()?) != 0;
    let mut max = [0f32; 4];
    for (c, slot) in max.iter_mut().enumerate() {
        *slot = f32::from_le_bytes(header[12 + 4 * c..16 + 4 * c].try_into().ok()?);
    }
    let voxels = side * side * side;
    let (masks, mut packed) = rest.split_at_checked(voxels / 8)?;
    let mut dense = vec![0u8; voxels * 8];
    for (block, &bits) in dense.chunks_exact_mut(64).zip(masks) {
        let mut mask = bits;
        while mask != 0 {
            let offset = mask.trailing_zeros() as usize * 8;
            let (texel, rest) = packed.split_at_checked(4)?;
            for c in 0..4 {
                let value = f32::from(texel[c]) / 255. * max[c];
                block[offset + 2 * c..offset + 2 * c + 2].copy_from_slice(&f16_bits(value).to_le_bytes());
            }
            packed = rest;
            mask &= mask - 1;
        }
    }
    if !packed.is_empty() {
        return None;
    }
    Some((dense, support(masks, projection, side)))
}

/// A valid empty asset, for tests that render without one cloud layer.
#[cfg(test)]
pub(crate) fn empty_file() -> Vec<u8> {
    file_from_sparse(CLOUD_SIDE, [0.; 4], &[])
}

/// Build a CLD2 asset from sparse (voxel index, RGBA8) entries for tests.
/// `max` is the per-channel scale the quantized bytes decode against.
#[cfg(test)]
pub(crate) fn file_from_sparse(side: usize, max: [f32; 4], voxels: &[(usize, [u8; 4])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&(side as u32).to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    for m in max {
        bytes.extend_from_slice(&m.to_le_bytes());
    }
    let mask_at = bytes.len();
    bytes.resize(mask_at + side.pow(3) / 8, 0);
    for &(i, q) in voxels {
        bytes[mask_at + i / 8] |= 1 << (i % 8);
        bytes.extend_from_slice(&q);
    }
    bytes
}

#[cfg(test)]
pub(super) fn fixed_support(bytes: &[u8]) -> Support {
    let masks = &bytes[HEADER..HEADER + CLOUD_SIDE * CLOUD_SIDE * CLOUD_SIDE / 8];
    let mut bounds = bands(masks, 0, CLOUD_SIDE / 4, CLOUD_SIDE);
    bounds[4] = [1. / CLOUD_SIDE as f32; 4];
    bounds
}

#[test]
fn fitted_bands_exclude_projection_and_keep_sparse_extremes() {
    let side = CLOUD_SIDE;
    let mut masks = vec![0u8; side * side * side / 8];
    masks[0] = 1;
    let empty = support(&masks, true, side);
    assert!((0..4).all(|i| empty[0][i] > empty[1][i]));
    for (x, y, z) in [(0, 32, 63), (63, 62, 0)] {
        let i = x + side * (y + side * z);
        masks[i / 8] |= 1 << (i % 8);
    }
    let b = support(&masks, true, side);
    assert_eq!(b[4][0], 0.5);
    assert_eq!(b[4][1], 0.125);
    assert!(b[0][0] < 0. && b[3][0] > 1.);
    assert!(b[1][3] > 1. && b[2][3] < 0.);
    assert!(b[0][1] > b[1][1] && b[0][2] > b[1][2]);
}

#[test]
fn f16_conversion_matches_known_values() {
    assert_eq!(f16_bits(0.), 0);
    assert_eq!(f16_bits(1.), 0x3c00);
    assert_eq!(f16_bits(-2.), 0xc000);
    assert_eq!(f16_bits(0.5), 0x3800);
    assert_eq!(f16_bits(65504.), 0x7bff);
    assert_eq!(f16_bits(f32::INFINITY), 0x7c00);
    assert_eq!(f16_bits(2f32.powi(-14)), 0x0400); // smallest normal
    assert_eq!(f16_bits(2f32.powi(-24)), 0x0001); // smallest subnormal
    assert_eq!(f16_bits(1e-9), 0); // below half a subnormal rounds to zero
    assert_eq!(f16_bits(65519.), 0x7bff); // below the overflow midpoint
    assert_eq!(f16_bits(65520.), 0x7c00);
    // Round to nearest even at the mantissa boundary.
    assert_eq!(f16_bits(1. + 2f32.powi(-11)), 0x3c00);
    assert_eq!(f16_bits(1. + 3. * 2f32.powi(-11)), 0x3c02);
}

#[cfg(feature = "gpu")]
#[test]
fn f16_conversion_matches_the_half_crate() {
    for i in 0..100_000u32 {
        let value = f32::from_bits(i.wrapping_mul(0x9e37_79b9)) * 1e-4;
        if !value.is_finite() {
            continue;
        }
        assert_eq!(f16_bits(value), half::f16::from_f32(value).to_bits(), "value {value}");
    }
}
