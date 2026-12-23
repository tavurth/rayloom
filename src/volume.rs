//! Integrate pre-lit participating-media samples along a finite ray segment.
//! Hosts own volume addressing, filtering, empty-space skipping and bindings.
//!
//! A sample is `[premultiplied RGB response, opacity]` for a nominal full
//! step. An integral is `[premultiplied RGB response, remaining transmittance]`.
//! The segment cursor supplies linear coverage for a fractional tail. Opacity
//! is scalar; coloured extinction and source recolouring remain separate.

/// One filtered, pre-lit volume sample. RGB is premultiplied by opacity.
pub type VolumeSample = [f32; 4];

/// The integrated response and remaining scalar transmittance of a segment.
pub type VolumeIntegral = [f32; 4];

/// An empty segment: no response and unit transmittance.
pub const VOLUME_EMPTY: VolumeIntegral = [0., 0., 0., 1.];

/// A finite ray segment. Distances are measured along `direction`, which need
/// not be normalized. `step` is the nominal sampling interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaySegment {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub start: f32,
    pub end: f32,
    pub step: f32,
}

impl RaySegment {
    /// The position at `distance` along this ray.
    pub fn point(&self, distance: f32) -> [f32; 3] {
        std::array::from_fn(|axis| self.origin[axis] + self.direction[axis] * distance)
    }

    fn validate(&self) {
        assert!(self.origin.iter().chain(self.direction.iter()).all(|value| value.is_finite()));
        assert!(self.direction.iter().any(|value| *value != 0.), "ray direction must be nonzero");
        assert!(self.start.is_finite() && self.end.is_finite());
        assert!(self.step.is_finite() && self.step > 0., "ray step must be positive and finite");
    }

    /// Make an iterator over this segment's sample intervals.
    pub fn cursor(&self) -> SegmentCursor {
        self.cursor_with_coverage_end(self.end)
    }

    /// Make a cursor whose sampling bounds can be conservatively padded beyond
    /// the physical `coverage_end`. This is useful when a host's empty-space
    /// bounds include a filtering footprint. Coverage still comes from the
    /// physical end, never from the padding.
    pub fn cursor_with_coverage_end(&self, coverage_end: f32) -> SegmentCursor {
        self.validate();
        assert!(coverage_end.is_finite());
        SegmentCursor { ray: *self, at: self.start, coverage_end }
    }
}

/// One sample request from [`integrate_segment`] or [`SegmentCursor`].
/// `position` is the coverage-adjusted interval midpoint, `distance` its ray
/// parameter, `length` its effective sampled extent, and `coverage` the
/// fraction of the nominal step to apply to a full-step sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleRequest {
    pub position: [f32; 3],
    pub distance: f32,
    pub length: f32,
    pub coverage: f32,
}

/// The shared interval iterator. Hosts may skip a request for culling, but
/// must not change its position, coverage, or accumulation order.
#[derive(Clone, Copy, Debug)]
pub struct SegmentCursor {
    ray: RaySegment,
    at: f32,
    coverage_end: f32,
}

impl SegmentCursor {
    /// Advance past requests before `distance` without changing the original
    /// floating-point lattice. Skipped requests do not reach the host sampler.
    pub(crate) fn skip_before(&mut self, distance: f32) {
        assert!(distance.is_finite());
        while self.at < self.ray.end {
            let mut next = *self;
            let Some(request) = next.next() else { break };
            if request.distance >= distance {
                break;
            }
            *self = next;
        }
    }
}

impl Iterator for SegmentCursor {
    type Item = SampleRequest;

    fn next(&mut self) -> Option<Self::Item> {
        if !(self.at < self.ray.end) {
            return None;
        }
        let start = self.at;
        let advance = self.ray.step.min(self.ray.end - start);
        let coverage = ((self.coverage_end - start) / self.ray.step).clamp(0., 1.);
        let length = self.ray.step * coverage;
        let distance = start + 0.5 * length;
        let next = start + advance;
        // Match the WGSL cursor when the next f32 distance is not representable.
        if next <= start {
            return None;
        }
        self.at = next;
        Some(SampleRequest { position: self.ray.point(distance), distance, length, coverage })
    }
}

/// Accumulate one already-integrated sample in front-to-back order.
///
/// The sample's RGB and opacity must describe the same interval. In
/// particular, a host using linear coverage for a fractional tail can call
/// [`accumulate_weighted`] instead of resampling the volume.
#[inline]
pub fn accumulate(integral: &mut VolumeIntegral, sample: VolumeSample) {
    for channel in 0..3 {
        integral[channel] += sample[channel] * integral[3];
    }
    integral[3] *= 1. - sample[3];
}

/// Accumulate a full-step sample with linear coverage scaling. This preserves
/// the convention used by Rayloom's existing fractional-tail marches.
#[inline]
pub fn accumulate_weighted(integral: &mut VolumeIntegral, sample: VolumeSample, coverage: f32) {
    accumulate(integral, sample.map(|value| value * coverage));
}

/// Integrate a finite segment, calling `sample` at each interval midpoint.
///
/// The callback returns a nominal-full-step sample, not a density. The shared
/// cursor scales both its RGB response and opacity by [`SampleRequest::coverage`]
/// before front-to-back accumulation, including for a fractional final step.
/// This is the same linear-coverage convention in the CPU and WGSL paths.
/// Return zero for vacuum. No geometry searches or source enumeration are
/// performed here. An interval with `end <= start` returns [`VOLUME_EMPTY`].
///
/// ```
/// use rayloom::volume::{integrate_segment, RaySegment, VOLUME_EMPTY};
///
/// let ray = RaySegment {
///     origin: [0.; 3],
///     direction: [1., 0., 0.],
///     start: 0.,
///     end: 0.,
///     step: 1.,
/// };
/// assert_eq!(integrate_segment(ray, |_| [1.; 4]), VOLUME_EMPTY);
/// ```
pub fn integrate_segment(ray: RaySegment, mut sample: impl FnMut(SampleRequest) -> VolumeSample) -> VolumeIntegral {
    let mut integral = VOLUME_EMPTY;
    for request in ray.cursor() {
        accumulate_weighted(&mut integral, sample(request), request.coverage);
    }
    integral
}

/// Integrate scalar opacity along a finite segment and return the remaining
/// transmittance. The callback returns nominal-full-step opacity in `0..=1`;
/// fractional intervals use the same linear coverage as [`integrate_segment`].
///
/// ```
/// use rayloom::volume::{transmittance_segment, RaySegment};
///
/// let ray = RaySegment {
///     origin: [0.; 3],
///     direction: [1., 0., 0.],
///     start: 0.,
///     end: 2.,
///     step: 1.,
/// };
/// assert_eq!(transmittance_segment(ray, |_| 0.5), 0.25);
/// ```
pub fn transmittance_segment(ray: RaySegment, mut opacity: impl FnMut(SampleRequest) -> f32) -> f32 {
    integrate_segment(ray, |request| [0., 0., 0., opacity(request)])[3]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
    }

    fn close_integral(actual: VolumeIntegral, expected: VolumeIntegral) {
        for channel in 0..4 {
            close(actual[channel], expected[channel]);
        }
    }

    fn ray(origin: [f32; 3], direction: [f32; 3], start: f32, end: f32, step: f32) -> RaySegment {
        RaySegment { origin, direction, start, end, step }
    }

    #[test]
    fn empty_and_reversed_intervals_do_no_work() {
        let mut calls = 0;
        let empty = integrate_segment(ray([0.; 3], [1., 0., 0.], 2., 2., 1.), |_| {
            calls += 1;
            [1.; 4]
        });
        assert_eq!(empty, VOLUME_EMPTY);
        assert_eq!(calls, 0);
        let vacuum = integrate_segment(ray([0.; 3], [1., 0., 0.], -1., 1., 0.5), |_| [0.; 4]);
        assert_eq!(vacuum, VOLUME_EMPTY);
    }

    #[test]
    fn cursor_skips_only_requests_before_the_requested_distance() {
        let ray = ray([0.; 3], [2., 0., 0.], 0.25, 5.75, 0.75);
        let full: Vec<_> = ray.cursor().collect();
        for i in 0..40 {
            let distance = -1. + i as f32 * 0.37;
            let mut cursor = ray.cursor();
            cursor.skip_before(distance);
            let skipped: Vec<_> = cursor.collect();
            let first = full.iter().position(|request| skipped.first() == Some(request)).unwrap_or(full.len());
            assert_eq!(skipped.as_slice(), &full[first..]);
            assert!(full[..first].iter().all(|request| request.distance < distance));
        }
    }

    #[test]
    fn unrepresentable_steps_end_the_cursor() {
        let start = 1e20f32;
        let end = f32::from_bits(start.to_bits() + 1);
        assert!(end > start);
        assert!(ray([0.; 3], [1., 0., 0.], start, end, 1.).cursor().next().is_none());
    }

    #[test]
    fn constant_slab_matches_shared_linear_coverage() {
        let opacity = 0.3;
        let source = [0.4, 0.8, 1.2];
        let result = integrate_segment(ray([0.; 3], [1., 0., 0.], 0.25, 3., 1.), |_| {
            [source[0] * opacity, source[1] * opacity, source[2] * opacity, opacity]
        });
        let full = 1. - opacity;
        let through = full * full * (1. - opacity * 0.75);
        for channel in 0..3 {
            let expected = source[channel] * opacity * (1. + full + 0.75 * full * full);
            close(result[channel], expected);
        }
        close(result[3], through);
    }

    #[test]
    fn transmittance_matches_a_constant_slab_with_a_fractional_tail() {
        let opacity = 0.3;
        let mut requests = Vec::new();
        let result = transmittance_segment(ray([0.; 3], [1., 0., 0.], 0.25, 3., 1.), |request| {
            requests.push(request);
            opacity
        });
        close(result, (1. - opacity) * (1. - opacity) * (1. - opacity * 0.75));
        assert_eq!(requests.len(), 3);
        close(requests[2].coverage, 0.75);
        close(requests[2].distance, 2.625);
        assert_eq!(transmittance_segment(ray([0.; 3], [1., 0., 0.], -1., 1., 0.5), |_| 0.), 1.);
    }

    #[test]
    fn transmittance_preserves_vacuum_gaps_and_reversed_directions() {
        fn opacity(request: SampleRequest) -> f32 {
            match request.position[0] {
                0.5 => 0.5,
                3.5 => 0.25,
                _ => 0.,
            }
        }
        let forward = transmittance_segment(ray([0.; 3], [1., 0., 0.], 0., 5., 1.), opacity);
        let reverse = transmittance_segment(ray([5., 0., 0.], [-1., 0., 0.], 0., 5., 1.), opacity);
        close(forward, 0.5 * 0.75);
        close(reverse, forward);
    }

    #[test]
    fn linear_coverage_matches_the_existing_fractional_tail() {
        let sample = [0.2, 0.4, 0.6, 0.5];
        let mut integral = VOLUME_EMPTY;
        accumulate(&mut integral, sample);
        accumulate_weighted(&mut integral, sample, 0.25);
        close_integral(integral, [sample[0] * 1.125, sample[1] * 1.125, sample[2] * 1.125, 0.4375]);
    }

    #[test]
    fn clipped_reversed_rays_report_exact_intervals() {
        let origin = [1., 2., 3.];
        let direction = [-2., 0.5, 0.];
        let mut requests = Vec::new();
        integrate_segment(ray(origin, direction, 1.25, 3.5, 1.), |request| {
            requests.push(request);
            [0.; 4]
        });
        assert_eq!(requests.len(), 3);
        for (request, &(distance, length, coverage)) in
            requests.iter().zip(&[(1.75, 1., 1.), (2.75, 1., 1.), (3.375, 0.25, 0.25)])
        {
            close(request.distance, distance);
            close(request.length, length);
            close(request.coverage, coverage);
            for axis in 0..3 {
                close(request.position[axis], origin[axis] + direction[axis] * distance);
            }
        }

        let near_parallel = integrate_segment(ray([0.; 3], [1e-12, 1., 0.], 0., 0.5, 0.25), |request| {
            assert!(request.position.iter().all(|value| value.is_finite()));
            [0.; 4]
        });
        assert_eq!(near_parallel, VOLUME_EMPTY);
    }

    #[test]
    fn conservative_padding_does_not_change_physical_coverage() {
        let requests: Vec<_> = ray([0.; 3], [1., 0., 0.], 0., 3., 1.).cursor_with_coverage_end(2.25).collect();
        assert_eq!(requests.len(), 3);
        for (request, &(distance, coverage)) in requests.iter().zip(&[(0.5, 1.), (1.5, 1.), (2.125, 0.25)]) {
            close(request.distance, distance);
            close(request.coverage, coverage);
            close(request.length, coverage);
        }
    }

    #[test]
    fn vacuum_gaps_preserve_order_and_transmittance() {
        let first = [0.2, 0.4, 0.6, 0.5];
        let second = [1., 0.5, 0.25, 0.25];
        let result = integrate_segment(ray([0.; 3], [1., 0., 0.], 0., 5., 1.), |request| {
            if request.distance == 0.5 {
                first
            } else if request.distance == 3.5 {
                second
            } else {
                [0.; 4]
            }
        });
        let expected = [first[0] + 0.5 * second[0], first[1] + 0.5 * second[1], first[2] + 0.5 * second[2], 0.5 * 0.75];
        close_integral(result, expected);
    }

    #[test]
    fn response_channels_can_be_recoloured_after_integration() {
        let first = [0.2, 0.4, 0.8, 0.5];
        let second = [0.1, 0.3, 0.7, 0.25];
        let result = integrate_segment(ray([0.; 3], [1., 0., 0.], 0., 2., 1.), |request| {
            if request.distance == 0.5 { first } else { second }
        });
        let sources = [2., 3., 4.];
        for channel in 0..3 {
            let expected = sources[channel] * (first[channel] + (1. - first[3]) * second[channel]);
            close(result[channel] * sources[channel], expected);
        }
        close(result[3], (1. - first[3]) * (1. - second[3]));
    }

    fn filtered(data: &[VolumeSample], side: usize, position: [f32; 3]) -> VolumeSample {
        let base = position.map(|value| value.floor() as isize);
        let fraction: [f32; 3] = std::array::from_fn(|axis| position[axis] - base[axis] as f32);
        let mut result = [0.; 4];
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let offset = [x, y, z];
                    let cell: [usize; 3] =
                        std::array::from_fn(|axis| (base[axis] + offset[axis]).clamp(0, side as isize - 1) as usize);
                    let weight: f32 = (0..3)
                        .map(|axis| if offset[axis] == 0 { 1. - fraction[axis] } else { fraction[axis] })
                        .product();
                    let index = cell[0] + side * (cell[1] + side * cell[2]);
                    for channel in 0..4 {
                        result[channel] += data[index][channel] * weight;
                    }
                }
            }
        }
        result
    }

    #[test]
    fn filtered_thin_sheets_are_order_independent_for_constant_source() {
        let side: usize = 3;
        let source = [0.2, 0.4, 0.6];
        let mut data = vec![[0.; 4]; side.pow(3)];
        for y in 0..side {
            for z in 0..side {
                let index = 1 + side * (y + side * z);
                data[index] = [source[0] * 0.5, source[1] * 0.5, source[2] * 0.5, 0.5];
            }
        }
        let draw = |origin, direction| {
            integrate_segment(ray(origin, direction, 0., 2., 0.5), |request| filtered(&data, side, request.position))
        };
        let forward = draw([0., 0.5, 0.5], [1., 0., 0.]);
        let reverse = draw([2., 0.5, 0.5], [-1., 0., 0.]);
        close_integral(forward, reverse);
        assert!(forward[3] > 0. && forward[3] < 1.);
        for position in [[0., 0., 0.], [2., 2., 2.], [1., 0., 2.]] {
            assert!(filtered(&data, side, position).iter().all(|value| value.is_finite()));
        }
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn volume_wgsl_composes_without_a_device() {
        use wgpu::naga::{
            front::wgsl,
            valid::{Capabilities, ValidationFlags, Validator},
        };
        let module = wgsl::parse_str(crate::TRANSPORT_WGSL).unwrap();
        Validator::new(ValidationFlags::all(), Capabilities::empty()).validate(&module).unwrap();
    }
}
