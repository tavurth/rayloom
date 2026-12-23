use super::*;
use crate::volume::{integrate_segment, transmittance_segment};

fn ray(origin: [f32; 3], direction: [f32; 3], start: f32, end: f32, step: f32) -> RaySegment {
    RaySegment { origin, direction, start, end, step }
}

fn manual_cloud(side: usize, densities: Vec<f32>) -> Cloud {
    assert_eq!(densities.len(), side.pow(3));
    let mut cloud = Cloud { side, densities, nodes: Vec::new() };
    cloud.build_node([0; 3], [side - 1; 3]);
    cloud
}

fn opacity(cloud: &Cloud, nominal_length: f64, request: SampleRequest) -> f32 {
    let optical_depth = f64::from(cloud.density(request.position)) * nominal_length;
    (1. - (-optical_depth).exp()) as f32
}

fn prelit(cloud: &Cloud, nominal_length: f64, request: SampleRequest) -> VolumeSample {
    let value = opacity(cloud, nominal_length, request);
    [0.2 * value, 0.4 * value, 0.8 * value, value]
}

fn nominal_length(ray: &RaySegment) -> f64 {
    physical_step(ray.step, ray.direction)
}

fn close(actual: impl Into<f64>, expected: impl Into<f64>) {
    let actual = actual.into();
    let expected = expected.into();
    assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
}

#[test]
fn presets_are_deterministic_and_seed_dependent() {
    for kind in [CloudKind::Stratus, CloudKind::Cumulus, CloudKind::Congestus, CloudKind::Dome, CloudKind::Cumulonimbus] {
        let a = Cloud::new(16, kind, 7);
        let b = Cloud::new(16, kind, 7);
        let c = Cloud::new(16, kind, 8);
        assert_eq!(a.densities, b.densities);
        assert_ne!(a.densities, c.densities);
        assert!(a.densities.iter().all(|value| value.is_finite() && *value >= 0.));
    }
}

#[test]
fn stratus_layers_have_flat_bases() {
    for base in [0.28, 0.50, 0.72] {
        assert_eq!(stratus([0.5, base - 0.0001, 0.5], 7), 0.);
        assert!(stratus([0.5, base + 0.001, 0.5], 7) > 0.);
    }
}

#[test]
fn cumulus_has_a_flat_base_and_denser_cores() {
    assert_eq!(cumulus([0.5, 0.259, 0.5], 7), 0.);
    assert!(cumulus([0.5, 0.30, 0.5], 7) > 0.);
    let core = cumulus([0.5, 0.45, 0.5], 7);
    let edge = cumulus([0.72, 0.45, 0.5], 7);
    assert!(core > edge);
    assert!(edge >= 0.);
}

#[test]
fn dome_has_a_floor_base_and_a_hemispherical_envelope() {
    assert_eq!(dome([0.5, 0.49, 0.5], 7), 0.);
    assert_eq!(dome([0.5, 0.5, 0.5], 7), 0.);
    assert!(dome([0.5, 0.65, 0.5], 7) > 0.);
    assert_eq!(dome([0.99, 0.65, 0.5], 7), 0.);
    let cloud = Cloud::new(16, CloudKind::Dome, 7);
    assert!(cloud.densities().iter().any(|&density| density > 0.));
    assert!(cloud.densities().iter().all(|&density| density.is_finite() && density >= 0.));
}

#[test]
fn congestus_has_a_flat_base_and_rounded_turrets() {
    assert_eq!(congestus([0.5, 0.49, 0.5], 7), 0.);
    assert_eq!(congestus([0.5, 0.5, 0.5], 7), 0.);
    assert!(congestus([0.5, 0.62, 0.5], 7) > 0.);
    assert!(congestus([0.52, 0.84, 0.5], 7) > 0.);
    assert_eq!(congestus([0.5, 1., 0.5], 7), 0.);
    assert_eq!(congestus([0., 0.7, 0.5], 7), 0.);
    let core = congestus([0.5, 0.68, 0.5], 7);
    let haze = congestus([0.9, 0.68, 0.5], 7);
    assert!(core > haze, "core {core} not denser than edge haze {haze}");
    let cloud = Cloud::new(16, CloudKind::Congestus, 7);
    assert!(cloud.densities().iter().any(|&density| density > 0.));
    assert!(cloud.densities().iter().all(|&density| density.is_finite() && density >= 0.));
}

#[test]
fn cumulonimbus_has_a_narrow_tower_and_a_broad_anvil() {
    assert_eq!(cumulonimbus([0.5, 0.49, 0.5], 7), 0.);
    assert_eq!(cumulonimbus([0.5, 0.5, 0.5], 7), 0.);
    assert!(cumulonimbus([0.5, 0.625, 0.5], 7) > 0.);
    assert_eq!(cumulonimbus([0.85, 0.625, 0.5], 7), 0.);
    assert!(cumulonimbus([0.85, 0.9, 0.5], 7) > 0.);
    assert_eq!(cumulonimbus([0.5, 1., 0.5], 7), 0.);
    let cloud = Cloud::new(16, CloudKind::Cumulonimbus, 7);
    assert!(cloud.densities().iter().any(|&density| density > 0.));
    assert!(cloud.densities().iter().all(|&density| density.is_finite() && density >= 0.));
}

#[test]
fn sky_basis_separates_sun_diffuse_sky_and_overcast() {
    let basis = SkyBasis::default();
    let at_sun = basis.evaluate(basis.sun_toward);
    close(at_sun[0], 1.);
    close(at_sun[2], 1.);
    let away = basis.evaluate(basis.sun_toward.map(|value| -value));
    close(away[0], 0.);
    close(away[2], 1.);
    assert!(basis.evaluate([0., 1., 0.])[1] > basis.evaluate([0., -1., 0.])[1]);
    let scaled = basis.evaluate(basis.sun_toward.map(|value| value * 12.));
    close(scaled[0], at_sun[0]);
    let extreme = SkyBasis::new([f32::MAX, 0., 0.], 8);
    close(extreme.evaluate([f32::MAX, 0., 0.])[0], 1.);
    let tiny = SkyBasis::new([1e-30, 0., 0.], 8);
    close(tiny.evaluate([1e-30, 0., 0.])[0], 1.);
}

#[test]
fn empty_cloud_skips_every_sample() {
    let side = 8usize;
    let cloud = manual_cloud(side, vec![0.; side.pow(3)]);
    let ray = ray([0.; 3], [1., 0., 0.], 0., 7., 1.);
    let mut calls = 0;
    let integral = cloud.integrate(ray, |_| {
        calls += 1;
        [0.; 4]
    });
    assert_eq!(integral, VOLUME_EMPTY);
    assert_eq!(calls, 0);
    assert_eq!(cloud.transmittance(ray), 1.);
}

#[test]
fn hierarchy_matches_full_marches_for_both_presets() {
    for kind in [CloudKind::Stratus, CloudKind::Cumulus] {
        let cloud = Cloud::new(16, kind, 19);
        let last = 15. as f32;
        let rays = [
            ray([0.25 * last, 0.5 * last, 0.5 * last], [1., 0., 0.], -2., last + 2., 1.),
            ray([0.5 * last, 0.45 * last, 0.5 * last], [0., 1., 0.], 0., last, 0.75),
            ray([last + 1., 0.4 * last, 0.5 * last], [-1., 0., 0.], 0., last + 2., 1.),
            ray([0.5 * last, 0.3 * last, last + 2.], [0.0001, 0.1, -2.], 0.25, last * 1.5, 0.6),
            ray([-1., 0.5 * last, 0.5 * last], [0., 1., 0.], 0., last, 1.),
        ];
        for (index, ray) in rays.into_iter().enumerate() {
            let length = nominal_length(&ray);
            let mut fast_positions = Vec::new();
            let fast = cloud.integrate(ray, |request| {
                if cloud.density(request.position) > 0. {
                    fast_positions.push(request.position);
                }
                prelit(&cloud, length, request)
            });
            let mut full_positions = Vec::new();
            let full = integrate_segment(ray, |request| {
                if cloud.density(request.position) > 0. {
                    full_positions.push(request.position);
                }
                prelit(&cloud, length, request)
            });
            assert_eq!(fast_positions, full_positions, "{kind:?} requests {index}");
            assert_eq!(fast, full, "{kind:?} ray {index}");
            let fast_sun = cloud.transmittance(ray);
            let full_sun = transmittance_segment(ray, |request| opacity(&cloud, length, request));
            assert_eq!(fast_sun, full_sun, "{kind:?} sun ray {index}");
        }
    }
}

#[test]
fn hierarchy_matches_thin_sheet_filter_footprints() {
    let side = 8usize;
    let mut densities = vec![0.; side.pow(3)];
    densities[3 + side * (3 + side * 3)] = 0.5;
    let cloud = manual_cloud(side, densities);
    let rays = [
        ray([-1., 3., 3.], [1., 0., 0.], 0., 10., 0.5),
        ray([-1., 3.49, 3.], [1., 0., 0.], 0., 10., 0.5),
        ray([9., 3.99, 3.], [-1., 0., 0.], 0.25, 10., 0.75),
        ray([3.5, 3.5, 8.], [0.2, -0.1, -1.], 0., 10., 0.6),
    ];
    for (index, ray) in rays.into_iter().enumerate() {
        let length = nominal_length(&ray);
        let fast = cloud.integrate(ray, |request| prelit(&cloud, length, request));
        let full = integrate_segment(ray, |request| prelit(&cloud, length, request));
        assert_eq!(fast, full, "sheet ray {index}");
        assert_eq!(
            cloud.transmittance(ray),
            transmittance_segment(ray, |request| { opacity(&cloud, length, request) })
        );
    }
}

#[test]
fn root_tangent_preserves_nonzero_lattice_sample() {
    let side = 8usize;
    let mut densities = vec![0.; side.pow(3)];
    densities[side * side * 3] = 0.5;
    let cloud = manual_cloud(side, densities);
    let ray = ray([-1., 1., 3.], [1., -1., 0.], 0., 3., 2.);
    let length = nominal_length(&ray);
    let full = integrate_segment(ray, |request| prelit(&cloud, length, request));
    close(full[3], (-2f32.sqrt()).exp());
    let fast = cloud.integrate(ray, |request| prelit(&cloud, length, request));
    assert_eq!(fast, full);
    assert_eq!(cloud.transmittance(ray), full[3]);
}

#[test]
fn node_face_ties_do_not_duplicate_samples() {
    let side = 8usize;
    let mut densities = vec![0.; side.pow(3)];
    densities[4 + side * (4 + side * 4)] = 0.5;
    let cloud = manual_cloud(side, densities);
    let rays = [
        ray([-1., 4., 4.], [1., 0., 0.], 0., 10., 0.5),
        ray([-1., -1., 4.], [1., 1., 0.], 0., 10., 0.75),
        ray([9., 4., 4.], [-1., 0., 0.], 0.25, 10., 0.75),
    ];
    for (index, ray) in rays.into_iter().enumerate() {
        let length = nominal_length(&ray);
        let mut fast_calls = 0;
        let fast = cloud.integrate(ray, |request| {
            fast_calls += 1;
            prelit(&cloud, length, request)
        });
        let mut full_calls = 0;
        let full = integrate_segment(ray, |request| {
            full_calls += 1;
            prelit(&cloud, length, request)
        });
        assert_eq!(fast, full, "face tie {index}");
        assert!(fast_calls <= full_calls, "face tie {index} duplicated samples");
        assert_eq!(cloud.transmittance(ray), full[3], "face tie sun {index}");
    }
}

#[test]
fn direction_scale_preserves_the_physical_ray() {
    let side = 8usize;
    let mut densities = vec![0.; side.pow(3)];
    densities[side * side * 3] = 0.5;
    let cloud = manual_cloud(side, densities);
    let base = ray([-1., 1., 3.], [1., -1., 0.], 0., 3., 2.);
    let scaled = ray([-1., 1., 3.], [2., -2., 0.], 0., 1.5, 1.);
    let base_length = nominal_length(&base);
    let scaled_length = nominal_length(&scaled);
    close(base_length, scaled_length);
    let expected = integrate_segment(base, |request| prelit(&cloud, base_length, request));
    let actual = cloud.integrate(scaled, |request| prelit(&cloud, scaled_length, request));
    for channel in 0..4 {
        close(actual[channel], expected[channel]);
    }
    close(cloud.transmittance(scaled), expected[3]);
}

#[test]
fn extreme_direction_scale_preserves_transmittance() {
    let side = 8usize;
    let cloud = manual_cloud(side, vec![0.5; side.pow(3)]);
    let base = ray([0.; 3], [1., 0., 0.], 0., 1., 1.);
    let tiny = ray([0.; 3], [1e-30, 0., 0.], 0., 1e30, 1e30);
    let huge = ray([0.; 3], [1e20, 0., 0.], 0., 1e-20, 1e-20);
    let expected = cloud.transmittance(base);
    close(expected, 0.6065307);
    close(cloud.transmittance(tiny), expected);
    close(cloud.transmittance(huge), expected);
}

#[test]
fn nominal_length_does_not_overflow_before_step_scaling() {
    let side = 8usize;
    let cloud = manual_cloud(side, vec![0.5; side.pow(3)]);
    let step = 1e-38f32;
    let base = ray([0.; 3], [1., 1., 1.], 0., step * f32::MAX, step * f32::MAX);
    let extreme = ray([0.; 3], [f32::MAX; 3], 0., step, step);
    let expected = cloud.transmittance(base);
    close(expected, 0.0525006);
    close(cloud.transmittance(extreme), expected);
}

#[test]
fn overflowed_nominal_step_preserves_vacuum_and_opacity() {
    let side = 8usize;
    let mut densities = vec![0.; side.pow(3)];
    densities[0] = 0.5;
    let cloud = manual_cloud(side, densities);
    let ray = ray([1., 0., 0.], [f32::MAX, 0., 0.], -1., 1., 2.);
    assert_eq!(cloud.density([1., 0., 0.]), 0.);
    assert_eq!(cloud.transmittance(ray), 1.);

    let mut densities = vec![0.; side.pow(3)];
    densities[1] = 0.5;
    let cloud = manual_cloud(side, densities);
    assert_eq!(cloud.transmittance(ray), 0.);
}

#[test]
fn empty_regions_avoid_density_callbacks() {
    let cloud = Cloud::new(32, CloudKind::Stratus, 11);
    let ray = ray([0., 2., 16.], [1., 0., 0.], 0., 31., 1.);
    let mut fast_calls = 0;
    let fast = cloud.integrate(ray, |_| {
        fast_calls += 1;
        [0.; 4]
    });
    let mut full_calls = 0;
    let full = integrate_segment(ray, |_| {
        full_calls += 1;
        [0.; 4]
    });
    assert_eq!(fast, full);
    assert_eq!(fast_calls, 0);
    assert_eq!(full_calls, 31);
}

fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state as f32 / u32::MAX as f32
}

#[test]
fn hierarchy_matches_randomized_sparse_volumes_and_rays() {
    let side = 8usize;
    let mut state = 0x1234_5678u32;
    let densities = (0..side.pow(3))
        .map(|_| if random(&mut state) < 0.22 { 0.03 + random(&mut state) * 0.4 } else { 0. })
        .collect();
    let cloud = manual_cloud(side, densities);
    for index in 0..256 {
        let origin: [f32; 3] = std::array::from_fn(|_| -2. + random(&mut state) * 12.);
        let mut direction: [f32; 3] = std::array::from_fn(|_| -1. + random(&mut state) * 2.);
        if dot(direction, direction) < 1e-8 {
            direction = [1., 0., 0.];
        }
        let start = -2. + random(&mut state) * 3.;
        let end = start + 1. + random(&mut state) * 12.;
        let step = 0.2 + random(&mut state) * 1.3;
        let ray = ray(origin, direction, start, end, step);
        let length = nominal_length(&ray);
        let mut fast_calls = 0;
        let fast = cloud.integrate(ray, |request| {
            fast_calls += 1;
            prelit(&cloud, length, request)
        });
        let mut full_calls = 0;
        let full = integrate_segment(ray, |request| {
            full_calls += 1;
            prelit(&cloud, length, request)
        });
        assert_eq!(fast, full, "random ray {index} {ray:?}");
        assert!(fast_calls <= full_calls, "random ray {index} duplicated samples");
        assert_eq!(
            cloud.transmittance(ray),
            transmittance_segment(ray, |request| opacity(&cloud, length, request)),
            "random sun ray {index} {ray:?}"
        );
    }
}
