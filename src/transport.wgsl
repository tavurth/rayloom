// Linear operations for premultiplied radiance. No bindings or entry point.
fn rayloom_pair(a: vec3<f32>, power_a: vec3<f32>, b: vec3<f32>, power_b: vec3<f32>) -> vec3<f32> {
    return a * power_a + b * power_b;
}

fn rayloom_over(emission: vec3<f32>, gain: vec3<f32>, background: vec3<f32>) -> vec3<f32> {
    return emission + gain * background;
}

// Volume integrals use XYZ for premultiplied response and W for remaining
// transmittance. Samples use XYZ for premultiplied response and W for opacity.
fn rayloom_volume_empty() -> vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

fn rayloom_volume_accumulate(integral: vec4<f32>, sample: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(integral.xyz + sample.xyz * integral.w, integral.w * (1.0 - sample.w));
}

fn rayloom_volume_accumulate_weighted(integral: vec4<f32>, sample: vec4<f32>, coverage: f32) -> vec4<f32> {
    return rayloom_volume_accumulate(integral, sample * coverage);
}

fn rayloom_volume_transmittance(through: f32, opacity: f32, coverage: f32) -> f32 {
    let integral = vec4<f32>(0.0, 0.0, 0.0, through);
    let sample = vec4<f32>(0.0, 0.0, 0.0, opacity);
    return rayloom_volume_accumulate_weighted(integral, sample, coverage).w;
}

// The host supplies finite values and a positive step. The cursor owns sample
// positions and linear coverage; culling and texture addressing stay outside.
struct RayloomSegment {
    origin: vec3<f32>,
    direction: vec3<f32>,
    end: f32,
    step: f32,
    coverage_end: f32,
    at: f32,
};

struct RayloomSampleRequest {
    position: vec3<f32>,
    distance: f32,
    length: f32,
    coverage: f32,
};

struct RayloomSegmentStep {
    segment: RayloomSegment,
    request: RayloomSampleRequest,
};

fn rayloom_segment(origin: vec3<f32>, direction: vec3<f32>, start: f32, end: f32, step: f32) -> RayloomSegment {
    return RayloomSegment(origin, direction, end, step, end, start);
}

fn rayloom_segment_with_coverage(
    origin: vec3<f32>,
    direction: vec3<f32>,
    start: f32,
    end: f32,
    step: f32,
    coverage_end: f32,
) -> RayloomSegment {
    return RayloomSegment(origin, direction, end, step, coverage_end, start);
}

fn rayloom_segment_done(segment: RayloomSegment) -> bool {
    if !(segment.at < segment.end) {
        return true;
    }
    // Do not loop forever when the next f32 distance is not representable.
    return !(segment.at + segment.step > segment.at);
}

fn rayloom_segment_next(segment: RayloomSegment) -> RayloomSegmentStep {
    var next = segment;
    let start = segment.at;
    let advance = min(segment.step, segment.end - start);
    let coverage = clamp((segment.coverage_end - start) / segment.step, 0.0, 1.0);
    let length = segment.step * coverage;
    let distance = start + 0.5 * length;
    next.at = start + advance;
    let request = RayloomSampleRequest(segment.origin + segment.direction * distance, distance, length, coverage);
    return RayloomSegmentStep(next, request);
}
