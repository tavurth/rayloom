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

// Intersect four filter-expanded boxes with p + t*v, t in [0,limit].
// The direction is displacement per unit step. Return a conservative
// interval on the original sampling lattice. A reversed or zero span
// has no samples. Inverted box coordinates denote an empty lane.
fn rayloom_unit_span4(p: vec3f, v: vec3f, limit: f32,
    xmin: vec4f, xmax: vec4f, ymin: vec4f, ymax: vec4f, zmin: vec4f, zmax: vec4f) -> vec2f {
    // Replacing a nearly parallel component by epsilon moves the ray by
    // at most 2*epsilon*limit. Expand those axes by the same amount.
    let parallel = abs(v)<vec3f(1e-12);
    let inv = 1.0/select(v,vec3f(1e-12),parallel);
    let pad = select(vec3f(0),vec3f(2e-12*limit),parallel);
    let x0 = (xmin-p.x-pad.x)*inv.x;
    let x1 = (xmax-p.x+pad.x)*inv.x;
    let y0 = (ymin-p.y-pad.y)*inv.y;
    let y1 = (ymax-p.y+pad.y)*inv.y;
    let z0 = (zmin-p.z-pad.z)*inv.z;
    let z1 = (zmax-p.z+pad.z)*inv.z;
    let lo = max(vec4f(0),max(max(min(x0,x1),min(y0,y1)),min(z0,z1)));
    let hi = min(vec4f(limit),min(min(max(x0,x1),max(y0,y1)),max(z0,z1)));
    let hit = (xmin<=xmax) & (ymin<=ymax) & (zmin<=zmax) & (lo<=hi);
    let a = select(vec4f(limit+2.0),lo,hit);
    let b = select(vec4f(-2.0),hi,hit);
    let first = min(min(a.x,a.y),min(a.z,a.w));
    let last = max(max(b.x,b.y),max(b.z,b.w));
    return clamp(vec2f(floor(first)-1.0,ceil(last)+1.0),vec2f(0),vec2f(limit));
}

// Four full unit intervals on an integer lattice. The caller checks
// first+4 <= min(end, coverage_end) and keeps fractional tails on the cursor.
// All distances are independent, with no accumulated position drift.
fn rayloom_unit_midpoints(first: u32) -> vec4<f32> {
    return vec4<f32>(f32(first)) + vec4<f32>(0.5, 1.5, 2.5, 3.5);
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
