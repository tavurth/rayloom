// Static, non-overlapping media. Each ray integrates only the part between
// its origin and the next opaque hit, including when the eye is inside.
@group(0) @binding(5) var clouds: texture_3d<f32>;

fn cloud_local(cs: vec2f, p: vec3f) -> vec3f {
    return vec3f(cs.x*p.x-cs.y*p.z, p.y, cs.y*p.x+cs.x*p.z);
}

// Four horizontal slabs conservatively cover the texture's nonzero
// texels including filtering support. Intersect all four in parallel.
fn support(p: vec3f, v: vec3f, length_voxels: f32, layer: u32) -> vec2f {
    let s = 5u*layer;
    let band = game.support[s+4u];
    let y = band.x + band.y*vec4f(0,1,2,3);
    return rayloom_unit_span4(p, v, length_voxels, game.support[s], game.support[s+1u],
        y-band.z, y+band.y+band.z, game.support[s+2u], game.support[s+3u]);
}

fn cloud_sample(p: vec3f, layer: f32) -> vec4f {
    // Keep the trilinear footprint inside the selected half of the atlas.
    let edge = 0.5/f32(textureDimensions(clouds,0).x);
    let z = clamp(p.z,edge,1.0-edge);
    return textureSampleLevel(clouds,filtering,vec3f(p.xy,0.5*(z+layer)),0.0);
}

// The direct fraction follows a unit-mean Henyey-Greenstein lobe.
// Its angle is constant along a straight segment, including reflections.
fn storm_phase(mu: vec2f) -> vec2f {
    let t = 1.0+PHASE_G*PHASE_G-2.0*PHASE_G*clamp(mu,vec2f(-1),vec2f(1));
    return 1.0+DIRECT_FRACTION*((1.0-PHASE_G*PHASE_G)*inverseSqrt(t)/t-1.0);
}

// The floor projection occupies y=0 in the storm atlas. It covers twice
// the cloud width. Filter only in XZ, and leave local light spill intact.
fn floor_deck(p: vec3f, local: vec3f, half: vec3f, aa: f32, id: u32) -> vec3f {
    let base = deck(local.xz,half.xz,aa);
    let s = game.clouds[STORM];
    if id != DOME_ROOM || s.centre.w <= 0.0 { return base; }
    let uv = 0.5 + cloud_local(s.pose.xy,p-s.centre.xyz).xz/(2.0*s.centre.w);
    if any(abs(uv-0.5)>vec2f(0.5)) { return base; }
    let y = 0.5/f32(textureDimensions(clouds,0).x);
    let pos = vec3f(uv.x,y,0.5*(uv.y+s.pose.w));
    let loss = textureSampleLevel(clouds,filtering,pos,0.0).xyz;
    let shadow = 0.26*loss.x + 0.46*mix(loss.y,loss.z,s.pose.z);
    return base*(1.0-shadow);
}

// RGB contains premultiplied scattered light. W is per-sample opacity.
fn media(o: vec3f, d: vec3f, limit: f32) -> vec4f {
    if !(limit > 0.0 && dot(d,d) > 0.0) { return vec4f(0.0,0.0,0.0,1.0); }
    var light = vec3f(0.0);
    var gain = 1.0;
    var candidates = 0u;
    for (var i = 0u; i < CLOUD_COUNT; i++) {
        let s = game.clouds[i].centre;
        let v = s.xyz-o;
        let delta = v-d*clamp(dot(v,d),0.0,limit);
        if (s.w > 0.0) & (dot(delta,delta) <= 0.75*s.w*s.w) { candidates |= 1u<<i; }
    }
    for (var pass_index = 0u; pass_index < CLOUD_COUNT && candidates != 0u; pass_index++) {
        // Select by ray entry, independent of instance or room order.
        var first = limit;
        var last = 0.0;
        var index = 0u;
        var remaining = candidates;
        for (var j = 0u; j < CLOUD_COUNT && remaining != 0u; j++) {
            let i = firstTrailingBit(remaining);
            remaining &= remaining-1u;
            let s = game.clouds[i];
            let q = cloud_local(s.pose.xy, o-s.centre.xyz);
            let ray = cloud_local(s.pose.xy, d);
            let parallel = ray == vec3f(0.0);
            if any(parallel & (abs(q)>vec3f(0.5*s.centre.w))) {
                candidates &= ~(1u<<i);
                continue;
            }
            let inv = 1.0/select(ray,vec3f(1.0),parallel);
            let a = (-0.5*s.centre.w-q)*inv;
            let b = (0.5*s.centre.w-q)*inv;
            let lo = select(min(a,b),vec3f(0.0),parallel);
            let hi = select(max(a,b),vec3f(limit),parallel);
            let start = max(0.0,max(lo.x,max(lo.y,lo.z)));
            let end = min(limit,min(hi.x,min(hi.y,hi.z)));
            if end <= start {
                candidates &= ~(1u<<i);
            } else if start < first {
                index = i;
                first = start;
                last = end;
            }
        }
        if last <= first { break; }
        candidates &= ~(1u<<index);
        let s = game.clouds[index];
        let side = f32(textureDimensions(clouds,0).x);
        let origin = cloud_local(s.pose.xy, o+d*first-s.centre.xyz)/s.centre.w+0.5;
        let step = cloud_local(s.pose.xy,d)/side;
        // A normalized ray can travel at most one cube diagonal. Bound
        // work geometrically even for a degenerate secondary direction.
        let diagonal = sqrt(3.0)*side;
        let length_voxels = min(diagonal,(last-first)*side/s.centre.w);
        var integral = rayloom_volume_empty();
        var moment = 0.0;
        let span = support(origin,step,length_voxels,u32(s.pose.w));
        if span.y <= span.x { continue; }
        let end = u32(ceil(span.y));
        // Every lane here covers exactly one voxel. Only the scalar
        // remainder needs the general cursor's clipping and weights.
        var j = u32(span.x);
        for (; j + 4u <= u32(span.y); j += 4u) {
            let t = rayloom_unit_midpoints(j);
            let a = cloud_sample(origin+step*t.x,s.pose.w);
            let b = cloud_sample(origin+step*t.y,s.pose.w);
            let c = cloud_sample(origin+step*t.z,s.pose.w);
            let e = cloud_sample(origin+step*t.w,s.pose.w);
            moment += integral.w*a.w*t.x;
            integral = rayloom_volume_accumulate(integral,a);
            moment += integral.w*b.w*t.y;
            integral = rayloom_volume_accumulate(integral,b);
            moment += integral.w*c.w*t.z;
            integral = rayloom_volume_accumulate(integral,c);
            moment += integral.w*e.w*t.w;
            integral = rayloom_volume_accumulate(integral,e);
        }
        var cursor = rayloom_segment_with_coverage(origin,step,f32(j),f32(end),1.0,length_voxels);
        for (; j < end; j++) {
            let next = rayloom_segment_next(cursor);
            cursor = next.segment;
            let request = next.request;
            let sample = cloud_sample(request.position,s.pose.w);
            moment += integral.w*(sample.w*request.coverage)*request.distance;
            integral = rayloom_volume_accumulate_weighted(integral,sample,request.coverage);
        }
        var response = integral.xyz;
        let through = integral.w;
        let opacity = 1.0-through;
        if opacity > 0.0 {
            // Split the analytic glow integral at the mean absorption
            // depth. Glows in front remain visible, those behind are dimmed.
            let split = clamp(first+(moment/opacity)*s.centre.w/side,first,last);
            if index == STORM {
                let view = step * side;
                let phase = storm_phase(vec2f(dot(view,STORM_KEY),dot(view,STORM_RIM)));
                response *= vec3f(1.0,phase);
            }
            let dusk = s.pose.z;
            let sky = mix(vec3f(0.31,0.52,0.98),vec3f(0.38,0.21,0.58),dusk);
            let key = vec3f(11.0,12.0,14.0)*(1.0-dusk);
            let rim = vec3f(19.0,8.0,3.5)*dusk;
            let color = sky*response.x*s.gain.x+key*response.y*s.gain.y+rim*response.z*s.gain.z;
            light += gain*(color+opacity*volume(o,d,split));
            gain *= through;
        }
    }
    return vec4f(light + gain*volume(o,d,limit), gain);
}
