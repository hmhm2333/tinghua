// Pairwise transport adapted from the Xiaoyaoyou wick study. The field is
// immutable paper RGB + absorption. Transport fractional changes in paper
// reflectance so equally glazed fibres do not exchange their own texture.
inline float3 reference(float4 h) {
    return fmax(h.xyz, .01f);
}

inline float4 exchange(float4 a, float4 b, float4 ha, float4 hb, float stride_scale) {
    float wet = fmax(a.w, b.w);
    if (wet == 0.f) return (float4)(0.f);
    float both = fmin(a.w, b.w);
    float permeability = clamp(ha.w*hb.w, .14f, 1.39f) * stride_scale;
    float flux = .128f * (b.w-a.w) * permeability * (.21f+.79f*smoothstep(.006f, .11f, wet));
    flux = clamp(flux, -.22f*a.w, .22f*b.w);

    float3 ca = (a.xyz-ha.xyz)/(reference(ha)*(a.w+.07f));
    float3 cb = (b.xyz-hb.xyz)/(reference(hb)*(b.w+.07f));
    float3 carried = flux * (flux > 0.f ? cb : ca);
    float3 spread = (cb-ca) * (.021f*fmin(1.f, both*6.6f)*permeability*both);
    // One colour layer: limit remobilisation as the paper dries.
    float mobility = .5f * smoothstep(.002f, .11f, wet);
    return (float4)((carried+spread)*mobility, flux);
}

kernel void wick(global const float4 *input, global float4 *output, global const float4 *field,
                 int width, int height, int step, int diagonal) {
    int i = get_global_id(0), x = i%width, y = i/width;
    float4 a = input[i], h = field[i], change = 0.f;
    for (int j=0; j<4; j++) {
        int dx = ((int4)(1, 0, -1, 0))[j], dy = ((int4)(0, 1, 0, -1))[j];
        int xx = x+step*(dx-diagonal*dy), yy = y+step*(dy+diagonal*dx);
        if (xx<0 || xx>=width || yy<0 || yy>=height) continue;
        int k = xx+yy*width;
        change += exchange(a, input[k], h, field[k], step>1 ? .86f : 1.f);
    }
    change.xyz *= reference(h);
    float4 m = a+change;
    m.w -= .00041f*h.w + .0012f*m.w;
    output[i] = clamp(m, 0.f, 1.f);
}
