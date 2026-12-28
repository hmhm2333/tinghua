// Single-writer pixels. The in-order queue preserves the sequence of marks.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

inline uint3 ground(int i, global const uchar *rgb, global const uint *decode) {
    uchar3 c = vload3(i, rgb);
    return (uint3)(decode[c.x], decode[c.y], decode[c.z]);
}

kernel void paint(global ushort *linear, global uint *deadline,
                  global const uchar *rgb, global const ushort *absorb,
                  global const uint *decode, global const uchar *encode,
                  global const ushort2 *gain, global const ushort *trans,
                  global uint *data, int4 box, int4 page, int4 args, double depth) {
    const int x = get_global_id(0), y = get_global_id(1);
    const int w = page.x, h = page.y, op = page.z;
    const int i = (y+box.y)*w + x+box.x;
    const uint clock = page.w;
    if (op == 0) {
        vstore3(convert_ushort3(ground(i, rgb, decode)), i, linear);
        deadline[i] = 0;
        return;
    }
    const uint old = max(deadline[i], clock)-clock;
    if (op == 1) {
        deadline[i] = clock + min(255u, old+(uint)args.x);
        return;
    }
    if (op == 3) {
        if (i == 0) data[w*h] = 0xa5c0ffeeu;
        // Planar RGB bytes then wetness, with no host-side channel shuffle.
        global uchar *out = (global uchar *)data;
        if (x < args.x || x >= w-args.x || y < args.y || y >= h-args.y) {
            vstore3((uchar3)(255), i, out);
            out[3*w*h+i] = 0;
            return;
        }
        ushort3 c = vload3(i, linear);
        vstore3((uchar3)(encode[c.x], encode[c.y], encode[c.z]), i, out);
        out[3*w*h+i] = (uchar)old;
        return;
    }

    const uint m = data[y*box.z+x];
    if (!m) return;
    const int fluid = args.w;
    double exposure = (double)m * depth;
    if (fluid > 0) {
        const ushort2 g = gain[absorb[i]];
        const uint uptake = fluid == 222 ? g.y : g.x;
        exposure *= uptake * (4096u-old*8u);
        exposure *= 0x1.0p-24;
        const uint added = (min(m, 5u*65536u)*(uint)fluid+32768u)>>16;
        deadline[i] = clock + min(255u, old+added);
    }
    // Saturate at the first fully opaque table tail, before converting to uint.
    const uint keep = trans[convert_uint_rtz(fmin(exposure+.5, 786432.))];
    uint3 target = convert_uint3(args.xyz);
    if (fluid < 0) {
        target = ground(i, rgb, decode);
        deadline[i] = clock + (old*keep+32767u)/65535u;
    }
    const uint3 base = convert_uint3(vload3(i, linear));
    // Complementary weights bound the numerator by 65535^2 + 32767.
    const uint3 mixed = (base*keep + target*(65535u-keep) + 32767u)/65535u;
    vstore3(convert_ushort3(mixed), i, linear);
}
