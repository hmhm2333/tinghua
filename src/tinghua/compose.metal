#include <metal_stdlib>
using namespace metal;

// Equal pixel IDs are contiguous and stable. Exactly one lane owns each pixel.
kernel void compose(device ushort *paper [[buffer(0)]],
                    device const uint4 *fragments [[buffer(1)]],
                    constant int &count [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    uint x = fragments[i].x;
    if (i && fragments[i - 1].x == x) return;
    uint pos = 3u * x;
    uint3 value = uint3(paper[pos], paper[pos + 1], paper[pos + 2]);
    do {
        uint4 src = fragments[i++];
        uint opacity = src.w >> 16;
        uint3 color = uint3(src.y, src.z, src.w & 65535u);
        value = (value * (255u - opacity) + color * opacity + 127u) / 255u;
    } while (i < uint(count) && fragments[i].x == x);
    paper[pos] = ushort(value.x);
    paper[pos + 1] = ushort(value.y);
    paper[pos + 2] = ushort(value.z);
}
