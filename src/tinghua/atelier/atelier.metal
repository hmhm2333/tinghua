#include <metal_stdlib>
using namespace metal;

// The deposit is fixed-point. Round each contribution before adding it.
inline uint th_uint_rte(float x) { return uint(rint(x)); }
inline int th_int_rtp(float x) { return int(ceil(x)); }
inline void th_add(device atomic_uint *p, uint amount) {
    atomic_fetch_add_explicit(p, amount, memory_order_relaxed);
}

inline float th_hypot(float x, float y) { return length(float2(x, y)); }
inline float th_pown(float x, int n) { return pow(x, float(n)); }
inline uchar3 th_rgb8(float3 x) {
    return uchar3(rint(clamp(x, float3(0.f), float3(255.f))));
}

// Wet oil uses linear RGB floats and both wet media export RGB bytes.
// Each pixel occupies exactly three scalars, without vector alignment padding.
inline float3 th_load3(int i, device const float *p) {
    return float3(p[3*i], p[3*i+1], p[3*i+2]);
}

template<typename V, typename T>
inline void th_store3(V rgb, int i, device T *p) {
    p[3*i] = rgb.x;
    p[3*i+1] = rgb.y;
    p[3*i+2] = rgb.z;
}
