// Independent child strokes at one dependency level. Parent geometry is read-only.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void paint(__global double2 *out, __global const double2 *p,
    __global const int4 *ref, __global const double4 *params, int4 dims) {
    int index=get_global_id(1)*dims.x+get_global_id(0);
    int4 r=ref[index];
    if(r.x<0) return;
    double4 a=params[index];
    double2 delta=mix(p[r.z],p[r.z+1],a.x)+a.yz-p[r.x];
    double d=0;
    for(int i=r.x;i!=r.y;i+=r.w) {
        if(i!=r.x) d+=distance(p[i],p[i-r.w]);
        double u=fmin(1.,d/a.w);
        out[i]=p[i]+(1.-u*u*(3.-2.*u))*delta;
    }
}
