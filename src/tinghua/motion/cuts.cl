#pragma OPENCL EXTENSION cl_khr_fp64 : enable
double det2(double2 a, double2 b) { return a.x*b.y-a.y*b.x; }
__kernel void paint(__global double *out, __global const double4 *path,
                    __global const double4 *ring, int4 size) {
    int i=get_global_id(0), j=get_global_id(1);
    double2 p=path[i].xy, u=path[i].zw-p, q=ring[j].xy, v=ring[j].zw-q;
    double den=det2(u,v), t=det2(q-p,v)/den, s=det2(q-p,u)/den;
    out[i*size.y+j]=(den!=0 && t>0 && t<1 && s>=0 && s<=1) ? t : -1;
}
