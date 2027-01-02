#pragma OPENCL EXTENSION cl_khr_fp64 : enable
// Work item per (ordered stroke, requested time). No cross-stroke prefix sums.
inline double2 rotate2(double2 p,double2 r) {
    return (double2)(p.x*r.x-p.y*r.y,p.x*r.y+p.y*r.x);
}
__kernel void paint(__global double4 *out,__global const int *offsets,
  __global const double4 *readings, __global const double4 *properties,
  __global const double *op, __global const double4 *pose,
  __global const double4 *centers, __global const double *blend, int4 size) {
    const int j=get_global_id(0), f=get_global_id(1);
    const int start=offsets[j], end=offsets[j+1], K=size.z, N=size.w;
    double2 arm=(double2)(0.,0.),sum=(double2)(0.,0.);
    const double4 C=centers[f*size.x+j], R=pose[f];
    const double screen=blend[0],intrinsic=blend[1], bias=blend[2];
    for(int i=start;i<end;i++){
        double2 flat=(double2)(0.,0.),b=(double2)(0.,0.);
        double theta=0.,len=0.,w=0.;
        for(int k=0;k<K;k++){
            const double4 z=readings[k*N+i], v=properties[k*N+i];
            const int ix=6*(f*K+k);
            flat+=z.xy*(double2)(op[ix],op[ix+1]);
            b+=z.zw*op[ix+2];
            len+=v.x*op[ix+3];
            theta+=v.y*op[ix+4];
            w+=v.z*op[ix+5];
        }
        if(i!=start)arm+=len*(double2)(cos(theta),sin(theta));
        sum+=arm;
        const double2 body=C.xy+rotate2(b,R.zw);
        const double2 newp=(1.-intrinsic)*mix(body,flat+R.xy,screen)+intrinsic*arm;
        out[f*N+i]=(double4)(newp,w,0.);
    }
    const double2 anchor=blend[3]>0.?arm:(double2)(0.,0.);
    const double2 offset=intrinsic*mix(C.xy-sum/((double)(end-start)),C.zw-anchor,bias);
    for(int i=start;i<end;i++)out[f*N+i].xy+=offset;
}
