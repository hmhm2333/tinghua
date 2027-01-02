// Per-stroke time and shape. Never integrate across a stroke boundary.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
double4 cubic(double4 a, double4 b, double4 da, double4 db, double u, double h) {
    double v=1-u;
    return a+u*u*(3-2*u)*(b-a)+h*u*v*(v*da-u*db);
}
__kernel void paint(__global double4 *out, __global const double4 *data,
    __global const double4 *slope, __global const int *cut,
    __global const int *interval, __global const double4 *clock,
    __global const double *strength, int4 dims) {
    int s=get_global_id(0), t=get_global_id(1), n=dims.z;
    int a=cut[s], b=cut[s+1], k=interval[t]*2*n;
    double4 c=clock[t*dims.x+s];
    double f=c.x, v=1-f;
    double u=f*f*(3-2*f)+f*v*(v*c.z-f*c.w);
    double2 acc=(double2)(0), shift=(double2)(0), first=(double2)(0);
    for(int i=a;i<b;i++) {
        int j=k+i;
        double4 p=cubic(data[j],data[j+2*n],slope[j],slope[j+2*n],u,c.y);
        if(i==a) first=p.xy;
        else {
            j+=n;
            double4 e=cubic(data[j],data[j+2*n],slope[j],slope[j+2*n],u,c.y);
            acc+=e.x*(double2)(cos(e.y),sin(e.y));
        }
        shift+=p.xy-first-acc;
        out[t*n+i]=(double4)(mix(p.xy,first+acc,strength[s]),p.z,0.);
    }
    double2 delta=strength[s]*shift/(b-a);
    for(int i=a;i<b;i++) out[t*n+i].xy+=delta;
}
