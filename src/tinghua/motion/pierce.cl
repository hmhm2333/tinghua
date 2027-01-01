#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// One witness per edge. Strict crossings only; use the independent verifier
// for tangencies, coplanar overlaps and swept motion.
__kernel void paint(__global int *out, __global const double *positions,
                    __global const int *edges, __global const int *tri, int4 dims) {
    int i=get_global_id(0), f=get_global_id(1);
    __global const double *p=positions+3*f*dims.z;
    int2 edge=vload2(i,edges);
    double3 a=vload3(edge.x,p), b=vload3(edge.y,p);
    double3 lo=fmin(a,b),hi=fmax(a,b);
    int witness=-1;
    for (int j=0;j<dims.w;j++) {
        int3 ids=vload3(j,tri);
        if(any(ids==edge.x) || any(ids==edge.y))continue;
        double3 q=vload3(ids.x,p), r=vload3(ids.y,p), s=vload3(ids.z,p);
        if(any(fmin(fmin(q,r),s)>hi) || any(fmax(fmax(q,r),s)<lo))continue;
        double3 u=r-q, v=s-q, normal=cross(u,v);
        double h=dot(a-q,normal), k=dot(b-q,normal);
        if(!((h>0. && k<0.) || (h<0. && k>0.)))continue;
        double3 w=(a-q)+(b-a)*(h/(h-k));
        double x=dot(cross(w,v),normal),y=dot(cross(u,w),normal);
        if(x>0. && y>0. && x+y<dot(normal,normal)){
            witness=j;
            break;
        }
    }
    out[f*dims.x+i]=witness;
}
