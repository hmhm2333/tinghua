#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// J(t) = (column tangent x row tangent) dot layer separation.
// Its cubic Bernstein coefficients enclose all values along a linear step.
inline double triple(double3 x, double3 y, double3 d) {
    return dot(cross(x,y),d);
}
inline double mixed(double3 x, double3 y, double3 d,
                    double3 u, double3 v, double3 e) {
    return (triple(u,y,d)+triple(x,v,d)+triple(x,y,e))/3.;
}
__kernel void paint(__global double2 *out, __global const double *p,
                    __global const int *cfg, int4 dims) {
    int i=get_global_id(0), t=get_global_id(1), c=dims.z, cols=dims.w;
    int nodes=cfg[0], sign=cfg[1], layer=i/(dims.x/2), corner=i%4;
    int cell=(i%(dims.x/2))/4;
    int tl=(cell/cols)*c+cell%cols, tr=(cell/cols)*c+(cell%cols+1)%c;
    int left=tl+(corner/2)*c, right=tr+(corner/2)*c;
    int top=(corner&1)?tr:tl, a=top+(corner/2)*c;
    int k=t*2*nodes, l=k+layer*nodes;
    int stride=(t+1<dims.y)?2*nodes:0;
    double3 x=vload3(l+right,p)-vload3(l+left,p);
    double3 y=vload3(l+top+c,p)-vload3(l+top,p);
    double3 d=vload3(k+a+nodes,p)-vload3(k+a,p);
    l+=stride;k+=stride;
    double3 u=vload3(l+right,p)-vload3(l+left,p);
    double3 v=vload3(l+top+c,p)-vload3(l+top,p);
    double3 e=vload3(k+a+nodes,p)-vload3(k+a,p);
    double start=sign*triple(x,y,d);
    double low=fmin(start,sign*triple(u,v,e));
    low=fmin(low,sign*mixed(x,y,d,u,v,e));
    low=fmin(low,sign*mixed(u,v,e,x,y,d));
    out[t*dims.x+i]=(double2)(start,low);
}
