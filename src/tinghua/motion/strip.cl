// The four corner determinants of X(s,v) = p + s*d + v*(r + s*dr).
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
double cross2(double2 a,double2 b) { return a.x*b.y-a.y*b.x; }
double2 normal_at(__global const double2 *p,int i,int a,int b) {
    double2 t=(double2)(0);
    if(i>a) t+=normalize(p[i]-p[i-1]);
    if(i<b-1) t+=normalize(p[i+1]-p[i]);
    t=normalize(t);
    return (double2)(-t.y,t.x);
}
__kernel void paint(__global double4 *out, __global const double2 *p,
    __global const double *w, __global const int *cut, int4 dims) {
    int s=get_global_id(0), t=get_global_id(1), base=t*dims.z;
    int a=base+cut[s], b=base+cut[s+1];
    double2 n=normal_at(p,a,a,b);
    for(int i=a;i<b-1;i++){
        double2 m=normal_at(p,i+1,a,b), d=p[i+1]-p[i];
        double c=fabs(cross2(n,m)), left=cross2(d,n), right=cross2(d,m);
        double jac=fmin(w[i]*(left-w[i+1]*c),w[i+1]*(right-w[i]*c));
        double cap0=c==0?w[i]:fmin(w[i],0.98*right/c);
        double cap1=c==0?w[i+1]:fmin(w[i+1],0.98*left/c);
        out[i]=(double4)(jac,cap0,cap1,fmin(left,right));
        n=m;
    }
}
