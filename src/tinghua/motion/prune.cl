// Each work item evaluates one proposed exposure of one tracked point.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
double slope(double a,double b,double x,double y){
    double u=2*y+x,v=2*x+y;
    return a*b>0 ? (u+v)*a*b/(u*b+v*a) : 0.;
}
double end_slope(double a,double b,double x,double y){
    double s=((2*x+y)*a-x*b)/(x+y);
    return s*a<=0 ? 0. : copysign(fmin(fabs(s),3*fabs(a)),s);
}
__kernel void paint(__global double *out,__global const double *xy,
    __global const double *time,__global const int4 *windows,
    __global const int *ticks,int4 dims){
    int j=get_global_id(0), n=2*dims.y;
    int4 w=windows[j];
    double x=time[w.y]-time[w.x], h=time[w.z]-time[w.y], y=time[w.w]-time[w.z];
    double f=ticks[j]/h, v=1-f;
    double u=f*f*(3-2*f)+f*v*(v-f);
    for(int i=2*get_global_id(1); i<2*get_global_id(1)+2; ++i){
        double p=xy[w.y*n+i], q=xy[w.z*n+i], b=(q-p)/h;
        double a=x>0 ? (p-xy[w.x*n+i])/x : b;
        double c=y>0 ? (xy[w.w*n+i]-q)/y : b;
        double m=x>0 ? slope(a,b,x,h) : end_slope(b,c,h,y);
        double l=y>0 ? slope(b,c,h,y) : end_slope(b,a,h,x);
        out[j*n+i]=f==0 ? p : f==1 ? q :
            p+u*u*(3-2*u)*(q-p)+h*u*(1-u)*((1-u)*m-u*l);
    }
}
