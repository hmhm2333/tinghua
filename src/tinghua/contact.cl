// One pixel per work item. A stroke contributes once, also where it crosses itself.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
kernel void paint(global float4 *out, global const double *data, global const int *count, int4 box) {
    int i=get_global_id(0), j=get_global_id(1);
    double best=-.5;
    float4 result=(float4)(0);
    for(int n=0;n<count[0];n++){
        global const double *q=data+13*n;
        double x=i+box.z+.5-q[0], y=j+box.w+.5-q[1];
        double ar=q[2], dx=q[4], dy=q[5], dr=q[6];
        double pad=fmax(ar,ar+dr)+1.;
        if(x<fmin(0.,dx)-pad||x>fmax(0.,dx)+pad||y<fmin(0.,dy)-pad||y>fmax(0.,dy)+pad) continue;
        double c=q[10],s=q[11],ratio=q[12];
        double u=x*c+y*s, v=(y*c-x*s)*ratio;
        double a=dx*c+dy*s, b=(dy*c-dx*s)*ratio;
        double k=a*a+b*b-dr*dr;
        double t=k>0 ? clamp((u*a+v*b+ar*dr)/k,0.,1.) : (dr>0 ? 1. : 0.);
        double r=ar+t*dr, du=u-a*t, dv=v-b*t;
        double d=sqrt(du*du+dv*dv), depth=r-d;
        if(depth<=best) continue;
        best=depth;
        double f=dv/fmax(d,.001);
        double norm=sqrt(1.+(ratio*ratio-1.)*(f*f));
        double edge=clamp(depth/norm+.5,0.,1.)-fmax(.5-(r+d)/norm,0.);
        double across=(a*v-b*u)/(fmax(sqrt(a*a+b*b),1.e-10)*fmax(r,1.e-10));
        result=convert_float4((double4)(edge, q[3]+t*q[7], q[8]+t*q[9], across));
    }
    out[j*box.x+i]=result;
}
