#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

// Decompose d = 2^exponent * m, 1 <= m < 2. The log argument is clamped
// above the subnormal range. The reciprocal represented in the table is the
// reference; fma forms the very small residual without intermediate rounding.
inline double radial_log(double d, __global const double2 *restrict table) {
#if BITS == 0
    return log(d);
#else
    ulong word=as_ulong(d);
    int e=(int)(word>>52)-1023;
    uint j=((uint)(word>>(52-BITS)))&((1U<<BITS)-1);
    double m=as_double((word&0xfffffffffffffUL)|0x3ff0000000000000UL);
    double2 t=table[j];
    double r=fma(m,t.x,-1.0);
#if BITS >= 12
    double p=1.0/3.0;
#elif BITS >= 10
    double p=-.25;
#elif BITS >= 8
    double p=fma(.2,r,-.25);
#elif BITS >= 7
    double p=fma(fma(-1.0/6.0,r,.2),r,-.25);
#else
    double p=fma(fma(fma(1.0/7.0,r,-1.0/6.0),r,.2),r,-.25);
#endif
#if BITS < 12
    p=fma(p,r,1.0/3.0);
#endif
    p=fma(p,r,-.5);
    p=fma(p,r,1.0);
    double q=fma((double)e,0x1.62e42fefa39efp-1,t.y);
    return fma(p,r,q);
#endif
}

__kernel void transport(
    __global const double2 *restrict xy,
    __global const int *restrict slot,
    __global const double4 *restrict nodes,
    __global const double4 *restrict params,
    __global double2 *restrict output,
    __global const double2 *restrict table,
    int count, int total, int frames) {
    int i=get_global_id(0);
    if(i>=total) return;
#if SPANS
    int lo=0,hi=frames;
    while(lo+1<hi) {
        int m=(hi+lo)>>1;
        if(slot[m]<=i)lo=m;else hi=m;
    }
    int f=lo;
#else
    int f=slot[i];
#endif
    double4 cs=params[2*f],rs=params[2*f+1];
    double s=rs.z;
    double2 z=(xy[i]-cs.xy)/s;
    __global const double4 *restrict p=nodes+f*(count+3);
    double2 sum=(double2)(0.0,0.0);
#pragma unroll UNROLL
    for(int j=0;j<count;j++){
        double4 row=p[j];
        double2 v=z-row.xy;
        double d=fma(v.x,v.x,v.y*v.y);
        double k=(.5*d)*radial_log(fmax(1.e-28,d),table);
        sum=fma((double2)k,row.zw,sum);
    }
    double2 lin=p[count].zw+p[count+1].zw*z.x+p[count+2].zw*z.y;
    double2 spin=(double2)(rs.x*z.x-rs.y*z.y,rs.x*z.y+rs.y*z.x);
    output[i]=cs.xy+s*(cs.zw+spin+(lin+sum));
}
