// Each work row owns one interval of travel. Atomic Q16 addition retains
// multiple visits without making the summation order part of the result.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

double random_value(uint a) {
    a=(a^(a>>16))*0x7feb352du;
    a=(a^(a>>15))*0x846ca68bu;
    return (double)((a^(a>>16))>>8)/16777216.-.5;
}

double lerp(double a, double b, double u) { return a+u*(b-a); }

double lobe(double x, double y, uint key) {
    double a=floor(x), b=floor(y);
    uint i=as_uint((int)a)+as_uint((int)b)*23417u+key;
    double u=x-a, v=y-b;
    u=u*u*(3.-2.*u);
    v=v*v*(3.-2.*v);
    return lerp(lerp(random_value(i),random_value(i+1),u),
                lerp(random_value(i+23417),random_value(i+23418),u),v);
}

double ramp(double lo, double hi, double x) {
    double u=clamp((x-lo)/(hi-lo),0.,1.);
    return u*u*(3.-2.*u);
}

double parting(double t, double v, double width, double h, double grain, double rock) {
    double spread=t<.21 ? lerp(.21,.85,t/.21) :
                  t<.54 ? lerp(.85,.62,(t-.21)/.33) :
                  t<.80 ? lerp(.62,1.,(t-.54)/.26) :
                          lerp(1.,.13,(t-.80)/.20);
    double z=v/(1.01*width+1.8)+.085*rock;
    double gap=fmin(fabs(z-.46+.23*t)-.11*spread+.18*grain,
                    fabs(z+.53-.11*t)-.16*spread-.19*rock-.08*grain);
    gap=fmin(gap,fabs(z+.12-.19*t)-.042*spread+.074*t+.13*grain);
    return clamp(.54+10.*gap+.22*h,.025,1.32);
}

kernel void paint(global uint *out, global const short *relief,
                  global const double *segments, global const double *args,
                  global const double *force, global const double *taps,
                  global double *scratch, int4 box) {
    if(box.z!=0) {
        int x=get_global_id(0), y=get_global_id(1);
        int width=get_global_size(0), height=get_global_size(1);
        int at=y*width+x, radius=box.w;
        double sum=0.;
        if(box.z==1) {
            for(int i=max(-radius,-x);i<=min(radius,width-1-x);++i)
                sum+=(double)out[at+i]*taps[i+radius];
            scratch[at]=sum;
        } else {
            for(int i=max(-radius,-y);i<=min(radius,height-1-y);++i)
                sum+=scratch[at+i*width]*taps[i+radius];
            double gain=clamp(1.+.28*(relief[at]/1024.),.12,1.6);
            out[at]=convert_uint_rte((.31*(double)out[at]+.69*sum)*gain);
        }
        return;
    }
    global const double *seg=segments+15*get_global_id(1);
    const double lean=(1.22-.8)/(1.22+.8), skew=.16+.13*lean;
    double nx=seg[2], ny=seg[3], len=seg[4], depth=seg[5], arc=seg[6];
    int left=(int)seg[11], top=(int)seg[12];
    int w=(int)seg[13]-left, count=w*((int)seg[14]-top);
    for(int k=get_global_id(0);k<count;k+=get_global_size(0)) {
        int ix=left+k%w, iy=top+k/w;
        double x=(ix+.5-args[0])*args[2], y=(iy+.5-args[1])*args[2];
        double v=(x-seg[0])*ny-(y-seg[1])*nx;
        double u=(x-seg[0])*nx+(y-seg[1])*ny-skew*v;
        if(fabs(u)>=depth+.5*len) continue;
        double f=clamp(.5+u/len,0.,1.);
        double width=seg[7]+f*seg[8];
        double unit=args[2], aa=clamp(2.-width/unit,0.,1.);
        double low=fmax(v-.5*unit,-1.22*width), high=fmin(v+.5*unit,.8*width);
        double cover=1.+aa*(fmax(0.,high-low)/unit-1.);
        double across=v+aa*(.5*(low+high)-v);
        double z=across/((across>0. ? .8 : 1.22)*width);
        if(fabs(z)>1.19 || cover<=0.) continue;
        double p=seg[9]+f*seg[10], t=(arc+f*len)/args[3];
        double s=1.+arc+u+.5*len;
        double pad=ramp(-depth,depth,u+.5*len)-ramp(-depth,depth,u-.5*len);
        x-=.5;
        y-=.5;
        int at=(iy-box.y)*(int)args[7]+ix-box.x;
        double h=relief[at]/1024.;
        double grain=lobe(s*.061,v*.037,7821)+.55*lobe(s*.325,v*.158,12155);
        double rock=lobe(v*.094,s*.016,53391)+.54*lobe(v*.34,s*.045,77191);
        double chip=lobe(.39*x+.06*y,.45*y-.09*x,2381)+.65*lobe(.116*x,.13*y,94013);
        double face=z*lean;
        double rim=1.-fabs(z)+.113*grain+.037*chip+.025*h;
        double edge=ramp(-.016,clamp(.19-.47*face,.038,.61),rim);
        double lip=1.+.64*ramp(.09,.42,face)*ramp(.71,.94,fabs(z));
        double compression=p*(1.+.84*face-.095*z*z);
        double valley=.265*h+.49*chip+.32*rock+.105*grain;
        double skips=ramp(-.26,.21,compression-.34+valley);
        double dust=clamp(1.+.42*valley+.38*rock,.13,1.64);
        double mass=force[convert_int_rte(p*4096.)]*pad*edge*lip;
        mass*=clamp(1.+1.42*face,.115,1.8)*dust*(.028+.972*skips);
        mass*=lerp(args[4],args[5],t)*cover;
        if(args[6]!=0.) mass*=parting(t,v,width,h,grain,rock);
        atomic_add(out+at,convert_uint_rte(mass*65536.));
    }
}
