// Recipe 2. One work item owns a pixel through an ordered stack of marks.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

inline double exposure(double x, double y, global const double *q) {
    double dx=q[4], dy=q[5], len=sqrt(dx*dx+dy*dy);
    if (len==0.) return 0.;
    double along=(x*dx+y*dy)/len, cross=(y*dx-x*dy)/len;
    double t=clamp(along/len,0.,1.), r=q[2]+t*q[6], p=q[3]+t*q[7];
    double reach=sqrt(r*r+.25);
    double chord=sqrt(fmax(0.,reach*reach-cross*cross));
    double lo=fmax(-along,-chord), hi=fmin(len-along,chord);
    double mean=(chord*chord-(hi*hi+hi*lo+lo*lo)/3.)/(reach*reach);
    return 1.5*fmax(0.,hi-lo)*mean*p*p*r/(reach*reach);
}

inline float4 stroke(float4 acc, float tooth, int i, int j,
                     global const double *data, global const double *record) {
    int kind=(int)record[2];
    double best=-.5, dose=0.;
    float3 hit=(float3)(0.f);
    for (int n=(int)record[0]; n<(int)record[1]; ++n) {
        global const double *q=data+13*n;
        double x=i+.5-q[0], y=j+.5-q[1], dx=q[4], dy=q[5], ar=q[2], dr=q[6];
        double pad=fmax(ar,ar+dr)+1.;
        if (x<fmin(0.,dx)-pad || x>fmax(0.,dx)+pad ||
            y<fmin(0.,dy)-pad || y>fmax(0.,dy)+pad) continue;
        if (kind==4) {
            dose+=exposure(x,y,q);
            continue;
        }
        double c=q[10], s=q[11], ratio=q[12];
        double u=x*c+y*s, v=(y*c-x*s)*ratio;
        double a=dx*c+dy*s, b=(dy*c-dx*s)*ratio;
        double k=a*a+b*b-dr*dr;
        double t=k>0 ? clamp((u*a+v*b+ar*dr)/k,0.,1.) : (dr>0 ? 1. : 0.);
        double r=ar+t*dr, du=u-a*t, dv=v-b*t;
        if (kind==2 || kind==3) {
            double falloff=fmax(0.,1.-(du*du+dv*dv)/((r+.5)*(r+.5)));
            float weight=(float)(falloff*falloff*r/(r+.5));
            if (weight>hit.x) hit=(float3)(weight,(float)(q[3]+t*q[7]),0.f);
            continue;
        }
        double d=sqrt(du*du+dv*dv), depth=r-d;
        if (depth<=best) continue;
        best=depth;
        double f=dv/fmax(d,.001);
        double norm=sqrt(1.+(ratio*ratio-1.)*(f*f));
        double edge=clamp(depth/norm+.5,0.,1.)-fmax(.5-(r+d)/norm,0.);
        double across=(a*v-b*u)/(fmax(sqrt(a*a+b*b),1.e-10)*fmax(r,1.e-10));
        hit=convert_float3((double3)(edge,q[3]+t*q[7],across));
    }
    if (kind==4) return acc*(float)exp(-record[3]*dose);
    if (hit.x<=0.f) return acc;
    double p=hit.y, edge=fmin(1.,fabs((double)hit.z)), load, texture;
    if (kind==1) {
        load=.94*p;
        texture=3.4;
    } else if (kind==2 || kind==3) {
        load=(kind==2 ? 1.79 : 2.73)*p*p;
        texture=1.25-fmin(1.,load);
    } else {
        load=1.94*p*p*p*(1.-.32*edge*edge);
        texture=(1.25-p)*1.62;
    }
    double grip=fmax(0.,1.+texture*tooth);
    float mass=(float)(record[3]*hit.x*load*grip/(1.+.18*acc.x));
    float3 color=convert_float3(vload3(0,record+4));
    color+=fmax(0.f,18.f-fmax(color.x,fmax(color.y,color.z)));
    return acc+mass*(float4)(1.f,color);
}

kernel void paint(global float4 *out, global const float *field,
                  global const uchar *geometry, global const uchar *params,
                  global const int *offsets, global const int *ids, int4 box) {
    int i=get_global_id(0), j=get_global_id(1), pos=j*box.x+i;
    if (box.w==1) {
        global const float4 *src=(global const float4 *)geometry;
        global const float *travel=(global const float *)params;
        float4 acc=src[pos];
        int step=box.z;
        int4 dx=(int4)(step,-step,0,0), dy=(int4)(0,0,step,-step);
        for (int a=0; a<4; ++a) {
            int x=i+dx[a], y=j+dy[a];
            if (x<0 || y<0 || x>=box.x || y>=box.y) continue;
            int b=y*box.x+x;
            float rate=.125f*fmin(field[pos],field[b]);
            float bias=.5f*sign(travel[b]-travel[pos]);
            acc+=rate*((1.f-bias)*src[b]-(1.f+bias)*src[pos]);
        }
        out[pos]=acc;
        return;
    }
    int tile=(j/box.z)*((box.x+box.z-1)/box.z)+i/box.z;
    float4 acc=out[pos];
    for (int n=offsets[tile]; n<offsets[tile+1]; ++n)
        acc=stroke(acc,field[pos],i,j,(global const double *)geometry,
                   (global const double *)params+7*ids[n]);
    out[pos]=acc;
}
