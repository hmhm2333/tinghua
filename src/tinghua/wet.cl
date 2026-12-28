// Xuan recipe 2. Each dispatch only writes its own pixel. The command
// queue orders water, deposition, ping-pong wicking, absorption and display.
inline int mul255(int a, int b) { return (a*b+127)/255; }

kernel void paint(global uint2 *state, global const uchar2 *grain,
                  global const uchar *light, global const ushort4 *src,
                  global ushort4 *dst, int4 box, int16 p) {
    const int x=get_global_id(0), y=get_global_id(1);
    const int w=box.z, h=box.w, j=y*w+x;
    const int i=(y+box.y)*p.s1+x+box.x;
    const int op=p.s0, clock=p.s2, pen=p.s3;
    if (op==2) {
        int step=p.s3;
        int2 sum=(int2)(0);
        for (int a=-1;a<=1;a++) {
            int row=y+a*step;
            if (row<0 || row>=h) continue;
            for (int b=-1;b<=1;b++) {
                int col=x+b*step;
                if (col<0 || col>=w) continue;
                sum+=convert_int2(src[row*w+col].yz)*((a==0?2:1)*(b==0?2:1));
            }
        }
        dst[j]=(ushort4)(src[j].x,convert_ushort2((sum+8)/16),0);
        return;
    }
    const uint2 st=state[i];
    const int old=max((int)st.y-clock,0);
    const int g=grain[i].x;
    if (op==0) {
        state[i].y=clock+min(255,old+p.s3);
        return;
    }
    if (op==1) {
        int4 q=convert_int4(src[j]);
        int alpha=mul255(q.x,p.s6);
        if (pen==5) {
            dst[j]=(ushort4)(alpha,0,0,0);
            return;
        }
        int load=p.s4-mul255(p.s4-p.s5,q.z);
        int ink=mul255(load,184+q.y/4);
        int fluid=mul255(load,load);
        int mobility=62;
        if (pen==1) {
            ink=mul255(ink,178+g/3);
            mobility=222;
            fluid=min(4*load,200+load/5);
        } else if (pen==2) {
            ink=mul255(ink,122+q.w/16);
            mobility=66;
        } else if (pen==3 || pen==4) {
            int period=pen==3 ? 166 : 384;
            int band=(q.w+q.z/3+g/4)%period;
            int ridges=(int)abs(2*band-period)*255/period;
            ink=mul255(ink,clamp(2*ridges+g-238,0,255));
            mobility=pen==3 ? 9 : 24;
        } else {
            int band=(q.w+q.z/3+g/6)%180;
            int ridges=(int)abs(2*band-180)*255/180;
            int loss=mul255(clamp(320-2*q.y,0,255),clamp(290-g/2-2*ridges,0,255));
            ink=mul255(ink,255-loss);
        }
        ink=min(255,mul255(ink,212+g/3));
        int mass=mul255(alpha,255-mul255(255-ink,255-ink));
        int mobile=mul255(mass,min(254,mul255(fluid,mobility)+mul255(old,196)));
        dst[j]=(ushort4)(mass-mobile,mobile*8,mul255(alpha,mul255(fluid,mobility))*8,0);
        return;
    }
    if (op==3) {
        int4 q=convert_int4(src[j]);
        int gain=pen==1 ? clamp(2*g+(int)grain[i].y-114,32,490) : 183+g*9/16;
        int alpha=min(255,q.x+mul255((q.y+4)/8,gain));
        int water=pen==5 ? mul255(old,255-alpha) : min(255,old+(q.z+4)/8);
        uint packed=0;
        for (int k=0;k<3;k++) {
            int prev=(st.x>>(10*k))&1023;
            int mixed=(prev*(255-alpha)+p[7+k]*alpha+127)/255;
            packed|=(uint)mixed<<(10*k);
        }
        state[i]=(uint2)(packed,clock+water);
        return;
    }
    if (x<p.s3 || x>=w-p.s3 || y<p.s4 || y>=h-p.s4) {
        state[i]=(uint2)(0xa5ffffffU,0);
        return;
    }
    uint rgb=0xa5000000U;
    for (int k=0;k<3;k++) {
        int tint=(k==0 ? 249 : k==1 ? 247 : 240)+g/32-4;
        int value=light[(st.x>>(10*k))&1023];
        rgb|=(uint)mul255(value,tint)<<(8*k);
    }
    state[i]=(uint2)(rgb,old);
}
