// Woven silk recipe 3. uint4 = packed dye density, drying deadline,
// sealed region, display. p.s7..sc hold two dry dyes, sd ratio, se region.
inline int mul255(int a, int b) { return (a*b+127)/255; }

kernel void paint(global uint4 *state, global const uchar2 *thread,
                  global const uchar *light, global const ushort4 *src,
                  global ushort4 *dst, int4 box, int16 p) {
    const int x=get_global_id(0), y=get_global_id(1);
    const int w=box.z, h=box.w, j=y*w+x;
    const int i=(y+box.y)*p.s1+x+box.x;
    const int op=p.s0, clock=p.s2, pen=p.s3;
    const uint4 st=state[i];
    const int old=max((int)st.y-clock,0);
    const int g=thread[i].x, sizing=thread[i].y;
    if (op==0) {
        state[i].y=clock+min(255,old+p.s3);
        if (p.s4) state[i].z=p.s4;
        return;
    }
    if (op==4) {
        if (x<p.s3 || x>=w-p.s3 || y<p.s4 || y>=h-p.s4) {
            state[i]=(uint4)(0,0,0,0xa5ffffffU);
            return;
        }
        uint rgb=0xa5000000U;
        for (int k=0;k<3;k++) {
            int tint=(k==0 ? 246 : k==1 ? 238 : 219)+g/16-8;
            int value=light[(st.x>>(10*k))&1023];
            rgb|=(uint)mul255(value,tint)<<(8*k);
        }
        state[i]=(uint4)(st.x,old,st.z,rgb);
        return;
    }
    if (st.z!=(uint)p.se) {
        if (op==1 || op==2) dst[j]=(ushort4)(0);
        return;
    }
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
    int4 q=convert_int4(src[j]);
    if (op==1) {
        int alpha=mul255(q.x,p.s6);
        if (pen==5) {
            dst[j]=(ushort4)(alpha,0,0,0);
            return;
        }
        int load=p.s4-mul255(p.s4-p.s5,q.z);
        int mass=mul255(alpha,mul255(load,176+q.y*79/255));
        if (pen==1) {
            mass=mul255(mass,233-q.z/3);
        } else if (pen==2) {
            mass=mul255(mass,125+q.w/32);
        } else if (pen==3 || pen==4) {
            int width=pen==3 ? 154 : 336;
            int ridges=(int)abs(2*((q.w+q.z/4+sizing/5)%width)-width)*255/width;
            mass=mul255(mass,clamp(2*ridges+g-210,0,255));
        }
        int fraction=min(248,(pen==1 ? 80 : 7)+old*3/4);
        int mobile=mul255(mass,fraction);
        dst[j]=(ushort4)(mass-mobile,mobile*8,mul255(mass,pen==1 ? 100 : 18)*8,0);
        return;
    }
    int alpha=pen==5 ? q.x : min(255,mul255(q.x+(q.y+4)/8,221+sizing/4));
    int water=pen==5 ? mul255(old,255-alpha) : min(255,old+(q.z+4)/8);
    int scatter=pen==5 ? alpha : mul255(alpha,64+3*alpha/4);
    uint packed=0;
    for (int k=0;k<3;k++) {
        int dye=pen==5 ? 0 : (p[7+k]*(4096-p.sd)+p[10+k]*p.sd+2048)/4096;
        int prev=(st.x>>(10*k))&1023;
        int density=min(1023,(prev*(255-scatter)+dye*alpha+127)/255);
        packed|=(uint)density<<(10*k);
    }
    state[i]=(uint4)(packed,clock+water,st.z,0);
}
