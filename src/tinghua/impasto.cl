// Oil recipe 2. Integer arithmetic uses floor division on both backends.
int down(int n, int d) {
    return n / d - (n % d < 0);
}

int knot(int n) {
    int x = n*157 + 17;
    return ((x*x % 65521)*113 % 509) - 254;
}

int grain(int u) {
    int i = u / 256, t = u % 256;
    return (knot(i)*(256-t) + knot(i+1)*t + 65536) / 256 - 256;
}

int4 scrape(int4 old, int4 field, global const int *k, int i) {
    int pen=k[0], width=k[1], detail=k[2], pickup=k[3];
    int p=field.y, t=field.z, x=field.w;
    int alpha = field.x*k[7]/1024;
    if (pen==3) return (int4)(old.w*alpha/1024,alpha,0,0);
    int profile=1024;
    if (pen) {
        int u = (x+1024)*width/1024;
        int wander = grain(t*3+u/7);
        int wide = grain(u/5+t/6);
        int fine = grain(u+down(wide,3)+down(wander,4)+160+t/5);
        int relief = down(wide*3,4) + down(fine*detail,1024);
        if (pen==1) {
            int rim = max(0,520-4*(int)abs((int)abs(x)-880));
            profile = 905+rim+relief;
        } else {
            profile = max(0,775+relief*(pen==4 ? 3 : 2));
        }
    }
    if(k[11]) {
        int tooth = down(k[13+i]*1024,1024+old.w);
        int along = t*k[12]/1024;
        int u=(x+1024)*min(7168,width+1024)/1024 + 512 + p/3;
        u += down(grain(along+u/8),2);
        int bundle = grain(u/4+along/9);
        int groove = grain(u+along/6+down(bundle,2));
        profile = clamp(1000+down(profile-1024,3)+bundle+groove+down(x,6)+down(tooth,16),80,2048);
        alpha = alpha*clamp(964+p/6+down(tooth,14)+down(groove,3),0,1024)/1024;
        pickup = pickup*2/5;
    }
    int face = pen==1 ? clamp(1810-profile,300,1024) : min(1024,profile);
    int press = pickup*p/1024*face/1024;
    int removed = old.w*(alpha*press/1024)/1024;
    int fresh = (k[4]*(1024-t)+k[5]*t)/1024;
    fresh = fresh*k[6]/1024*profile/1024*(560+p*464/1024)/1024;
    return (int4)(removed,alpha,fresh,min(1024,profile));
}

int4 deposit(int4 old, int4 cut, int4 carried, global const int *k, int i) {
    int alpha=cut.y, fresh=cut.z;
    int h = old.w-cut.x;
    int3 pigment = vload3(0,k+8);
    if (k[0]==3 && k[11]) pigment=vload3(i,k+13);
    if (k[0]==3) return (int4)((old.xyz*(1024-alpha)+pigment*alpha)/1024,h);
    int stain=carried.w*cut.w/1024;
    int film=fresh+stain;
    int3 tint=(fresh*pigment+stain*carried.xyz)/max(1,film);
    int cover=alpha*min(1024,film*8192/(7*film+170))/1024;
    int3 rgb=(old.xyz*(1024-cover)+tint*cover)/1024;
    return (int4)(rgb,min(65535,h+alpha*film/1024));
}

kernel void paint(global int4 *out, global const int4 *src, global const int4 *field,
                  global const int *k, int4 dims) {
    int x=get_global_id(0), y=get_global_id(1), w=dims.x, h=dims.y;
    int i=y*w+x;
    if (dims.z==0) {
        out[i]=scrape(src[i],field[i],k,i);
    } else if (dims.z==1) {
        out[i]=deposit(src[i],out[i],field[i],k,i);
    } else {
        int r=k[0], scale=dims.w;
        #define Z(dx,dy) src[clamp(y+(dy),0,h-1)*w+clamp(x+(dx),0,w-1)].w
        #define H(dx,dy) (k[1] ? (4*Z(dx,dy)+Z(dx-1,dy)+Z(dx+1,dy)+Z(dx,dy-1)+Z(dx,dy+1))/8 : Z(dx,dy))
        int d1=H(1,0)-H(-1,0)+H(0,1)-H(0,-1);
        d1=down(d1+H(1,1)-H(-1,-1),2);
        int d2=H(r,0)-H(-r,0)+H(0,r)-H(0,-r);
        int slope=down((d1+down(d2,r))*scale,512);
        int shade=clamp(down(H(-r,-r)-H(0,0)-r*98304/scale,4),0,220);
        int gain=1024+down(680*slope,640+(int)abs(slope))-shade;
        int shine=max(0,620-(int)abs(slope-700))*min(1300,H(0,0))/(k[1]?270:128);
        int3 rgb=clamp(src[i].xyz*gain/1024+shine,0,65535);
        global const uchar *encode=(global const uchar *)field;
        ((global uchar4 *)out)[i]=(uchar4)(encode[rgb.x],encode[rgb.y],encode[rgb.z],255);
    }
}
