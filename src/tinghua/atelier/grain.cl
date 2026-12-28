// A dry mark is a sequence of overlapping deposits on a single, fixed sheet.
// The kernel knows pen state and paper, and never sees the image being studied.
uint mix32(uint a) {
    a=(a^(a>>16))*0x7feb352du;
    a=(a^(a>>15))*0x846ca68bu;
    return a^(a>>16);
}
float rnd(uint a) {return convert_float(mix32(a)>>8)*(1.f/16777216.f)-.5f;}
// Value noise at the scale and angle of a paper fibre. The stock is fixed before drawing.
float lobe(float a,float b,uint key){
    float x=floor(a),y=floor(b);
    uint i=as_uint((int)x)+(as_uint((int)y)*23417u)+key;
    float p=a-x,q=b-y;
    p=p*p*(3.f-2.f*p);q=q*q*(3.f-2.f*q);
    return mix(mix(rnd(i),rnd(i+1),p),mix(rnd(i+23417),rnd(i+23418),p),q);
}
kernel void stock(global float *tooth) {
    uint i=get_global_id(0), x=i%W,y=i/W;
    float fiber=rnd(i+1553)*2.57f+rnd(i+23)*1.48f
        +rnd((x+1)/2+(y/2)*W+2219)*1.14f+rnd(x/3+((y+1)/2)*W+19)*.59f
        +rnd((x+y/3)/6+(y/6)*W+347)*.37f;
#if FIBRE
    float s=(float)x,t=(float)y;
    float a=lobe(.19f*s+.027f*t,.057f*s-.71f*t,3113);
    float b=lobe(.294f*s-.248f*t,.323f*s+.381f*t,1117);
    float c=lobe(.074f*s+.144f*t,.224f*s-.119f*t,56541);
    float d=lobe(.067f*s,.071f*t,6785111);
    float haze=.35f*lobe(.013f*s,.014f*t,903111);
    fiber=.32f*fiber+1.93f*a+1.41f*b+1.25f*c+.56f*d+haze;
    if (FIBRE==2)fiber*=.68f;
#endif
    tooth[i]=fiber;
}
kernel void empty(global uint *plane) {plane[get_global_id(0)]=0;}
kernel void deposit(global uint *plane, global const float *tooth, global const float4 *xy,
    global const float4 *tips, global const float4 *strength, int head, int left, int top, int width, int height) {
    // Cooperate on the same deposit. Each pixel is visited by exactly one lane.
    int lane=get_global_id(0)%LANES;
    int at=head+get_global_id(0)/LANES;
    float4 line=xy[at];
    float2 ab=line.zw-line.xy;
    float len=length(ab);
    if (len<.002f) return;
    float4 pq=strength[at];
    float p=(pq.x+pq.y)*.5f;
    // New tools only. Base brush codes and earlier gestures retain their original behavior.
    int tool=(int)pq.z;
// B3 local tool 14. Integrate a short, slanted contact patch in travel
// coordinates. Grain is fixed to the stock; broken edges and dragging of
// powder belong to the moving stick. pq.w stores arc distance + 1.
if (tool==14) {
    float4 corners=tips[at];
    float2 mean=.5f*(corners.xy+corners.zw);
    float halfspan=.5f*(mean.x+mean.y);
    float lean=(mean.x-mean.y)/(mean.x+mean.y);
    float2 d=ab/len;
    float2 n=(float2)(d.y,-d.x);
    float2 center=.5f*(line.xy+line.zw);
    float reach=fmax(mean.x,mean.y)*1.22f+2.f;
    float depth=1.3f+.115f*halfspan+.22f*len;
    float skew=.16f+.13f*lean;
    float2 pad=reach*fabs(n)+(.5f*len+depth+reach*fabs(skew)+2.f)*fabs(d);
    int x0=max(left,(int)floor(center.x-pad.x)), x1=min(left+width-1,(int)ceil(center.x+pad.x));
    int y0=max(top,(int)floor(center.y-pad.y)), y1=min(top+height-1,(int)ceil(center.y+pad.y));
    for(int y=y0;y<=y1;y++) for(int x=x0+lane;x<=x1;x+=LANES){
        float2 q=(float2)(x+.5f,y+.5f)-center;
        float v=dot(q,n), u=dot(q,d)-skew*v;
        if (fabs(u)>depth+.5f*len || fabs(v)>reach) continue;
        float f=clamp(.5f+u/len,0.f,1.f);
        float2 side=mix(corners.xy,corners.zw,f);
        float loadp=mix(pq.x,pq.y,f);
        float t=v/fmax(.32f,(v>0.f?side.y:side.x));
        if(fabs(t)>1.19f) continue;
        float s=pq.w+u+.5f*len;
        // Integral of the longitudinal pressure under a worn flat foot.
        float pad0=smoothstep(-depth,depth,u+.5f*len)-smoothstep(-depth,depth,u-.5f*len);
        float h=tooth[y*W+x];
        float edgegrain=lobe(s*.061f,v*.037f,7821)+.55f*lobe(s*.325f,v*.158f,12155);
        float rock=lobe(v*.094f,s*.016f,53391)+.54f*lobe(v*.34f,s*.045f,77191);
        float chip=lobe(.39f*x+.06f*y,.45f*y-.09f*x,2381)+.65f*lobe(.116f*x,.13f*y,94013);
        float facing=t*lean;
        float rimdist=1.f-fabs(t)+.113f*edgegrain+.037f*chip+.025f*h;
        float edge=smoothstep(-.016f,clamp(.19f-.47f*facing,.038f,.61f),rimdist);
        // The loaded arris leaves a crisp lip; the far face skips.
        float lip=1.f+.64f*smoothstep(.09f,.42f,facing)*smoothstep(.71f,.94f,fabs(t));
        float compression=loadp*(1.f+.84f*facing-.095f*t*t);
        float valley=.265f*h+.49f*chip+.32f*rock+.105f*edgegrain;
        float skips=smoothstep(-.26f,.21f,compression-.34f+valley);
        float dust=clamp(1.f+.42f*valley+.38f*rock,.13f,1.64f);
        float mass=3.52f*native_powr(loadp,1.9f)*pad0*edge*lip*
             clamp(1.f+1.42f*facing,.115f,1.8f)*dust*(.028f+.972f*skips);
        if(mass>.00000762f)
            atomic_add(&plane[(x-left)+(y-top)*width],convert_uint_rte(mass*65536.f));
    }
    return;
}
    int profile=tool==10?1:tool==11?4:tool==12?6:tool==13?9:0;
    int style=tool==10?3:tool==11?2:tool==12?1:tool==13?2:tool;
    float2 ax=ab/len;
    // Radii are independent on each side. Drift of the wrist moves an edge without moving the axis.
    float4 lr=tips[at];
    float2 span=max((float2)(.36f),(lr.xy+lr.zw)*(.406f+.161f*p));
    float r=fmax(span.x,span.y);
    float longitudinal=sqrt(.23f+.33f*len*len+.163f*r*r);
    float2 mid=(line.xy+line.zw)*.5f;
    int extent=convert_int_rtp(2.7f*max(longitudinal,r))+1;
    int x0=max(left,(int)mid.x-extent), y0=max(top,(int)mid.y-extent);
    int x1=min(left+width-1,(int)mid.x+extent), y1=min(top+height-1,(int)mid.y+extent);
    // 8 untinted dry pen with a turned nib and irregular contact
    // 0 hard point, 1 graphite, 2 slanted lead, 3 soft charcoal, 4 pen, 5 kneaded lift, 6 chalk, 7 compressed charcoal
    float load=style==0 ? 1.71f : style==1 ? 2.06f : style==2 ? 1.39f : style==3 ? 1.95f :
        style==4 ? 7.25f : style==5 ? 2.48f : style==6 ? 1.73f : 2.69f;
    float exponent=style==4?1.54f:(style==3 || style==7 ? 2.54f : 2.48f);
    float grit=style==0?.56f:style==1?.91f:style==2?.65f:style==3?.35f:
        style==4?.12f:style==5?.13f:style==6?.64f:1.22f;
    if (style==8) {
        float flank=fabs(.91f*ax.x+.414608f*ax.y);
        float slip=.68f+.47f*flank;
        span*=slip;
        load=8.1f;
        exponent=1.58f;
        grit=.34f;
    }
#if FIBRE
    // The contact face of a chisel and the flat of chalk are smoother than a point.
    if(style!=4 && style!=8){
        grit*= (style==2?.69f:style==3?.79f:style==7?.50f:.66f);
    }
#endif
    if (style==15) { load=7.25f; exponent=1.54f; }
    float exposure=pq.w*load*native_powr(p,exponent)*len/(1.77245385f*longitudinal);
    for (int y=y0;y<=y1;y++) for (int x=x0+lane;x<=x1;x+=LANES) {
        float2 pos=(float2)(x+.5f,y+.5f)-mid;
        float u=dot(pos,ax)/longitudinal;
        float v=pos.x*ax.y-pos.y*ax.x;
        float t=v/(v>0?span.y:span.x);
        float f=u*u+t*t;
        if (f>6.76f) continue;
        float h=tooth[y*W+x];
        float pickup=clamp(1.f+h*grit*(1.17f-.68f*p),style==3?.25f:.017f,3.8f);
        float mass;
        if (style==8) {
            // Tooth constricts the width before affecting density. A lighter stroke can run dry.
            float flow=clamp(.83f+.43f*p+.14f*h,.43f,1.34f);
            float edge=clamp((flow-fabs(t))*(v>0?5.4f:3.15f),0.f,1.f);
            float contact=clamp(.49f+2.55f*p+.35f*h,.025f,1.0f);
            mass=exposure*native_exp(-u*u)*edge*pickup*contact;
        } else if (style==15) {
            // Project onto the finite stroke. Silk holds the width at the contact,
            // with a round end and no axial Gaussian tail beyond the lifted brush.
            float along=dot(pos,ax);
            float s=clamp(.5f+along/len,0.f,1.f);
            float2 radius=mix(lr.xy,lr.zw,s);
            float rr=fmax(.40f,(v>0.f?radius.y:radius.x)*(.86f+.13f*p));
            float du=fmax(0.f,fabs(along)-.5f*len);
            float edge=clamp(.5f+(rr-hypot(v,du)+.05f*h)*.93f,0.f,1.f);
            mass=exposure*edge*clamp(1.f+.015f*h,.94f,1.06f);
        } else if (style==4) {
            float edge=clamp((1.04f-fabs(t)+.044f*h)*(v>0.f?5.6f:7.7f),0.f,1.f);
            mass=exposure*native_exp(-u*u)*edge*pickup;
        } else {
            float scratch=(style==0?.07f:style==1?.20f:style==2?.32f:style==7?.19f:.037f);
            float teeth=1.f+scratch*(native_sin(v*1.91f)+.53f*native_sin(v*3.27f+.8f));
            // The near edge of tilted lead is denser and more abrupt.
            float section=(style==2 && span.x!=span.y) ?
                 (t*((span.x>span.y)?1.f:-1.f)>0.f ? (t*t*t*t)*1.67f : t*t*1.07f) : (style==7?1.53f:1.18f)*t*t;
#if FIBRE
            // Longitudinal streaks follow the direction of a flat, not a screen texture.
            if(style==2 || style==7){
                teeth=1.f+.23f*native_sin(2.19f*v+.37f*h)+.16f*native_sin(4.830f*v+.85f*h);
                float facing=clamp((span.y-span.x)/max(.24f,r),-.84f,.84f);
                section=mix(section,1.58f*t*t*t*t-.29f*t*facing,.44f);
            }
            if (style==0)teeth=.98f+.1f*native_sin(3.2f*v+.27f*h);
#endif
            if (style==5) section=.92f*t*t;
            mass=exposure*native_exp(-u*u-section)*pickup*teeth;
        }
        if (profile > 0) {
            uint code=(uint)(y*W+x);
            float toothFine = 1.74f*rnd(code+17)+1.29f*rnd(code+84563);
            float small = .65f*lobe(.47f*x+.061f*y,.41f*y-.05f*x,76243)
                        +.39f*lobe(.24f*x-.06f*y,.19f*y+.12f*x,904841);
            float height = toothFine+.38f*h+small;
            float tilt=(span.y-span.x)/fmax(r,.34f);
            float foot= t*t*1.14f;
            float amount = exposure * native_exp(-u*u-foot);
            float slip=sin(v*2.27f+.45f*h)+.47f*sin(v*3.61f-.81f*h);
            if(profile==1){
                float rolling = 1.f+.059f*slip+.245f*height;
                mass=amount*clamp(rolling,.36f,1.78f);
            } else {
                float side = t*tilt;
                float rim = smoothstep(.02f,.53f,1.18f-fabs(t)+.21f*side+.18f*height);
                if (profile==4) {
                    float edge = 1.f+.155f*slip;
                    float ridge=.49f*toothFine+.35f*h+1.85f*small+
                       .56f*lobe(.11f*x+.04f*y,.145f*y-.031f*x,80768);
                    float bite=smoothstep(-.62f,.49f,ridge+.86f*p-.59f-.20f*fabs(t)+.09f*slip);
                    float face=clamp(.082f+bite*2.49f+.195f*height,.027f,3.05f);
                    mass=amount*face*(.15f+.95f*rim)*edge;
                } else {
                    float grit=.42f*toothFine+.92f*small+.13f*h+.52f*lobe(.082f*x-.055f*y,.101f*y+.066f*x,35918);
                    if(profile==6) {
                        float chalk=clamp(1.0f+.97f*grit+.09f*slip,.14f,2.16f);
                        mass=amount*(.88f+.12f*rim)*.89f*chalk;
                    } else {
                        mass=amount*.88f*clamp(1.f+.35f*grit+.12f*toothFine+.08f*slip,.25f,1.84f);
                    }
                }
            }
        }
        if (mass>.00000762f)
            atomic_add(&plane[(x-left)+(y-top)*width],convert_uint_rte(mass*65536.f));
    }
}
