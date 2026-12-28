// Inserted only into the current Tinghua paper. Local coordinates u along travel, v across the flat.
if (tool==16) {
    float2 d=ab/len,n=(float2)(d.y,-d.x),center=.5f*(line.xy+line.zw);
    float4 corners=tips[at];float2 mean=.5f*(corners.xy+corners.zw);
    float radius=.5f*(mean.x+mean.y);
    float reach=fmax(mean.x,mean.y)*1.3f+2.f;
    float depth=.69f+.24f*radius+.12f*len;
    float2 pad=reach*fabs(n)+(.5f*len+1.4f*depth+.32f*reach+2.f)*fabs(d);
    int x0=max(left,(int)floor(center.x-pad.x)), x1=min(left+width-1,(int)ceil(center.x+pad.x));
    int y0=max(top,(int)floor(center.y-pad.y)), y1=min(top+height-1,(int)ceil(center.y+pad.y));
    int row=x1-x0+1;
    for(int j=lane;j<row*(y1-y0+1);j+=LANES){
        int x=x0+j%row,y=y0+j/row;
        float2 q=(float2)(x+.5f,y+.5f)-center;
        float v=dot(q,n),u=dot(q,d)-.17f*v;
        float f=clamp(.5f+u/len,0.f,1.f);
        float2 side=mix(corners.xy,corners.zw,f);
        float t=v/fmax(.4f,(v>0.f?side.y:side.x)),s=pq.w+u;
        float h=tooth[y*W+x],press=mix(pq.x,pq.y,f);
        float bunch=t*radius*.42f+.24f*lobe(s*.027f,t*3.1f,171);
        float ridge=lobe(bunch*.42f,s*.012f,311)+.57f*lobe(bunch*1.4f,s*.037f,451);
        float edge=clamp((.985f-fabs(t)+.14f*ridge+.024f*h)*fmin(13.f,radius+2.f),0.f,1.f);
        float sec=depth*(1.04f-.46f*t*t+.53f*ridge);
        float foot=smoothstep(-sec,sec,u+.5f*len)-smoothstep(-sec,sec,u-.5f*len);
        float striae=clamp(.76f+1.59f*ridge+.154f*h,.02f,1.95f);
        float mass=(2.53f*press*press)*foot*edge*striae*(1.f+.21f*t);
        if(mass>.0000077f) atomic_add(&plane[(x-left)+(y-top)*width],convert_uint_rte(mass*65536.f));
    }
    return;
}
