// 厚膏扁刀。pq.w 是行程，横向主槽与两束细槽随刀口前进。方向固定在笔的切平面。
if(tool==17){
    float2 d=ab/len,n=(float2)(d.y,-d.x),center=.5f*(line.xy+line.zw);
    float4 tips4=tips[at];
    float r=.25f*(tips4.x+tips4.y+tips4.z+tips4.w);
    float spread=1.58f*r+3.0f;
    float back=1.2f+.235f*r;
    float2 bound=spread*fabs(n)+(.5f*len+1.7f*back+spread*.34f+2.f)*fabs(d);
    int x0=max(left,(int)floor(center.x-bound.x)), x1=min(left+width-1,(int)ceil(center.x+bound.x));
    int y0=max(top,(int)floor(center.y-bound.y)), y1=min(top+height-1,(int)ceil(center.y+bound.y));
    int row=x1-x0+1;
    for(int j=lane;j<row*(y1-y0+1);j+=LANES){
        int x=x0+j%row,y=y0+j/row;
        float2 q=(float2)(x+.5f,y+.5f)-center;
        float v=dot(q,n),u=dot(q,d)-.31f*v;
        float f=clamp(.5f+u/len,0.f,1.f);
        float2 side=mix(tips4.xy,tips4.zw,f);
        float t=v/fmax(.5f,v>0.f?side.y:side.x),s=pq.w+u;
        float press=mix(pq.x,pq.y,f);
        float a=t*(6.f+min(29.f,r*.42f))+.69f*lobe(t*1.9f,s*.032f,583)+press*2.1f;
        float bundle=lobe(a*.19f,s*.017f,39);
        float groove=lobe(a*.72f,s*.017f,180);
        float split=lobe(a*1.92f,s*.025f,279);
        float rim=fabs(t)+.13f*groove+.055f*split;
        float edge=clamp((1.088f-rim)*min(11.f,r+1.6f),0.f,1.f);
        float lip=exp(-105.f*(t-.78f)*(t-.78f));
        float heart=1.07f+.41f*t+bundle*.88f+groove*.71f+.45f*split+lip*.83f;
        float blade=back*(1.f-.28f*t*t+.47f*bundle+.23f*groove);
        float drag=smoothstep(-blade,blade,u+.5f*len)-smoothstep(-blade,blade,u-.5f*len);
        float mass=(.38f+1.24f*press)*drag*edge*max(.006f,heart+.035f*tooth[y*W+x]);
        if(mass>.0000077f) atomic_add(&plane[(x-left)+(y-top)*width],convert_uint_rte(mass*65536.f));
    }
    return;
}
