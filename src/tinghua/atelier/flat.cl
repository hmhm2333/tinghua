// Flat hairs. Across each short travel interval deposit the portion of the
// damp tuft that swept the linen. A loaded heel and a starved toe can coexist.
if(tool==18){
  float4 tuft=tips[at];
  float2 mid=(line.xy+line.zw)*.5f;
  float2 halfbrush=(tuft.xy+tuft.zw)*.5f;
  float reach=length(halfbrush);
  float2 along=halfbrush/fmax(.01f,reach);
  float2 n=(float2)(along.y,-along.x);
  float2 box=max(fabs(tuft.xy),fabs(tuft.zw))+fabs(ab)*.5f+5.f;
  int x0=max(left,(int)floor(mid.x-box.x)),x1=min(left+width-1,(int)ceil(mid.x+box.x));
  int y0=max(top,(int)floor(mid.y-box.y)),y1=min(top+height-1,(int)ceil(mid.y+box.y));
  float2 twist=tuft.zw-tuft.xy;
  for(int y=y0;y<=y1;y++)for(int x=x0+lane;x<=x1;x+=LANES){
    float2 q=(float2)(x+.5f,y+.5f)-mid;
    float v=dot(q,along);
    float t=clamp(v/reach,-1.f,1.f);
    float drift=dot(ab+t*twist,n);
    float a=dot(q,n);
    if(fabs(a)>fabs(drift)*.5f+3.3f)continue;
    float time=clamp(a/(drift+1.e-5f),-.5f,.5f);
    v-=dot(ab+twist*t,along)*time;
    float h=tooth[y*W+x];
    float dry=lobe(.33f*v,.019f*pq.w,563)+.54f*lobe(.075f*v,.011f*pq.w,109);
    float fuzz=.72f*lobe(.065f*x,.065f*y,722)+.42f*h;
    float edge=smoothstep(-2.1f,1.9f,reach-fabs(v)+fuzz);
    if(edge<.001f)continue;
    float drag=smoothstep(-2.7f,2.7f,a+.5f*fabs(drift))-smoothstep(-2.7f,2.7f,a-.5f*fabs(drift));
    float grip=mix(pq.x,pq.y,clamp(.5f+.5f*v/reach,0.f,1.f));
    float mass=2.65f*grip*grip*(.16f+.84f*grip)*drag*edge*clamp(1.f+.22f*dry+.22f*h,.22f,1.5f);
    if (mass>.00000762f)atomic_add(&plane[(x-left)+(y-top)*width],convert_uint_rte(mass*65536.f));
  }
  return;
}
