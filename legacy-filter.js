// Previous classical filter (blur / colour thresholds). Kept ONLY for side-by-side comparison on ai-test.html.
function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c}
function clamp(x,a=0,b=255){return Math.max(a,Math.min(b,x))}
const c01=x=>x<0?0:x>1?1:x;
const oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const holes=[[33,160,158,133,153,144],[362,385,387,263,373,380],[70,63,105,66,107,55,65,52,53,46],[336,296,334,293,300,276,283,282,295,285],[61,40,37,0,267,270,291,321,314,17,84,91],[98,97,2,326,327,294,278,4,48]];
function poly(g,face,ids,w,h,x,y){g.beginPath();ids.forEach((id,i)=>{const p=face[id];if(i)g.lineTo(p.x*w-x,p.y*h-y);else g.moveTo(p.x*w-x,p.y*h-y)});g.closePath();g.fill()}

// Blur that ignores pixels outside the skin mask (source alpha = mask).
// Large radii run on a downscaled copy, so full-size export stays fast.
function lowpass(src,r){
  const w=src.width,h=src.height,f=Math.max(1,r/5);
  const sw=Math.max(1,Math.round(w/f)),sh=Math.max(1,Math.round(h/f));
  const small=canvas(sw,sh),sg=small.getContext('2d');
  sg.filter=`blur(${Math.max(.5,r/f)}px)`;sg.drawImage(src,0,0,sw,sh);
  const out=canvas(w,h),og=out.getContext('2d');og.imageSmoothingQuality='high';og.drawImage(small,0,0,w,h);
  return og.getImageData(0,0,w,h).data;
}
const lum=(a,i)=>.299*a[i]+.587*a[i+1]+.114*a[i+2];
const sat=(a,i)=>(a[i]-a[i+2])/(lum(a,i)+8);
// "Clean skin" reference: blur, replace pixels darker than the blur by the blur, blur again.
// Dark marks drop out of the reference, so they stand out against it even when they are large.
function envelope(d,hard,w,h,r,passes){
  let ref=null;const t=canvas(w,h),tg=t.getContext('2d'),id=tg.createImageData(w,h),o=id.data;
  for(let p=0;p<passes;p++){
    for(let i=0;i<d.length;i+=4){
      const src=ref&&lum(ref,i)>lum(d,i)?ref:d;
      o[i]=src[i];o[i+1]=src[i+1];o[i+2]=src[i+2];o[i+3]=hard[i+3];
    }
    tg.putImageData(id,0,0);ref=lowpass(t,r);
  }
  return ref;
}

function faceEdit(g,face,w,h,v){
  const xs=oval.map(i=>face[i].x*w),ys=oval.map(i=>face[i].y*h);
  const fw=Math.max(...xs)-Math.min(...xs),fh=Math.max(...ys)-Math.min(...ys);
  if(fw<10||fh<10)return;
  const pad=Math.ceil(fw*.07),x=Math.max(0,Math.floor(Math.min(...xs)-pad)),y=Math.max(0,Math.floor(Math.min(...ys)-pad));
  const cw=Math.min(w-x,Math.ceil(fw+2*pad)),ch=Math.min(h-y,Math.ceil(fh+2*pad));
  if(cw<2||ch<2)return;
  const c=canvas(cw,ch),cg=c.getContext('2d');
  cg.drawImage(g.canvas,x,y,cw,ch,0,0,cw,ch);
  const img=cg.getImageData(0,0,cw,ch),d=img.data;

  const mask=canvas(cw,ch),mg=mask.getContext('2d');
  mg.fillStyle='white';poly(mg,face,oval,w,h,x,y);
  mg.globalCompositeOperation='destination-out';for(const hole of holes)poly(mg,face,hole,w,h,x,y);
  mg.globalCompositeOperation='source-over';
  const hard=mg.getImageData(0,0,cw,ch).data;
  const soft=canvas(cw,ch),sg=soft.getContext('2d');sg.filter=`blur(${Math.max(1,fw*.012)}px)`;sg.drawImage(mask,0,0);
  const m=sg.getImageData(0,0,cw,ch).data;

  // skin-only copy: colour inside the mask, transparent elsewhere
  const skin=canvas(cw,ch),kg=skin.getContext('2d');kg.drawImage(c,0,0);kg.globalCompositeOperation='destination-in';kg.drawImage(mask,0,0);
  const fine=lowpass(skin,Math.max(.6,fw*.0025)),near=lowpass(skin,Math.max(.8,fw*.006)),mid=lowpass(skin,Math.max(2,fw*.025)),wide=lowpass(skin,Math.max(3,fw*.065));
  const needSpot=v.spots>0,needPig=v.pigment>0;
  const midEnv=needSpot?envelope(d,hard,cw,ch,Math.max(2,fw*.03),2):null;
  const baseEnv=needPig?envelope(d,hard,cw,ch,Math.max(4,fw*.09),4):null;

  const eye=canvas(cw,ch),eg=eye.getContext('2d');eg.fillStyle='white';
  for(const ids of [[33,133],[362,263]]){const a=face[ids[0]],b=face[ids[1]],ex=(a.x+b.x)*w/2-x,ey=(a.y+b.y)*h/2-y+fh*.055;eg.beginPath();eg.ellipse(ex,ey,Math.abs(a.x-b.x)*w*.6,fh*.045,0,0,Math.PI*2);eg.fill()}
  let em=null;if(v.eyes){const ec=canvas(cw,ch),ecg=ec.getContext('2d');ecg.filter=`blur(${Math.max(1,fw*.018)}px)`;ecg.drawImage(eye,0,0);em=ecg.getImageData(0,0,cw,ch).data}

  const smooth=v.smooth/100,texture=v.texture/100,tone=v.tone/100*.6,kSpot=v.spots/100,kPig=v.pigment/100;
  for(let i=0;i<d.length;i+=4){
    const weight=c01((m[i+3]/255-.5)*2);if(weight<.015||!hard[i+3])continue;
    const nL=lum(near,i),mL=lum(mid,i),aL=lum(d,i);
    let spot=0,pig=0;
    if(needSpot){
      const fL=lum(fine,i),eL=lum(midEnv,i),dark=eL-fL;
      const redEx=(fine[i]-fine[i+1])-(midEnv[i]-midEnv[i+1]);
      const satEx=sat(fine,i)-sat(midEnv,i);
      const red=c01((redEx-3)/14)*c01((dark+4)/16);
      const brown=c01((dark-3)/14)*c01((satEx+.02)/.12);
      const neutral=c01((dark-14)/24)*.45;
      spot=Math.min(1,Math.max(red,brown,neutral)*kSpot*1.7);
    }
    if(needPig){
      const bL=lum(baseEnv,i),dark=bL-mL;
      const satEx=sat(mid,i)-sat(baseEnv,i);
      pig=Math.min(1,c01((dark-1.5)/10)*(.1+.9*c01((satEx+.01)/.07))*kPig*1.8);
    }
    const wrinkle=v.wrinkles/100*.32*c01((mL-aL-3)/18);
    const edge=Math.exp(-(((aL-mL)/30)**2)),sm=smooth*edge*.9,keep=sm*texture*.55;
    const eyeLift=em?em[i+3]/255*v.eyes/100*18:0;
    for(let k=0;k<3;k++){
      const a=d[i+k],high=a-near[i+k];
      let delta=(mid[i+k]-a)*sm+(a-fine[i+k])*keep+(wide[i+k]-mid[i+k])*tone+(near[i+k]-a)*wrinkle+eyeLift;
      if(spot)delta+=(midEnv[i+k]-a)*spot+(a-fine[i+k])*spot*.6;
      if(pig)delta+=(baseEnv[i+k]-mid[i+k])*pig*.9;
      d[i+k]=clamp(a+delta*weight);
    }
  }
  g.putImageData(img,x,y);
}


export {faceEdit};
