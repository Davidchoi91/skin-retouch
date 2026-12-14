import * as AI from './ai-engine.js?v=19';
import {findFaces} from './faces.js?v=19';
const $=id=>document.getElementById(id), cv=$('canvas'), ov=$('overlay'), stage=$('stage');let showMask=false;
const definitions=[
  ['blemish','AI 잡티 제거',60],
  ['pigment','AI 색소침착·점 제거',55],
  ['retouch','AI 피부 보정',70]
];
const defaults=()=>Object.fromEntries(definitions.map(([k])=>[k,0]));
const aiKey=()=>values.blemish+'/'+values.pigment;
const recommended=()=>Object.fromEntries(definitions.map(([k,,n])=>[k,n]));
let values=recommended(), entries=[], current=null, modelPromise, generation=0, timer, original=false, manual=false, busy=false, previewMax=1400;

for(const [key,name] of definitions){
  const label=document.createElement('label');label.className='control';
  label.innerHTML=`<span>${name}<output id="out-${key}">${values[key]}</output></span><input id="${key}" type="range" min="0" max="100" value="${values[key]}">`;
  $('controls').append(label);
  $(key).addEventListener('input',()=>{values[key]=+$(key).value;$('out-'+key).value=values[key];if(key==='retouch')schedule()});
  if(key!=='retouch')$(key).addEventListener('change',()=>{if(!current||!current.ai||busy||current.aiStrength===aiKey())return;busy=true;enable();runAI(current,false).catch(e=>status('AI 모델 오류: '+e.message)).finally(()=>{busy=false;enable();schedule();drawOverlay()})});
}
function sync(){for(const [k] of definitions){$(k).value=values[k];$('out-'+k).value=values[k]}}
function status(s){$('status').textContent=s}
function enable(){for(const id of ['compare','heal','undo','zoom','zoomIn','zoomOut','showMask','auto','detect','reset','save','batch'])$(id).disabled=!current||busy}
function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c}
function clamp(x,a=0,b=255){return Math.max(a,Math.min(b,x))}

async function model(){
  if(!modelPromise)modelPromise=(async()=>{
    const {FaceLandmarker,FilesetResolver}=await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm');
    const fs=await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm');
    return FaceLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',delegate:'CPU'},runningMode:'IMAGE',numFaces:8,minFaceDetectionConfidence:.35});
  })().catch(e=>{modelPromise=null;throw e});
  return modelPromise;
}
// iPhone/iPad Safari cannot hold or export a canvas above ~16.7 megapixels, so very large photos are reduced there
const MAX_PIXELS=AI.isIOS?16000000:Infinity;
async function load(entry){
  if(entry.img)return entry.img;
  const url=URL.createObjectURL(entry.file),im=new Image();
  try{
    im.src=url;await im.decode();
    const px=im.naturalWidth*im.naturalHeight;
    if(px>MAX_PIXELS){
      const k=Math.sqrt(MAX_PIXELS/px),c=canvas(Math.floor(im.naturalWidth*k),Math.floor(im.naturalHeight*k));
      const g=c.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(im,0,0,c.width,c.height);
      c.naturalWidth=c.width;c.naturalHeight=c.height;entry.reduced=[im.naturalWidth,im.naturalHeight];im.src='';
      entry.img=c;return c;
    }
    keepLog(`사진 ${im.naturalWidth}×${im.naturalHeight}`);entry.img=im;return im;
  }finally{URL.revokeObjectURL(url)}
}
async function detect(entry){
  const im=await load(entry);
  entry.faces=findFaces(await model(),im,l=>{const el=$('ailog');if(el)el.textContent+=l+'\n'});
  // on phones free the face detector before the AI models are loaded
  if(AI.isIOS||/Android/i.test(navigator.userAgent)){try{(await modelPromise).close()}catch(_){}modelPromise=null}
  return entry.faces;
}

const oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const holes=[[33,160,158,133,153,144],[362,385,387,263,373,380],[70,63,105,66,107,55,65,52,53,46],[336,296,334,293,300,276,283,282,295,285],[61,40,37,0,267,270,291,321,314,17,84,91],[98,97,2,326,327,294,278,4,48]];
function poly(g,face,ids,w,h,x,y){g.beginPath();ids.forEach((id,i)=>{const p=face[id];if(i)g.lineTo(p.x*w-x,p.y*h-y);else g.moveTo(p.x*w-x,p.y*h-y)});g.closePath();g.fill()}

function render(entry,target,max,v,raw=false){
  const im=entry.img,s=Math.min(1,max/Math.max(im.naturalWidth,im.naturalHeight)),w=Math.round(im.naturalWidth*s),h=Math.round(im.naturalHeight*s);
  target.width=w;target.height=h;
  const g=target.getContext('2d',{willReadFrequently:true});g.drawImage(im,0,0,w,h);
  if(!raw){
    if(entry.ai){
      // the AI composite only changes when sliders or AI results change: reuse it for preview redraws
      const key=`${w}x${h}|${v.blemish>0||v.pigment>0}|${v.retouch}|${entry.aiVersion||0}`;
      if(max!==Infinity&&entry.aiCache&&entry.aiCacheKey===key)g.drawImage(entry.aiCache,0,0);
      else{
        for(const r of entry.ai)AI.composite(g,r,s,{blemish:v.blemish>0||v.pigment>0,degree:v.retouch/100});
        if(max!==Infinity){const c=entry.aiCache||document.createElement('canvas');c.width=w;c.height=h;c.getContext('2d').drawImage(target,0,0);entry.aiCache=c;entry.aiCacheKey=key}
      }
    }
    for(const p of entry.manual||[])g.drawImage(p.canvas,p.x*s,p.y*s,p.w*s,p.h*s);
  }
  return s;
}
/* ---------- AI pipeline ---------- */
let aiReady=false;
AI.setHandlers({onLog:l=>{const el=$('ailog');if(el){el.textContent+=l+'\n';el.scrollTop=1e9}keepLog(l)},onProgress:(k,f)=>status(`AI 모델 준비 중 (${({detection:'잡티 검출',inpainting:'잡티 복원',generator:'피부 보정'})[k]}) ${Math.round(f*100)}% · 처음 한 번만 AI 모델 약 ${Math.round(AI.downloadSize()/1048576)}MB를 받아 이 앱의 저장공간에 보관합니다`)});
async function ensureAI(){
  if(aiReady)return;
  await AI.init();aiReady=true;
  const i=AI.info();
  $('aiinfo').textContent=`엔진: ONNX Runtime Web ${AI.ORT_VERSION} · ${i.ep==='webgpu'?'WebGPU (GPU 가속)':'WASM (CPU)'} · ${i.fp16?'경량 모델(fp16)':'표준 모델(fp32)'} 약 ${Math.round(AI.downloadSize()/1048576)}MB${i.lowMemory?' · 저메모리 모드':''}`;
}
// crash note: if the phone kills the page (out of memory), the next start says where it stopped
// last log lines are kept on the device so a crash (page killed by the phone) can be diagnosed after it reopens
function keepLog(l){try{const a=JSON.parse(localStorage.getItem('skin-log')||'[]');a.push(l);localStorage.setItem('skin-log',JSON.stringify(a.slice(-30)))}catch(_){}}
function memInfo(){const m=performance.memory;return m?` · JS heap ${Math.round(m.usedJSHeapSize/1048576)}MB`:''}
try{
  const last=JSON.parse(localStorage.getItem('skin-stage')||'null'),lines=JSON.parse(localStorage.getItem('skin-log')||'[]');
  if(last&&Date.now()-last.t<3600e3){
    const tail=lines.slice(-4).map(l=>l.replace(/^\[[^\]]*\] /,'')).join(' / ');
    status(`지난번 실행이 "${last.name}" 단계에서 중단됐습니다(기기 메모리 부족으로 보입니다). 마지막 기록: ${tail||'없음'}`);
    $('ailog').textContent+=`[이전 실행 중단] ${last.name} · ${new Date(last.t).toLocaleTimeString()}\n`+lines.map(l=>'  '+l).join('\n')+'\n';
    $('aidebug').open=true;
  }
  localStorage.removeItem('skin-stage');
}catch(_){}
function markStage(name){try{if(name){localStorage.setItem('skin-stage',JSON.stringify({name,t:Date.now()}));keepLog(`단계 시작: ${name}${memInfo()}`)}else localStorage.removeItem('skin-stage')}catch(_){}}
// analyze = run the detection model; strength changes only re-run inpainting + generator
async function runAI(entry,analyze){
  if(!entry.faces||!entry.faces.length){entry.ai=null;return}
  markStage('AI 모델 준비·처리');
  try{await runAIinner(entry,analyze)}finally{markStage(null)}
}
async function runAIinner(entry,analyze){
  await ensureAI();
  const t=performance.now();
  if(analyze||!entry.ai){
    entry.ai=[];
    for(let i=0;i<entry.faces.length;i++){status(`AI 잡티 검출 중… 얼굴 ${i+1}/${entry.faces.length}`);entry.ai.push(await AI.analyzeFace(entry.img,{landmarks:entry.faces[i]},{localMax:AI.info().lowMemory?1024:2048}))}
  }
  for(let i=0;i<entry.ai.length;i++){status(`AI 잡티 복원·피부 보정 중… 얼굴 ${i+1}/${entry.ai.length}`);await AI.inpaintAndRetouch(entry.ai[i],values.blemish/100,values.pigment/100)}
  entry.aiStrength=aiKey();entry.aiVersion=(entry.aiVersion||0)+1;
  const px=entry.ai.reduce((a,r)=>a+r.maskCount,0);
  status(`AI 보정 완료 · 얼굴 ${entry.ai.length}명 · 잡티 ${px.toLocaleString()}px 검출 · ${((performance.now()-t)/1000).toFixed(1)}초 (${AI.info().ep==='webgpu'?'GPU':'CPU'})`+(entry.reduced?` · 아이폰 한도로 ${entry.img.width}×${entry.img.height}로 처리·저장`:''));
}
function schedule(){
  clearTimeout(timer);
  timer=setTimeout(()=>{if(current&&!busy){try{render(current,cv,previewMax,values,original)}catch(e){status('미리보기 오류: '+e.message)}drawOverlay()}},100);
}

/* ---------- detected-face overlay ---------- */
function drawOverlay(){
  const faces=current&&current.faces||[];
  ov.hidden=!showMask||!faces.length||cv.hidden;if(ov.hidden)return;
  const w=1200,h=Math.round(w*cv.height/cv.width);ov.width=w;ov.height=h;
  const g=ov.getContext('2d');g.clearRect(0,0,w,h);
  const lw=Math.max(1.5,w/500);
  if(showMask)faces.forEach((face,n)=>{
    const tmp=canvas(w,h),tg=tmp.getContext('2d');
    tg.fillStyle='rgba(90,230,140,.22)';poly(tg,face,oval,w,h,0,0);
    tg.globalCompositeOperation='destination-out';for(const hole of holes)poly(tg,face,hole,w,h,0,0);
    g.drawImage(tmp,0,0);
    g.lineWidth=lw;g.strokeStyle='rgba(90,230,140,.95)';
    const path=ids=>{g.beginPath();ids.forEach((id,i)=>{const p=face[id];i?g.lineTo(p.x*w,p.y*h):g.moveTo(p.x*w,p.y*h)});g.closePath();g.stroke()};
    path(oval);g.setLineDash([lw*3,lw*2]);g.strokeStyle='rgba(255,120,120,.9)';holes.forEach(path);g.setLineDash([]);
    const top=face[10];g.font=`bold ${Math.round(w/45)}px system-ui,sans-serif`;g.fillStyle='rgba(90,230,140,1)';g.textAlign='center';
    g.fillText(`얼굴 ${n+1}`,top.x*w,top.y*h-lw*4);
  });
}
$('showMask').onclick=()=>{showMask=!showMask;$('showMask').textContent=showMask?'인식 영역 숨기기':'인식 영역 표시';drawOverlay()};

/* ---------- view: zoom & pan ---------- */
const view={z:1,tx:0,ty:0,baseW:0,baseH:0};
function natural(){return current&&current.img?{w:current.img.naturalWidth,h:current.img.naturalHeight}:null}
function maxZoom(){const n=natural();if(!n||!view.baseW)return 8;return Math.max(8,n.w/(view.baseW*devicePixelRatio)*4)}
function fit(reset){
  const n=natural();if(!n)return;
  const r=stage.getBoundingClientRect(),f=Math.min(r.width/n.w,r.height/n.h);
  const oldW=view.baseW;view.baseW=n.w*f;view.baseH=n.h*f;
  cv.style.width=ov.style.width=view.baseW+'px';cv.style.height=ov.style.height=view.baseH+'px';
  if(reset||!oldW){view.z=1}
  clampView(true);
}
function clampView(center){
  const r=stage.getBoundingClientRect(),W=view.baseW*view.z,H=view.baseH*view.z;
  if(W<=r.width)view.tx=(r.width-W)/2;else view.tx=Math.min(0,Math.max(r.width-W,view.tx));
  if(H<=r.height)view.ty=(r.height-H)/2;else view.ty=Math.min(0,Math.max(r.height-H,view.ty));
  cv.style.transform=ov.style.transform=`translate(${view.tx}px,${view.ty}px) scale(${view.z})`;
  const n=natural();
  if(n){const pct=Math.round(view.baseW*view.z*devicePixelRatio/n.w*100);$('zoom').textContent=view.z<=1.001?`맞춤 · ${pct}%`:`${pct}%`}
  wantSharp();
}
function zoomAt(z,px,py){
  const r=stage.getBoundingClientRect();
  if(px===undefined){px=r.width/2;py=r.height/2}
  z=Math.max(1,Math.min(maxZoom(),z));
  view.tx=px-(px-view.tx)*z/view.z;view.ty=py-(py-view.ty)*z/view.z;view.z=z;clampView();
}
let sharpTimer;
function wantSharp(){
  const n=natural();if(!n)return;
  const shown=Math.max(view.baseW,view.baseH)*view.z*devicePixelRatio;
  const want=Math.min(Math.max(n.w,n.h),AI.isIOS?2200:Infinity,shown>2200?3200:shown>1400?2200:1400);
  if(want!==previewMax){clearTimeout(sharpTimer);sharpTimer=setTimeout(()=>{previewMax=want;schedule()},250)}
}
$('zoomIn').onclick=()=>zoomAt(view.z*1.5);
$('zoomOut').onclick=()=>zoomAt(view.z/1.5);
$('zoom').onclick=()=>{
  const n=natural();if(!n)return;
  const actual=n.w/(view.baseW*devicePixelRatio);
  if(view.z>1.001)zoomAt(1);else zoomAt(Math.max(actual,2));
};
new ResizeObserver(()=>{if(current&&current.img)fit(false)}).observe(stage);

const pointers=new Map();let gesture=null;
function local(e){const r=stage.getBoundingClientRect();return {x:e.clientX-r.left,y:e.clientY-r.top}}
let spaceHeld=false;
addEventListener('keydown',e=>{if(e.code==='Space'&&!e.repeat&&manual&&e.target===document.body){spaceHeld=true;e.preventDefault();stage.classList.add('panmode')}});
addEventListener('keyup',e=>{if(e.code==='Space'){spaceHeld=false;stage.classList.remove('panmode')}});
stage.addEventListener('contextmenu',e=>{if(manual)e.preventDefault()});
function toImage(e){const r=cv.getBoundingClientRect();return {x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height,rw:r.width}}
stage.addEventListener('pointerdown',e=>{
  if(!current||cv.hidden)return;
  try{stage.setPointerCapture(e.pointerId)}catch(_){}
  pointers.set(e.pointerId,local(e));
  const paint=manual&&!original&&pointers.size===1&&e.button===0&&!spaceHeld;
  if(pointers.size===1)gesture=paint?{paint:true,pts:[toImage(e)],moved:true}:{start:local(e),moved:false,last:local(e)};
  else{if(gesture&&gesture.paint)clearStroke();gesture={pinch:true,moved:true};}
  if(gesture.paint)drawStroke();else stage.classList.add('dragging');
});
stage.addEventListener('pointermove',e=>{
  if(!pointers.has(e.pointerId))return;
  const prev=[...pointers.values()];
  pointers.set(e.pointerId,local(e));
  const pts=[...pointers.values()];
  if(pts.length>=2&&prev.length>=2){
    const d0=Math.hypot(prev[0].x-prev[1].x,prev[0].y-prev[1].y),d1=Math.hypot(pts[0].x-pts[1].x,pts[0].y-pts[1].y);
    const m0={x:(prev[0].x+prev[1].x)/2,y:(prev[0].y+prev[1].y)/2},m1={x:(pts[0].x+pts[1].x)/2,y:(pts[0].y+pts[1].y)/2};
    view.tx+=m1.x-m0.x;view.ty+=m1.y-m0.y;
    if(d0>0)zoomAt(view.z*d1/d0,m1.x,m1.y);else clampView();
  }else if(gesture&&gesture.paint){
    gesture.pts.push(toImage(e));drawStroke();
  }else if(gesture&&!gesture.pinch){
    const p=local(e);
    if(!gesture.moved&&Math.hypot(p.x-gesture.start.x,p.y-gesture.start.y)>5)gesture.moved=true;
    if(gesture.moved){view.tx+=p.x-gesture.last.x;view.ty+=p.y-gesture.last.y;clampView()}
    gesture.last=p;
  }
});
function endPointer(e){
  if(!pointers.has(e.pointerId))return;
  pointers.delete(e.pointerId);
  if(pointers.size===0){
    if(gesture&&gesture.paint&&current){
      const n=natural(),k=n.w/gesture.pts[0].rw,r=+$('brush').value*k;
      queueStroke(current,gesture.pts.map(p=>({x:p.x*n.w,y:p.y*n.h})),r);
    }
    gesture=null;stage.classList.remove('dragging');
  }else if(pointers.size===1){const p=[...pointers.values()][0];gesture={start:p,last:p,moved:true}}
}
/* ---------- manual AI brush ---------- */
// live preview of the stroke, drawn on a layer that follows the photo's zoom/pan
const strokeLayer=$('strokeLayer');
function clearStroke(){strokeLayer.hidden=true}
function drawStroke(){
  if(!gesture||!gesture.paint)return;
  const w=1200,h=Math.round(1200*cv.height/cv.width);
  if(strokeLayer.width!==w||strokeLayer.height!==h){strokeLayer.width=w;strokeLayer.height=h}
  strokeLayer.style.width=cv.style.width;strokeLayer.style.height=cv.style.height;strokeLayer.style.transform=cv.style.transform;strokeLayer.hidden=false;
  const g=strokeLayer.getContext('2d');g.clearRect(0,0,w,h);
  const lw=+$('brush').value*2*w/gesture.pts[0].rw;
  const col=brushMode==='smooth'?'rgba(120,200,255,.4)':'rgba(255,90,120,.45)';g.strokeStyle=col;g.fillStyle=col;g.lineWidth=lw;g.lineCap=g.lineJoin='round';
  g.beginPath();gesture.pts.forEach((p,i)=>i?g.lineTo(p.x*w,p.y*h):g.moveTo(p.x*w,p.y*h));
  if(gesture.pts.length===1){g.arc(gesture.pts[0].x*w,gesture.pts[0].y*h,lw/2,0,Math.PI*2);g.fill()}else g.stroke();
}
let strokeChain=Promise.resolve();
function queueStroke(entry,pts,r){
  entry.pending=(entry.pending||0)+1;
  const mode=brushMode,amount=+$('smoothAmt').value/100;
  strokeChain=strokeChain.then(()=>{markStage('AI 브러시');return mode==='smooth'?aiSmooth(entry,pts,r,amount):aiStroke(entry,pts,r)}).finally(()=>markStage(null)).catch(e=>status('AI 복원 오류: '+e.message+' · 이 브러시는 적용되지 않았습니다.')).finally(()=>{entry.pending--;if(entry===current){clearStroke();schedule()}});
}
// draw the original photo plus earlier AI brush results for a natural-pixel region
function drawSource(entry,g,sx,sy,sw,sh,dw,dh){
  g.clearRect(0,0,dw,dh);g.drawImage(entry.img,sx,sy,sw,sh,0,0,dw,dh);
  // include the automatic AI correction so the brushed area matches its surroundings
  const k=dw/sw;
  if(entry.ai)for(const r of entry.ai)AI.composite(g,r,k,{blemish:values.blemish>0||values.pigment>0,degree:values.retouch/100,ox:sx*k,oy:sy*k});
  for(const p of entry.manual||[])if(p.x<sx+sw&&p.x+p.w>sx&&p.y<sy+sh&&p.y+p.h>sy)g.drawImage(p.canvas,(p.x-sx)*dw/sw,(p.y-sy)*dh/sh,p.w*dw/sw,p.h*dh/sh);
}
/* AI smoothing brush: the retouch generator's blend layer, at full strength, only inside the stroke */
let brushMode='heal';
function setBrushMode(m){brushMode=m;$('modeHeal').classList.toggle('on',m==='heal');$('modeSmooth').classList.toggle('on',m==='smooth');$('smoothRow').hidden=m!=='smooth'}
$('modeHeal').onclick=()=>setBrushMode('heal');$('modeSmooth').onclick=()=>setBrushMode('smooth');
function toPlanar512(g){const d=g.getImageData(0,0,512,512).data,n=512*512,o=new Float32Array(3*n);for(let p=0;p<n;p++){o[p]=d[p*4]/127.5-1;o[n+p]=d[p*4+1]/127.5-1;o[2*n+p]=d[p*4+2]/127.5-1}return o}
async function aiSmooth(entry,pts,r,amount){
  await ensureAI();
  const t=performance.now(),W=entry.img.naturalWidth,H=entry.img.naturalHeight;
  let x1=Infinity,y1=Infinity,x2=-Infinity,y2=-Infinity;
  for(const p of pts){x1=Math.min(x1,p.x-r);y1=Math.min(y1,p.y-r);x2=Math.max(x2,p.x+r);y2=Math.max(y2,p.y+r)}
  x1=Math.max(0,Math.floor(x1));y1=Math.max(0,Math.floor(y1));x2=Math.min(W,Math.ceil(x2));y2=Math.min(H,Math.ceil(y2));
  if(x2<=x1||y2<=y1)return;
  const cx=(x1+x2)/2,cy=(y1+y2)/2;
  // context the model sees: the face crop it was trained on (if the stroke is on a face), else a square around the stroke
  let ctxBox=null;
  for(const fr of entry.ai||[]){const b=fr.roi;if(cx>=b.x&&cx<=b.x+b.w&&cy>=b.y&&cy<=b.y+b.h){const side=Math.max(b.w,b.h);ctxBox={x:b.x+b.w/2-side/2,y:b.y+b.h/2-side/2,s:side,faceW:fr.faceW};break}}
  if(!ctxBox){const side=Math.max(512,(x2-x1)*2.5,(y2-y1)*2.5);ctxBox={x:cx-side/2,y:cy-side/2,s:side,faceW:side/1.5}}
  status('AI 부드럽게 처리 중…');
  const c=document.createElement('canvas');c.width=c.height=512;const g=c.getContext('2d',{willReadFrequently:true});
  drawSource(entry,g,ctxBox.x,ctxBox.y,ctxBox.s,ctxBox.s,512,512);
  const base=toPlanar512(g),N=512*512;
  await new Promise(r=>requestAnimationFrame(()=>r()));
  // up to two generator passes (stronger smoothing at high amount)
  const passes=amount>0.6?2:1,deg=Math.min(1,amount/0.6);
  const mgs=[];let cur=base;
  for(let k=0;k<passes;k++){
    const mg=await AI.generatorLayer(cur);mgs.push(mg);
    const nx=new Float32Array(3*N);
    for(let i=0;i<3*N;i++){const J=(cur[i]+1)/2,d=k===0?deg:Math.max(0,(amount-0.6)/0.4);nx[i]=(J+2*(mg[i]-.5)*d*(J-J*J))*2-1}
    cur=nx;
  }
  // broad (brightness/colour) part of the change is removed so tone stays as shot
  const D512=new Float32Array(3*N);for(let i=0;i<3*N;i++)D512[i]=(cur[i]-base[i])/2;
  const low=AI.blur512(D512,Math.max(2,ctxBox.faceW*512/ctxBox.s*0.06));
  // patch at photo resolution (capped at 2048 px)
  const sc=Math.min(1,2048/Math.max(x2-x1,y2-y1)),pw=Math.max(1,Math.round((x2-x1)*sc)),ph=Math.max(1,Math.round((y2-y1)*sc));
  const pc=document.createElement('canvas');pc.width=pw;pc.height=ph;const pg=pc.getContext('2d',{willReadFrequently:true});
  drawSource(entry,pg,x1,y1,x2-x1,y2-y1,pw,ph);
  // soft stroke mask
  const mc=document.createElement('canvas');mc.width=pw;mc.height=ph;const mg2=mc.getContext('2d');
  mg2.filter=`blur(${Math.max(1,r*sc*0.35)}px)`;mg2.strokeStyle=mg2.fillStyle='#fff';mg2.lineCap=mg2.lineJoin='round';mg2.lineWidth=2*r*sc*0.85;
  mg2.beginPath();pts.forEach((p,j)=>j?mg2.lineTo((p.x-x1)*sc,(p.y-y1)*sc):mg2.moveTo((p.x-x1)*sc,(p.y-y1)*sc));
  if(pts.length===1){mg2.arc((pts[0].x-x1)*sc,(pts[0].y-y1)*sc,r*sc*0.85,0,Math.PI*2);mg2.fill()}else mg2.stroke();
  const md=mg2.getImageData(0,0,pw,ph).data,im=pg.getImageData(0,0,pw,ph),d=im.data;
  const k512=512/ctxBox.s;
  const samp=(arr,off,fx,fy)=>{fx=Math.max(0,Math.min(511,fx));fy=Math.max(0,Math.min(511,fy));const x0=Math.floor(fx),y0=Math.floor(fy),x1_=Math.min(511,x0+1),y1_=Math.min(511,y0+1),ax=fx-x0,ay=fy-y0;const a=arr[off+y0*512+x0]+(arr[off+y0*512+x1_]-arr[off+y0*512+x0])*ax,b=arr[off+y1_*512+x0]+(arr[off+y1_*512+x1_]-arr[off+y1_*512+x0])*ax;return a+(b-a)*ay};
  for(let y=0;y<ph;y++)for(let x=0;x<pw;x++){
    const i=(y*pw+x)*4;if(!md[i+3]){d[i+3]=0;continue}
    const nxp=x1+(x+.5)/sc,nyp=y1+(y+.5)/sc,fx=(nxp-ctxBox.x)*k512-.5,fy=(nyp-ctxBox.y)*k512-.5;
    for(let ch=0;ch<3;ch++){
      let J=d[i+ch]/255;
      for(let k=0;k<passes;k++){const dd=k===0?deg:Math.max(0,(amount-0.6)/0.4);J=J+2*(samp(mgs[k],ch*N,fx,fy)-.5)*dd*(J-J*J)}
      d[i+ch]=(J-samp(low,ch*N,fx,fy))*255;
    }
    d[i+3]=md[i+3];
  }
  pg.putImageData(im,0,0);
  (entry.manual||(entry.manual=[])).push({x:x1,y:y1,w:x2-x1,h:y2-y1,canvas:pc,stroke:entry.strokeId||0});
  entry.strokeId=(entry.strokeId||0)+1;
  status(`AI 부드럽게 완료 · ${((performance.now()-t)/1000).toFixed(1)}초 · 실행 취소로 되돌릴 수 있습니다`);
}
async function aiStroke(entry,pts,r){
  await ensureAI();
  const t=performance.now(),W=entry.img.naturalWidth,H=entry.img.naturalHeight;
  let x1=Infinity,y1=Infinity,x2=-Infinity,y2=-Infinity;
  for(const p of pts){x1=Math.min(x1,p.x-r);y1=Math.min(y1,p.y-r);x2=Math.max(x2,p.x+r);y2=Math.max(y2,p.y+r)}
  x1=Math.max(0,x1);y1=Math.max(0,y1);x2=Math.min(W,x2);y2=Math.min(H,y2);
  if(x2<=x1||y2<=y1)return;
  // work at full resolution when the stroke is small; large strokes are processed at most 3×3 tiles
  const S=Math.max(x2-x1,y2-y1),sc=Math.min(1,1536/S),T=512/sc,P=32/sc,Q=576;
  const tiles=[];for(let ty=y1;ty<y2;ty+=T)for(let tx=x1;tx<x2;tx+=T)tiles.push([tx,ty]);
  const c=document.createElement('canvas');c.width=c.height=Q;const g=c.getContext('2d',{willReadFrequently:true});
  const mc=document.createElement('canvas');mc.width=mc.height=Q;const mg=mc.getContext('2d',{willReadFrequently:true});
  let i=0;
  for(const [tx,ty] of tiles){
    i++;status(`AI 복원 중… ${tiles.length>1?`${i}/${tiles.length}`:''}`);
    const sx=tx-P,sy=ty-P,side=T+2*P,k=Q/side;
    drawSource(entry,g,sx,sy,side,side,Q,Q);
    const id=g.getImageData(0,0,Q,Q).data;
    // brush mask for this tile (slightly dilated so the blemish edge is fully covered)
    mg.clearRect(0,0,Q,Q);mg.strokeStyle=mg.fillStyle='#fff';mg.lineCap=mg.lineJoin='round';mg.lineWidth=2*r*k*1.35;
    mg.beginPath();pts.forEach((p,j)=>j?mg.lineTo((p.x-sx)*k,(p.y-sy)*k):mg.moveTo((p.x-sx)*k,(p.y-sy)*k));
    if(pts.length===1){mg.arc((pts[0].x-sx)*k,(pts[0].y-sy)*k,r*k*1.35,0,Math.PI*2);mg.fill()}else mg.stroke();
    const md=mg.getImageData(0,0,Q,Q).data,n=Q*Q,img=new Float32Array(3*n),keep=new Float32Array(n);
    let holes=0;
    const ix0=Math.ceil(-sx*k),iy0=Math.ceil(-sy*k),ix1=(W-sx)*k,iy1=(H-sy)*k;
    for(let p=0;p<n;p++){
      const px=p%Q,py=(p-px)/Q,inside=px>=ix0&&py>=iy0&&px<ix1&&py<iy1;
      const hole=md[p*4+3]>127;keep[p]=inside&&!hole?1:0;if(hole&&inside)holes++;
      img[p]=id[p*4]/127.5-1;img[n+p]=id[p*4+1]/127.5-1;img[2*n+p]=id[p*4+2]/127.5-1;
    }
    if(!holes)continue;
    await new Promise(r=>requestAnimationFrame(()=>r()));
    const res=await AI.inpaintRegion(img,keep);
    // fine grain (pores) of the current pixels, put back on the AI fill so the repaired skin is not flat
    const fine=document.createElement('canvas');fine.width=fine.height=Q;const fg=fine.getContext('2d',{willReadFrequently:true});
    fg.filter=`blur(${Math.max(0.8,1.1*Math.min(1,k))}px)`;fg.drawImage(c,0,0);const fb=fg.getImageData(0,0,Q,Q).data;
    // soft edge on both sides of the brush boundary
    const pc=document.createElement('canvas');pc.width=pc.height=Q;const pg=pc.getContext('2d');
    const soft=document.createElement('canvas');soft.width=soft.height=Q;const sg=soft.getContext('2d');sg.filter=`blur(${Math.max(1.5,r*k*0.22)}px)`;sg.drawImage(mc,0,0);
    const sd=sg.getImageData(0,0,Q,Q).data,out=pg.createImageData(Q,Q),o=out.data;
    for(let p=0;p<n;p++){
      for(let ch=0;ch<3;ch++){const grain=Math.max(-10,Math.min(10,id[p*4+ch]-fb[p*4+ch]));o[p*4+ch]=(res[ch*n+p]+1)*127.5+(keep[p]?0:grain*0.7)}
      o[p*4+3]=sd[p*4+3];
    }
    pg.putImageData(out,0,0);
    (entry.manual||(entry.manual=[])).push({x:sx,y:sy,w:side,h:side,canvas:pc,stroke:entry.strokeId||0});
  }
  entry.strokeId=(entry.strokeId||0)+1;
  status(`AI 복원 완료 · ${((performance.now()-t)/1000).toFixed(1)}초 · 실행 취소로 되돌릴 수 있습니다`);
}
stage.addEventListener('pointerup',endPointer);
stage.addEventListener('pointercancel',endPointer);
stage.addEventListener('wheel',e=>{
  if(!current||cv.hidden)return;e.preventDefault();
  const p=local(e);zoomAt(view.z*Math.exp(-e.deltaY*(e.ctrlKey?.01:.0015)),p.x,p.y);
},{passive:false});
stage.addEventListener('dblclick',e=>{
  if(!current||manual)return;const p=local(e);
  if(view.z>1.001)zoomAt(1,p.x,p.y);else{const n=natural();zoomAt(Math.max(n.w/(view.baseW*devicePixelRatio),2),p.x,p.y)}
});

/* ---------- files & buttons ---------- */
function tabs(){
  $('files').replaceChildren();
  entries.forEach(e=>{const b=document.createElement('button');b.textContent=e.file.name;b.className=e===current?'active':'';b.onclick=()=>{if(!busy)select(e)};$('files').append(b)});
}
async function select(e){
  const token=++generation;current=e;original=false;$('compare').textContent='원본 보기';tabs();busy=true;enable();
  try{
    await load(e);if(token!==generation)return;
    cv.hidden=false;$('empty').hidden=true;previewMax=1400;
    render(e,cv,previewMax,values);fit(true);
    status('얼굴 인식 모델 준비 중… 최초 실행은 인터넷 연결이 필요합니다.');
    if(!e.faces){markStage('얼굴 인식');try{await detect(e)}finally{markStage(null)}}if(token!==generation)return;
    drawOverlay();
    if(!e.faces.length){status('얼굴을 찾지 못했습니다. 자동 AI 보정은 얼굴이 인식된 사진에만 적용됩니다. AI 브러시는 사용할 수 있습니다.');return}
    status(`${e.faces.length}명 얼굴 인식 · AI 준비 중…`+(e.reduced?` · 아이폰 메모리 한도로 ${e.reduced[0]}×${e.reduced[1]} → ${e.img.width}×${e.img.height}로 줄여 처리`:''));
    try{if(!e.ai||e.aiStrength!==aiKey())await runAI(e,!e.ai)}
    catch(err){if(token===generation){e.ai=null;status('AI 모델 오류: '+err.message+' · 보정이 적용되지 않았습니다. 아래 AI 진단에서 확인하세요.');$('aidebug').open=true}}
  }catch(err){if(token===generation)status('얼굴 인식 실패: '+err.message+' · 수동 보정은 가능합니다.')}
  finally{if(token===generation){busy=false;enable();schedule()}}
}
$('input').onchange=()=>{const files=[...$('input').files];if(!files.length||busy)return;entries=files.map(file=>({file,manual:[],faces:null,img:null,ai:null}));select(entries[0]);$('input').value=''};
$('auto').onclick=async()=>{const reblem=values.blemish!==recommended().blemish||values.pigment!==recommended().pigment;values=recommended();sync();if(reblem&&current&&current.ai&&!busy){busy=true;enable();try{await runAI(current,false)}catch(e){status('AI 모델 오류: '+e.message)}finally{busy=false;enable()}}schedule()};
$('reset').onclick=()=>{values=defaults();current.manual=[];sync();schedule()};
$('detect').onclick=()=>{current.faces=null;current.ai=null;select(current)};
$('compare').onclick=()=>{original=!original;$('compare').textContent=original?'보정 보기':'원본 보기';schedule()};
$('heal').onclick=()=>{
  manual=!manual;stage.classList.toggle('manual',manual);
  $('heal').textContent=manual?'AI 브러시 종료':'AI 브러시';
  if(manual&&original){original=false;$('compare').textContent='원본 보기';schedule()}
};
$('undo').onclick=()=>{if(!current.manual||!current.manual.length)return;const last=current.manual[current.manual.length-1].stroke;current.manual=current.manual.filter(p=>p.stroke!==last);schedule()};

async function exportOne(e,v){
  await load(e);const c=canvas(1,1);render(e,c,Infinity,v);
  const blob=await new Promise((resolve,reject)=>c.toBlob(b=>b?resolve(b):reject(Error('JPEG 인코딩 실패')),'image/jpeg',+$('quality').value));
  c.width=c.height=1;
  const name=e.file.name.replace(/\.[^.]+$/,'')+'_retouched.jpg';
  const a=document.createElement('a'),url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
}
async function exporting(all){
  if(!current||busy)return;busy=true;enable();
  try{
    const list=all?entries:[current];
    for(let i=0;i<list.length;i++){const e=list[i];status(`원본 크기 저장 중 ${i+1}/${list.length}…`);await new Promise(r=>setTimeout(r,50));if(all&&!e.faces)await detect(e);if(e.faces.length&&(!e.ai||e.aiStrength!==aiKey()))await runAI(e,!e.ai);await exportOne(e,{...values})}
    status('JPEG 저장 요청 완료 · 브라우저 다운로드를 확인하세요.');
  }catch(e){status('저장 실패: '+e.message+' · 메모리 부족 또는 모델 오류일 수 있습니다.')}
  finally{busy=false;enable();schedule()}
}
$('save').onclick=()=>exporting(false);$('batch').onclick=()=>exporting(true);

let prompt;
window.addEventListener('beforeinstallprompt',e=>{e.preventDefault();prompt=e;$('install').hidden=false});
$('install').onclick=async()=>{if(prompt){await prompt.prompt();prompt=null;$('install').hidden=true}};
if('serviceWorker'in navigator&&location.protocol!=='file:')navigator.serviceWorker.register('./sw.js').catch(console.warn);
window.__skin={render,AI};

$('selftest').onclick=async()=>{const b=$('selftest');b.disabled=true;try{await ensureAI();$('ailog').textContent+='자가진단 시작…\n';const r=await AI.selfTest();$('ailog').textContent+='자가진단 결과 '+JSON.stringify(r)+'\n';$('aiinfo').textContent+=' · 자가진단 '+(Object.values(r).every(x=>x.ok)?'통과':'실패')}catch(e){$('ailog').textContent+='오류 '+e.message+'\n'}finally{b.disabled=false}};

/* ---------- brush-size cursor (manual mode) ---------- */
// Mouse: the circle is the browser's own cursor image, so it keeps moving smoothly while the AI is busy.
// Touch / slider preview: a positioned circle.
const bc=$('brushCursor');let bcTimer;
function cursorCss(){
  const d=Math.max(4,Math.min(126,Math.round(+$('brush').value*2))),S=d+4,h=S/2;
  const svg=`<svg xmlns='http://www.w3.org/2000/svg' width='${S}' height='${S}'><circle cx='${h}' cy='${h}' r='${d/2}' fill='none' stroke='black' stroke-width='3' opacity='.7'/><circle cx='${h}' cy='${h}' r='${d/2}' fill='none' stroke='white' stroke-width='1.4'/><circle cx='${h}' cy='${h}' r='1.2' fill='white' stroke='black' stroke-width='.6'/></svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${Math.round(h)} ${Math.round(h)}, crosshair`;
}
function updateCursor(){stage.style.cursor=manual&&!spaceHeld?cursorCss():''}
function showBrush(x,y){const d=+$('brush').value*2;bc.style.width=bc.style.height=d+'px';bc.style.left=x+'px';bc.style.top=y+'px';bc.style.display='block'}
stage.addEventListener('pointerdown',e=>{if(manual&&current&&e.pointerType!=='mouse'){const p=local(e);showBrush(p.x,p.y);clearTimeout(bcTimer);bcTimer=setTimeout(()=>{bc.style.display='none'},600)}});
stage.addEventListener('pointermove',e=>{if(e.pointerType==='mouse')bc.style.display='none';else if(manual&&pointers.size===1){const p=local(e);showBrush(p.x,p.y)}});
$('brush').addEventListener('input',()=>{updateCursor();if(!manual)return;const r=stage.getBoundingClientRect();showBrush(r.width/2,r.height/2);clearTimeout(bcTimer);bcTimer=setTimeout(()=>{bc.style.display='none'},1200)});
$('heal').addEventListener('click',()=>{updateCursor();if(!manual)bc.style.display='none'});
addEventListener('keydown',e=>{if(e.code==='Space')updateCursor()});
addEventListener('keyup',e=>{if(e.code==='Space')updateCursor()});

/* ---------- brush tool bar (shown above the photo while the AI brush is on) ---------- */
function syncBrushBar(){$('brushbar').hidden=!manual;$('brushv').value=$('brush').value;$('smoothv').value=$('smoothAmt').value}
$('heal').addEventListener('click',()=>{syncBrushBar();if(manual&&innerWidth<=750)$('brushbar').scrollIntoView({block:'nearest',behavior:'smooth'})});
$('brushDone').onclick=()=>{if(manual)$('heal').click()};
$('brushUndo').onclick=()=>$('undo').click();
$('brush').addEventListener('input',syncBrushBar);
$('smoothAmt').addEventListener('input',syncBrushBar);
