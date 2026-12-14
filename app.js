import * as AI from './ai-engine.js?v=8';
import {findFaces} from './faces.js?v=8';
const $=id=>document.getElementById(id), cv=$('canvas'), ov=$('overlay'), stage=$('stage');let showMask=true;
const definitions=[
  ['blemish','AI 잡티 제거',60],
  ['retouch','AI 피부 보정',70]
];
const defaults=()=>Object.fromEntries(definitions.map(([k])=>[k,0]));
const recommended=()=>Object.fromEntries(definitions.map(([k,,n])=>[k,n]));
let values=recommended(), entries=[], current=null, modelPromise, generation=0, timer, original=false, manual=false, busy=false, previewMax=1400;

for(const [key,name] of definitions){
  const label=document.createElement('label');label.className='control';
  label.innerHTML=`<span>${name}<output id="out-${key}">${values[key]}</output></span><input id="${key}" type="range" min="0" max="100" value="${values[key]}">`;
  $('controls').append(label);
  $(key).addEventListener('input',()=>{values[key]=+$(key).value;$('out-'+key).value=values[key];if(key!=='blemish')schedule()});
  if(key==='blemish')$(key).addEventListener('change',()=>{if(!current||!current.ai||busy)return;busy=true;enable();runAI(current,false).catch(e=>status('AI 모델 오류: '+e.message)).finally(()=>{busy=false;enable();schedule();drawOverlay()})});
}
function sync(){for(const [k] of definitions){$(k).value=values[k];$('out-'+k).value=values[k]}}
function status(s){$('status').textContent=s}
function enable(){for(const id of ['compare','heal','undo','zoom','zoomIn','zoomOut','showMask','showBlem','auto','detect','reset','save','batch'])$(id).disabled=!current||busy}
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
async function load(entry){
  if(entry.img)return entry.img;
  const url=URL.createObjectURL(entry.file),im=new Image();
  try{im.src=url;await im.decode();entry.img=im;return im}finally{URL.revokeObjectURL(url)}
}
async function detect(entry){
  const im=await load(entry);
  entry.faces=findFaces(await model(),im,l=>{const el=$('ailog');if(el)el.textContent+=l+'\n'});
  return entry.faces;
}

const oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const holes=[[33,160,158,133,153,144],[362,385,387,263,373,380],[70,63,105,66,107,55,65,52,53,46],[336,296,334,293,300,276,283,282,295,285],[61,40,37,0,267,270,291,321,314,17,84,91],[98,97,2,326,327,294,278,4,48]];
function poly(g,face,ids,w,h,x,y){g.beginPath();ids.forEach((id,i)=>{const p=face[id];if(i)g.lineTo(p.x*w-x,p.y*h-y);else g.moveTo(p.x*w-x,p.y*h-y)});g.closePath();g.fill()}

function heal(g,p,w,h){
  const x=Math.round(p.x*w),y=Math.round(p.y*h),r=Math.max(2,Math.round(p.r*Math.max(w,h))),sx=Math.max(0,x-r*2),sy=Math.max(0,y-r*2),sw=Math.min(w-sx,r*4+1),sh=Math.min(h-sy,r*4+1);
  if(sw<2||sh<2)return;
  const im=g.getImageData(sx,sy,sw,sh),d=im.data;let sum=[0,0,0],n=0;
  for(let j=0;j<sh;j++)for(let i=0;i<sw;i++){const dist=Math.hypot(sx+i-x,sy+j-y);if(dist>=r*1.1&&dist<=r*1.8){const z=(j*sw+i)*4;for(let k=0;k<3;k++)sum[k]+=d[z+k];n++}}
  if(!n)return;
  for(let j=0;j<sh;j++)for(let i=0;i<sw;i++){const dist=Math.hypot(sx+i-x,sy+j-y);if(dist>r)continue;const a=clamp((1-dist/r)*2,0,1)*.93,z=(j*sw+i)*4;for(let k=0;k<3;k++)d[z+k]=d[z+k]*(1-a)+sum[k]/n*a}
  g.putImageData(im,sx,sy);
}
function render(entry,target,max,v,raw=false){
  const im=entry.img,s=Math.min(1,max/Math.max(im.naturalWidth,im.naturalHeight)),w=Math.round(im.naturalWidth*s),h=Math.round(im.naturalHeight*s);
  target.width=w;target.height=h;
  const g=target.getContext('2d',{willReadFrequently:true});g.drawImage(im,0,0,w,h);
  if(!raw){
    if(entry.ai)for(const r of entry.ai)AI.composite(g,r,s,{blemish:v.blemish>0,degree:v.retouch/100});
    for(const p of entry.points)heal(g,p,w,h);
  }
  return s;
}
/* ---------- AI pipeline ---------- */
let aiReady=false;
AI.setHandlers({onLog:l=>{const el=$('ailog');if(el){el.textContent+=l+'\n';el.scrollTop=1e9}},onProgress:(k,f)=>status(`AI 모델 준비 중 (${({detection:'잡티 검출',inpainting:'잡티 복원',generator:'피부 보정'})[k]}) ${Math.round(f*100)}% · 최초 1회 약 260MB를 받아 기기에 저장합니다`)});
async function ensureAI(){
  if(aiReady)return;
  await AI.init();aiReady=true;
  $('aiinfo').textContent=`엔진: ONNX Runtime Web ${AI.ORT_VERSION} · ${AI.info().ep==='webgpu'?'WebGPU (GPU 가속)':'WASM (CPU)'}${AI.info().lowMemory?' · 저메모리 모드':''}`;
}
// analyze = run the detection model; strength changes only re-run inpainting + generator
async function runAI(entry,analyze){
  if(!entry.faces||!entry.faces.length){entry.ai=null;return}
  await ensureAI();
  const t=performance.now();
  if(analyze||!entry.ai){
    entry.ai=[];
    for(let i=0;i<entry.faces.length;i++){status(`AI 잡티 검출 중… 얼굴 ${i+1}/${entry.faces.length}`);entry.ai.push(await AI.analyzeFace(entry.img,{landmarks:entry.faces[i]},{localMax:AI.info().lowMemory?1024:2048}))}
  }
  for(let i=0;i<entry.ai.length;i++){status(`AI 잡티 복원·피부 보정 중… 얼굴 ${i+1}/${entry.ai.length}`);await AI.inpaintAndRetouch(entry.ai[i],values.blemish/100)}
  entry.aiStrength=values.blemish;
  const px=entry.ai.reduce((a,r)=>a+r.maskCount,0);
  status(`AI 보정 완료 · 얼굴 ${entry.ai.length}명 · 잡티 ${px.toLocaleString()}px 검출 · ${((performance.now()-t)/1000).toFixed(1)}초 (${AI.info().ep==='webgpu'?'GPU':'CPU'})`);
}
function schedule(){
  clearTimeout(timer);
  timer=setTimeout(()=>{if(current&&!busy){try{render(current,cv,previewMax,values,original)}catch(e){status('미리보기 오류: '+e.message)}drawOverlay()}},100);
}

/* ---------- detected-face overlay ---------- */
function drawOverlay(){
  const faces=current&&current.faces||[];
  ov.hidden=!(showMask||showBlem)||!faces.length||cv.hidden;if(ov.hidden)return;
  const w=1200,h=Math.round(w*cv.height/cv.width);ov.width=w;ov.height=h;
  const g=ov.getContext('2d');g.clearRect(0,0,w,h);
  const lw=Math.max(1.5,w/500);
  if(showBlem&&current.ai){const sc=w/current.img.naturalWidth;for(const r of current.ai)AI.drawMask(g,r,sc)}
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
let showBlem=false;
$('showBlem').onclick=()=>{showBlem=!showBlem;$('showBlem').textContent=showBlem?'잡티 마스크 숨기기':'잡티 마스크 표시';drawOverlay()};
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
  const want=Math.min(Math.max(n.w,n.h),shown>2200?3200:shown>1400?2200:1400);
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
stage.addEventListener('pointerdown',e=>{
  if(!current||cv.hidden)return;
  stage.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId,local(e));
  if(pointers.size===1)gesture={start:local(e),moved:false,last:local(e)};
  else{gesture={pinch:true,moved:true};}
  stage.classList.add('dragging');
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
    if(gesture&&!gesture.moved&&!gesture.pinch&&manual&&!busy&&!original){
      const rect=cv.getBoundingClientRect();
      const x=(e.clientX-rect.left)/rect.width,y=(e.clientY-rect.top)/rect.height;
      if(x>=0&&x<=1&&y>=0&&y<=1){current.points.push({x,y,r:+$('brush').value/Math.max(rect.width,rect.height)});schedule()}
    }
    gesture=null;stage.classList.remove('dragging');
  }else if(pointers.size===1){const p=[...pointers.values()][0];gesture={start:p,last:p,moved:true}}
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
    if(!e.faces)await detect(e);if(token!==generation)return;
    drawOverlay();
    if(!e.faces.length){status('얼굴을 찾지 못했습니다. AI 보정은 얼굴이 인식된 사진에만 적용됩니다. 수동 잡티 제거는 가능합니다.');return}
    status(`${e.faces.length}명 얼굴 인식 · AI 준비 중…`);
    try{if(!e.ai||e.aiStrength!==values.blemish)await runAI(e,!e.ai)}
    catch(err){if(token===generation){e.ai=null;status('AI 모델 오류: '+err.message+' · 보정이 적용되지 않았습니다. 아래 AI 진단에서 확인하세요.');$('aidebug').open=true}}
  }catch(err){if(token===generation)status('얼굴 인식 실패: '+err.message+' · 수동 보정은 가능합니다.')}
  finally{if(token===generation){busy=false;enable();schedule()}}
}
$('input').onchange=()=>{const files=[...$('input').files];if(!files.length||busy)return;entries=files.map(file=>({file,points:[],faces:null,img:null,ai:null}));select(entries[0]);$('input').value=''};
$('auto').onclick=async()=>{const reblem=values.blemish!==recommended().blemish;values=recommended();sync();if(reblem&&current&&current.ai&&!busy){busy=true;enable();try{await runAI(current,false)}catch(e){status('AI 모델 오류: '+e.message)}finally{busy=false;enable()}}schedule()};
$('reset').onclick=()=>{values=defaults();current.points=[];sync();schedule()};
$('detect').onclick=()=>{current.faces=null;current.ai=null;select(current)};
$('compare').onclick=()=>{original=!original;$('compare').textContent=original?'보정 보기':'원본 보기';schedule()};
$('heal').onclick=()=>{
  manual=!manual;stage.classList.toggle('manual',manual);
  $('heal').textContent=manual?'수동 모드 종료':'수동 잡티 제거';
  if(manual&&original){original=false;$('compare').textContent='원본 보기';schedule()}
};
$('undo').onclick=()=>{current.points.pop();schedule()};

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
    for(let i=0;i<list.length;i++){const e=list[i];status(`원본 크기 저장 중 ${i+1}/${list.length}…`);await new Promise(r=>setTimeout(r,50));if(all&&!e.faces)await detect(e);if(e.faces.length&&(!e.ai||e.aiStrength!==values.blemish))await runAI(e,!e.ai);await exportOne(e,{...values})}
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
const bc=$('brushCursor');let bcTimer;
function showBrush(x,y){const d=+$('brush').value*2;bc.style.width=bc.style.height=d+'px';bc.style.left=x+'px';bc.style.top=y+'px';bc.style.display='block'}
stage.addEventListener('pointermove',e=>{if(!manual||!current||cv.hidden){bc.style.display='none';return}const p=local(e);showBrush(p.x,p.y)});
stage.addEventListener('pointerleave',()=>{bc.style.display='none'});
stage.addEventListener('pointerdown',e=>{if(manual&&current){const p=local(e);showBrush(p.x,p.y)}});
$('brush').addEventListener('input',()=>{if(!manual)return;const r=stage.getBoundingClientRect();showBrush(r.width/2,r.height/2);clearTimeout(bcTimer);bcTimer=setTimeout(()=>{bc.style.display='none'},1200)});
$('heal').addEventListener('click',()=>{if(!manual)bc.style.display='none'});
