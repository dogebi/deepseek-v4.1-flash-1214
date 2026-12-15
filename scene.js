// 검증된 텐서의 부피를 보존하며 장면 전환과 상호작용을 렌더링합니다.
(() => {
'use strict';
const {V3,matMul,perspective,lookAt,rgb,GLRenderer,CanvasRenderer}=window.TensorRenderer;
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),mix=(a,b,t)=>a+(b-a)*t;
class QwenScene {
 constructor(canvas,options){
  this.o=options;this.s=options.state;this.canvas=canvas;this.reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  try{if(new URLSearchParams(location.search).get('renderer')==='canvas')throw Error('Compatibility');this.renderer=new GLRenderer(canvas);}catch{const next=canvas.cloneNode();canvas.replaceWith(next);this.canvas=next;this.renderer=new CanvasRenderer(next);}
  this.camera={yaw:-.32,pitch:.24,distance:25,pan:[0,0,0]};this.goal={...this.camera,pan:[0,0,0]};this.items=new Map();this.targets=[];this.labels=[];this.paths=[];this.pointers=new Map();this.clock=0;this.last=performance.now();this.width=1;this.height=1;this.hover=null;
  this.labelRoot=document.querySelector('#labels');this.tooltip=document.createElement('div');this.tooltip.className='scene-tooltip';this.tooltip.hidden=true;this.canvas.parentElement.append(this.tooltip);
  this.bind();new ResizeObserver(()=>this.resize()).observe(this.canvas.parentElement);this.resize();
  this.tick=this.tick.bind(this);requestAnimationFrame(this.tick);
 }
 make(id,pos,size,bytes,color,meta={},style=0){return{id,pos,size,bytes,color:rgb(color),meta,style,glow:0};}
 cube(id,pos,bytes,color,meta={},style=0){const side=Math.cbrt(Math.max(bytes,0)/1e9);return this.make(id,pos,[side,side,side],bytes,color,meta,style);}
 base(key,ts){
  const {bytes,colorFor}=this.o,n=ts.reduce((a,t)=>a+bytes(t),0),mass=n/1e9;let pos,size;
  if(key.startsWith('L')){const i=Number(key.slice(1)),split=this.s.layout==='split';pos=[split?(i<20?-2.2:2.8):0,split?(i%20-9.5)*.47:(i-19.5)*.44,0];size=[2.4,mass/4.8,2];}
  else{pos=({ngram:[-6.8,-.4,0],vision:[-5.4,-5.1,0],input:[-2.2,-5.8,0],output:[2.8,5.9,0],mtp:[6.1,4.3,0],other:[6,-3.7,0]})[key]||[6,0,0];const side=Math.cbrt(mass);size=[side,side,side];}
  return this.make(key,pos,size,n,colorFor(key),{group:key,ts,label:this.o.groupLabel(key)},key==='ngram'?2:key==='vision'?3:0);
 }
 detail(key,ts){
  const {bytes,colors}=this.o,out=[];const local=ts.filter(t=>!(this.s.expertView&&t.category==='experts'));const floor=this.s.detailLayout==='floor';
  const lane=t=>['experts','shared'].includes(t.category)?1:0;
  const maxSide=Math.max(.16,...local.map(t=>Math.cbrt(bytes(t)/1e9))),gap=maxSide+.38,cols=floor?Math.min(4,Math.ceil(Math.sqrt(local.length))):2;
  const lists=[local.filter(t=>lane(t)===0),local.filter(t=>lane(t)===1)];
  for(const t of local){const i=local.indexOf(t),side=Math.cbrt(bytes(t)/1e9),l=lane(t),j=lists[l].indexOf(t);let pos;
   if(floor)pos=[(i%cols-(cols-1)/2)*gap,0,(Math.floor(i/cols)-(Math.ceil(local.length/cols)-1)/2)*gap];
   else pos=[(l-.5)*4,(lists[l].length-1)/2*.6-j*.6,0];
   if(this.s.expertView)pos[0]-=5;
   out.push(this.cube(key+':'+t.name,pos,bytes(t),colors[t.category]||this.o.colorFor(key),{group:key,ts:[t],label:t.name,tensor:t.name},t.category==='ngram'?2:0));
  }
  if(this.s.expertView){
   const banks=ts.filter(t=>t.category==='experts'),n=this.o.cfg.num_experts;
   if(banks.length&&banks.every(t=>t.shape[0]===n)){
    const expertBytes=banks.reduce((a,t)=>a+bytes(t),0)/n,side=Math.cbrt(expertBytes/1e9),spacing=side+.13;
    for(let i=0;i<n;i++){
     const pos=[2.8+(i%16-7.5)*spacing,(7.5-Math.floor(i/16))*spacing,0];
     if(i===this.s.expert){let offset=-side;
      for(const bank of banks){const parts=bank.name.includes('gate_up_proj')?['gate','up']:['down'];for(const part of parts){const b=bytes(bank)/n/parts.length,edge=Math.cbrt(b/1e9);out.push(this.cube(key+':expert:'+i+':'+part,[pos[0]+offset,pos[1],pos[2]+1.5],b,part==='gate'?'#e9b969':part==='up'?'#54d9c2':'#b595f0',{group:key,ts:[bank],tensor:bank.name,expert:i,part,label:'Expert '+i+' / '+part}));offset+=side;}}
     }else out.push(this.cube(key+':expert:'+i,pos,expertBytes,this.o.colors.experts,{group:key,ts:banks,expert:i,label:'Expert '+i}));
    }
   }
  }
  return out;
 }
 sync(fit=true){
  const {groups,bytes,categoryNames,colors}=this.o;this.paths=[];let boxes=[];
  if(this.s.tab==='architecture'){
   for(const [key,ts] of groups){const b=this.base(key,ts);
    if(key===this.s.selected){boxes.push(...this.detail(key,ts));continue;}
    if(this.s.selected){b.pos=[b.pos[0]*2,b.pos[1]*1.7,-11];b.color=b.color.map(c=>c*.23);b.meta.background=true;}
    boxes.push(b);
   }
  }else if(this.s.tab==='storage'){
   const cats=Object.keys(categoryNames).map(key=>({key,ts:this.o.data.tensors.filter(t=>t.category===key)})).filter(c=>c.ts.length).sort((a,b)=>b.ts.reduce((n,t)=>n+bytes(t),0)-a.ts.reduce((n,t)=>n+bytes(t),0));
   let x=0;for(const c of cats){const n=c.ts.reduce((a,t)=>a+bytes(t),0),side=Math.cbrt(n/1e9);boxes.push(this.cube('category:'+c.key,[x+side/2,side/2,0],n,colors[c.key]||colors.other,{ts:c.ts,label:categoryNames[c.key],category:c.key},c.key==='ngram'?2:0));x+=side+.7;}
   for(const b of boxes)b.pos[0]-=x/2;
  }else{
   const n=this.s.kvBytes||0;for(let i=0;i<10;i++)boxes.push(this.cube('kv:'+i,[(i-4.5)*.9,1,0],n/10,'#e9b969',{label:'L'+String(i*4+3).padStart(2,'0')+' / dense K,V',runtime:true}));
  }
  const previous=this.items,next=new Map();this.hover=null;
  for(const b of boxes){let old=previous.get(b.id);if(!old){const parent=previous.get(b.meta.group);const fragment=parent&&b.bytes>0?Math.cbrt(b.bytes/Math.max(1,parent.bytes)):1;old={...b,pos:parent?[...parent.pos]:[...b.pos],size:parent?parent.size.map(v=>v*fragment):[...b.size],bytes:b.bytes,color:[...b.color]};}
   if(!previous.has(b.id)&&b.id===b.meta.group){const parts=[...previous.values()].filter(p=>p.meta.group===b.id);if(parts.length)old.pos=b.pos.map((_,i)=>parts.reduce((n,p)=>n+p.pos[i]*p.bytes,0)/Math.max(1,parts.reduce((n,p)=>n+p.bytes,0)));}
   next.set(b.id,{...old,target:b,meta:b.meta,style:b.style});
  }
  this.items=next;this.targets=boxes;this.buildLabels();if(fit)this.fit();
 }
 buildLabels(){
  this.labels=[];
  for(const b of this.targets){if(b.meta.background)continue;
   if(this.s.tab==='architecture'&&!this.s.selected&&b.id.startsWith('L')&&Number(b.id.slice(1))%4!==3&&b.id!=='L0')continue;
   if(b.meta.expert!==undefined&&b.meta.part===undefined&&b.meta.expert%32!==0&&b.meta.expert!==this.s.expert)continue;
   this.labels.push({id:b.id,label:b.meta.label||b.id});
  }
  this.labelRoot.replaceChildren();this.leaders=document.createElementNS('http://www.w3.org/2000/svg','svg');this.leaders.classList.add('tensor-leaders');this.labelRoot.append(this.leaders);
  for(const l of this.labels){const b=this.items.get(l.id),node=document.createElement('button');node.type='button';node.className='tensor-label';node.textContent=this.o.tr(this.short(l.label));node.title=this.o.tr(l.label)+' · '+this.o.gb(b.target.bytes);node.setAttribute('aria-label',node.title);node.onclick=()=>this.choose(b);node.onpointerenter=()=>this.hover=b;node.onpointerleave=()=>this.hover=null;l.node=node;l.line=document.createElementNS('http://www.w3.org/2000/svg','path');this.leaders.append(l.line);this.labelRoot.append(node);}
 }
 short(name){return name.replace('model.language_model.','').replace('model.visual.','vision.').replace(/\.weight$/,'');}
 fit(){
  const selected=this.targets.filter(b=>!b.meta.background);if(!selected.length)return;
  const mn=[Infinity,Infinity,Infinity],mx=[-Infinity,-Infinity,-Infinity];for(const b of selected)for(let k=0;k<3;k++){mn[k]=Math.min(mn[k],b.pos[k]-b.size[k]/2);mx[k]=Math.max(mx[k],b.pos[k]+b.size[k]/2);}
  this.goal.pan=mn.map((v,i)=>(v+mx[i])/2);const aspect=this.width/Math.max(1,this.height),reserve=this.s.tab==='architecture'&&!this.s.selected?1.3:1.2;
  this.goal.distance=clamp(Math.max((mx[0]-mn[0]+2)/(2*Math.tan(Math.PI/8)*aspect),(mx[1]-mn[1]+2)/(2*Math.tan(Math.PI/8)),mx[2]-mn[2]+3)*reserve,7,150);
  this.goal.pitch=this.s.detailLayout==='floor'&&this.s.selected?.72:.24;this.goal.yaw=-.25;
 }
 resize(){const r=this.canvas.parentElement.getBoundingClientRect();if(r.width<1||r.height<1)return;this.width=r.width;this.height=r.height;this.renderer.resize(this.width,this.height);if(this.targets.length)this.fit();}
 project(p){if(!this.vp)return null;const m=this.vp,w=m[3]*p[0]+m[7]*p[1]+m[11]*p[2]+m[15];if(w<=0)return null;return[(m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12])/w*this.width/2+this.width/2,this.height/2-(m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13])/w*this.height/2,w];}
 choose(b){if(!b)return;if(b.meta.runtime)return;if(b.meta.category){this.o.inspectCategory(b.meta.category);return;}if(b.meta.expert!==undefined){this.o.selectExpert(b.meta.expert,b.meta.part?b.meta.tensor:null);return;}if(b.meta.tensor){this.o.inspectTensor(b.meta.tensor);return;}if(b.meta.group)this.o.selectGroup(b.meta.group);}
 pick(x,y){
  if(!this.eye)return null;const forward=V3.norm(V3.sub(this.camera.pan,this.eye)),right=V3.norm(V3.cross(forward,[0,1,0])),up=V3.cross(right,forward),tan=Math.tan(Math.PI/8),ray=V3.norm(V3.add(forward,V3.add(V3.scale(right,(2*x/this.width-1)*this.width/this.height*tan),V3.scale(up,(1-2*y/this.height)*tan))));let closest=Infinity,hit=null;
  for(const b of this.items.values()){if(b.meta.background)continue;let lo=0,hi=Infinity;for(let k=0;k<3;k++){const h=b.size[k]/2;if(Math.abs(ray[k])<1e-9){if(this.eye[k]<b.pos[k]-h||this.eye[k]>b.pos[k]+h){hi=-1;break;}}else{const a=(b.pos[k]-h-this.eye[k])/ray[k],c=(b.pos[k]+h-this.eye[k])/ray[k];lo=Math.max(lo,Math.min(a,c));hi=Math.min(hi,Math.max(a,c));}}if(hi>=lo&&lo<closest){closest=lo;hit=b;}}
  return hit;
 }
 pan(dx,dy){const scale=this.goal.distance*2*Math.tan(Math.PI/8)/this.height,y=this.goal.yaw,p=this.goal.pitch,right=[Math.cos(y),0,-Math.sin(y)],up=[-Math.sin(p)*Math.sin(y),Math.cos(p),-Math.sin(p)*Math.cos(y)];this.goal.pan=this.goal.pan.map((v,i)=>v-dx*scale*right[i]+dy*scale*up[i]);}
 bind(){
  const c=this.canvas;c.tabIndex=0;c.oncontextmenu=e=>e.preventDefault();c.ondblclick=()=>this.fit();
  c.onpointerdown=e=>{c.focus({preventScroll:true});c.setPointerCapture(e.pointerId);this.pointers.set(e.pointerId,[e.clientX,e.clientY]);this.drag={x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,pan:e.button!==0||e.shiftKey,moved:false};};
  c.onpointermove=e=>{const r=c.getBoundingClientRect();this.mouse=[e.clientX-r.left,e.clientY-r.top];if(!this.pointers.has(e.pointerId)){this.hover=this.pick(...this.mouse);return;}const old=[...this.pointers.values()];this.pointers.set(e.pointerId,[e.clientX,e.clientY]);const next=[...this.pointers.values()];if(next.length===2){const a=Math.hypot(old[0][0]-old[1][0],old[0][1]-old[1][1]),b=Math.hypot(next[0][0]-next[1][0],next[0][1]-next[1][1]);if(b>1)this.goal.distance=clamp(this.goal.distance*a/b,2,160);this.pan((next[0][0]+next[1][0]-old[0][0]-old[1][0])/2,(next[0][1]+next[1][1]-old[0][1]-old[1][1])/2);this.drag.moved=true;return;}
   if(!this.drag)return;const dx=e.clientX-this.drag.x,dy=e.clientY-this.drag.y;this.drag.moved||=Math.hypot(e.clientX-this.drag.startX,e.clientY-this.drag.startY)>4;if(this.drag.pan)this.pan(dx,dy);else{this.goal.yaw-=dx*.006;this.goal.pitch=clamp(this.goal.pitch+dy*.006,-1.3,1.3);}this.drag.x=e.clientX;this.drag.y=e.clientY;};
  c.onpointerup=e=>{this.pointers.delete(e.pointerId);if(!this.pointers.size){if(this.drag&&!this.drag.moved&&!this.drag.pan)this.choose(this.pick(...this.mouse||[e.offsetX,e.offsetY]));this.drag=null;}else if(this.drag)this.drag.moved=true;};c.onpointercancel=e=>{this.pointers.delete(e.pointerId);this.drag=null;};c.onpointerleave=()=>{if(!this.drag){this.mouse=null;this.hover=null;}};
  c.addEventListener('wheel',e=>{e.preventDefault();this.goal.distance=clamp(this.goal.distance*Math.exp(clamp(e.deltaY,-200,200)*.0013),2,160);},{passive:false});
  c.addEventListener('webglcontextlost',e=>{e.preventDefault();this.tooltip.hidden=false;this.tooltip.textContent=this.o.tr('Graphics context lost. Reload the page.');this.lost=true;});
 }
 curve(a,d,color,phase,lines,points,count=1){const c=rgb(color),control=[(a[0]+d[0])/2,a[1]+.5,Math.max(a[2],d[2])+1.2],at=t=>a.map((v,k)=>(1-t)*(1-t)*v+2*(1-t)*t*control[k]+t*t*d[k]);let prev=a;for(let i=1;i<=20;i++){const p=at(i/20);lines.push(...prev,...c,.2,...p,...c,.2);prev=p;}for(let j=0;j<count;j++)points.push(...at((this.clock*.25+phase+j/count)%1),...c,.9,7);}
 drawLabels(){
  const placed=[],detail=!!this.s.selected&&this.s.tab==='architecture';let selectedLabels=0;
  for(const l of this.labels){const b=this.items.get(l.id),p=this.project(b.pos),show=this.s.showLabels&&p&&p[0]>10&&p[0]<this.width-10&&p[1]>30&&p[1]<this.height-35;let visible=false;
   if(show){const w=Math.min(detail?235:190,this.width*.42),h=23;let x=clamp(p[0]+(detail?18:0)-w/2,6,this.width-w-6),y=p[1]+(detail?14:-23);
    if(!detail&&this.s.tab==='architecture'&&x<350&&y<160)y=160;
    for(let j=0;j<9&&placed.some(r=>x<r.x+r.w+4&&x+w+4>r.x&&y<r.y+r.h+3&&y+h+3>r.y);j++)y+=h+3;
    visible=y+h<this.height-32;if(visible){placed.push({x,y,w,h});l.node.style.left=x+'px';l.node.style.top=y+'px';l.node.style.maxWidth=w+'px';l.node.classList.toggle('hot',this.hover===b||this.s.tensor===b.meta.tensor);l.line.setAttribute('d',`M${p[0]},${p[1]} L${x+w/2},${y+h/2}`);l.line.setAttribute('stroke','#718eae');selectedLabels++;}
   }
   l.node.hidden=!visible;l.line.style.display=visible&&detail?'block':'none';
  }
  this.visibleLabels=selectedLabels;
 }
 tick(now){
  requestAnimationFrame(this.tick);if(this.lost)return;const dt=clamp((now-this.last)/1000,0,.05);this.last=now;if(document.hidden||now-(this.lastDraw||0)<(this.width<600?32:16))return;const elapsed=clamp((now-(this.lastDraw||now))/1000,0,.08);this.lastDraw=now;if(this.s.playing)this.clock+=elapsed*this.s.speed;this.o.advance(elapsed);
  const a=this.reduced?1:1-Math.exp(-elapsed*9);if(this.s.orbit&&!this.drag)this.goal.yaw+=elapsed*.12;for(const k of ['yaw','pitch','distance'])this.camera[k]=mix(this.camera[k],this.goal[k],a);this.camera.pan=this.camera.pan.map((v,i)=>mix(v,this.goal.pan[i],a));const c=this.camera,cp=Math.cos(c.pitch);this.eye=V3.add(c.pan,[Math.sin(c.yaw)*cp*c.distance,Math.sin(c.pitch)*c.distance,Math.cos(c.yaw)*cp*c.distance]);this.vp=matMul(perspective(Math.PI/4,this.width/this.height,.05,500),lookAt(this.eye,c.pan));
  const boxes=[];for(const b of this.items.values()){b.pos=b.pos.map((v,i)=>mix(v,b.target.pos[i],a));b.bytes=mix(b.bytes,b.target.bytes,a);b.size=b.size.map((v,i)=>mix(v,b.target.size[i],a));const volume=b.size.reduce((n,v)=>n*v,1);if(volume>0)b.size[1]*=b.bytes/1e9/volume;b.color=b.color.map((v,i)=>mix(v,b.target.color[i],a));b.glow=b===this.hover||this.s.tensor===b.meta.tensor?.8:b.meta.group==='L'+Math.floor(this.s.progress)?.65:0;if(this.s.activity==='training'&&this.s.phase===3)b.glow+=.2+.1*Math.sin(this.clock*4);boxes.push(b);}
  const lines=[],points=[];
  if(this.s.showLinks&&this.s.tab==='architecture'&&!this.s.selected){let keys=['input',...Array.from({length:40},(_,i)=>'L'+i),'output'];if(this.s.activity==='training'&&this.s.phase===2)keys.reverse();for(let i=1;i<keys.length;i++){const b=this.items.get(keys[i-1]),d=this.items.get(keys[i]);if(b&&d)this.curve(b.pos,d.pos,this.s.activity==='training'?'#e9b969':'#54d9c2',i*.043,lines,points,1);}for(const [from,to] of [['vision','input'],['ngram','L1'],...(this.s.phase===2&&this.s.activity==='inference'?[['L39','mtp']]:[])]){const b=this.items.get(from),d=this.items.get(to);if(b&&d)this.curve(b.pos,d.pos,'#e9b969',.2,lines,points,2);}}
  if(this.s.showLinks&&this.s.tab==='architecture'&&this.s.selected){const ts=boxes.filter(b=>!b.meta.background);for(let i=1;i<Math.min(ts.length,40);i++)this.curve(ts[i-1].pos,ts[i].pos,'#83a9ff',i*.1,lines,points,1);}
  if(this.s.tab==='storage'){for(let i=-12;i<=12;i+=2){lines.push(i,-.03,-5,.25,.35,.5,.25,i,-.03,5,.25,.35,.5,.25);lines.push(-12,-.03,i,.25,.35,.5,.25,12,-.03,i,.25,.35,.5,.25);}}
  if(this.s.tab==='kv'){const budget=this.o.cfg.indexer_budget||2048;for(let i=0;i<budget;i++){const chosen=(i+Math.floor(this.clock*4))%4===0;points.push((i%64-31.5)*.09,-.9-Math.floor(i/64)*.06,0,...rgb(chosen?'#54d9c2':'#40546e'),chosen?.8:.25,chosen?3:2);}}
  this.renderer.render(boxes,lines,points,this.vp,this.eye);this.drawLabels();
  if(this.mouse&&!this.drag)this.hover=this.pick(...this.mouse);if(!this.lost){const b=this.hover;this.tooltip.hidden=!b||!!this.drag;if(b&&this.mouse){this.tooltip.textContent=this.o.tr(this.short(b.meta.label||b.id))+' · '+this.o.gb(b.target.bytes)+(b.meta.part?' · '+this.o.tr('Visual slice / original tensor preserved'):'');this.tooltip.style.left=clamp(this.mouse[0]+12,8,Math.max(8,this.width-275))+'px';this.tooltip.style.top=clamp(this.mouse[1]+15,8,this.height-75)+'px';}}
  this.stats={boxes:boxes.length,points:points.length/8,lines:lines.length/14,visibleLabels:this.visibleLabels||0,totalBytes:boxes.reduce((n,b)=>n+b.target.bytes,0),maxVolumeError:Math.max(0,...boxes.map(b=>Math.abs(b.size.reduce((n,v)=>n*v,1)*1e9-b.bytes)/Math.max(1,b.bytes)))};
 }
 diagnostics(){return {...this.stats,camera:this.camera,targets:this.targets.map(b=>({id:b.id,pos:b.pos,bytes:b.bytes,group:b.meta.group,expert:b.meta.expert,part:b.meta.part})),positions:[...this.items.values()].map(b=>({id:b.id,pos:b.pos}))};}
}
window.QwenScene=QwenScene;
})();
