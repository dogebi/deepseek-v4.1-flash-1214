// 텐서 지도를 WebGL2 또는 Canvas로 렌더링합니다.
// Adapted from LLMViz by netsin (MIT); see LICENSE-RENDERER.
(()=>{
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x)),lerp=(a,b,t)=>a+(b-a)*t;
class CanvasRenderer{
 constructor(canvas){this.canvas=canvas;this.ctx=canvas.getContext('2d',{alpha:true});if(!this.ctx)throw Error('Neither WebGL2 nor Canvas2D is available in this browser.');this.software=true;}
 resize(w,h){this.dpr=Math.min(devicePixelRatio||1,1.6);this.w=w;this.h=h;this.canvas.width=Math.max(1,Math.round(w*this.dpr));this.canvas.height=Math.max(1,Math.round(h*this.dpr));}
 render(boxes,lines,points,vp,eye){const ctx=this.ctx,dpr=this.dpr,W=this.w,H=this.h;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);const project=p=>{let x=p[0],y=p[1],z=p[2],w=vp[3]*x+vp[7]*y+vp[11]*z+vp[15];if(w<=.01)return null;return [(vp[0]*x+vp[4]*y+vp[8]*z+vp[12])/w*W/2+W/2,H/2-(vp[1]*x+vp[5]*y+vp[9]*z+vp[13])/w*H/2,w];},css=(c,a=1)=>'rgba('+c.map(v=>Math.round(clamp(v,0,1)*255)).join(',')+','+a+')';
 ctx.lineWidth=.8;ctx.lineJoin='round';ctx.lineCap='round';
 // Flow links sit behind weight solids; they do not represent stored mass.
 for(let i=0;i<lines.length;i+=14){let a=project(lines.slice(i,i+3)),b=project(lines.slice(i+7,i+10));if(!a||!b)continue;ctx.strokeStyle=css(lines.slice(i+3,i+6),lines[i+6]);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();}
 const F=[{n:[0,1,0],c:[3,2,6,7],light:.82},{n:[0,-1,0],c:[0,4,5,1],light:.34},{n:[1,0,0],c:[1,5,6,2],light:.42},{n:[-1,0,0],c:[0,3,7,4],light:.60},{n:[0,0,1],c:[4,7,6,5],light:.64},{n:[0,0,-1],c:[0,1,2,3],light:.38}];
 const signs=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],polys=[];
 for(const box of boxes){let corners=signs.map(s=>box.pos.map((v,i)=>v+s[i]*box.size[i]/2)),screen=corners.map(project),view=V3.sub(eye,box.pos);if(screen.some(p=>!p))continue;
  for(const f of F){if(V3.dot(f.n,view)<=0)continue;let coords=f.c.map(i=>screen[i]),depth=f.c.reduce((a,i)=>a+screen[i][2],0)/4;let color=box.color.map(v=>v*(f.light+(box.glow||0)*.55));polys.push({coords,depth,color,edge:box.color,style:box.style,top:f.n[1]!==0});}
 }
 polys.sort((a,b)=>b.depth-a.depth);
 for(const p of polys){let c=p.coords;if(c.every(v=>v[0]<-20)||c.every(v=>v[0]>W+20)||c.every(v=>v[1]<-20)||c.every(v=>v[1]>H+20))continue;let xmin=Math.min(...c.map(v=>v[0])),xmax=Math.max(...c.map(v=>v[0])),ymin=Math.min(...c.map(v=>v[1])),ymax=Math.max(...c.map(v=>v[1]));let grad=ctx.createLinearGradient(xmin,ymin,xmax,ymax+.1);grad.addColorStop(0,css(p.color.map(v=>v*1.15)));grad.addColorStop(1,css(p.color.map(v=>v*.83)));ctx.fillStyle=grad;ctx.strokeStyle=css(p.edge,.63);ctx.lineWidth=.55;ctx.beginPath();ctx.moveTo(c[0][0],c[0][1]);for(let j=1;j<4;j++)ctx.lineTo(c[j][0],c[j][1]);ctx.closePath();ctx.fill();ctx.stroke();
  if(p.style===2&&!p.top&&xmax-xmin>25&&ymax-ymin>20){ctx.save();ctx.clip();ctx.strokeStyle=css(p.edge,.22);ctx.lineWidth=.6;for(let k=1;k<24;k++){let t=k/24;ctx.beginPath();ctx.moveTo(lerp(c[0][0],c[1][0],t),lerp(c[0][1],c[1][1],t));ctx.lineTo(lerp(c[3][0],c[2][0],t),lerp(c[3][1],c[2][1],t));ctx.stroke();}ctx.restore();}
 }
 ctx.globalCompositeOperation='lighter';for(let i=0;i<points.length;i+=8){let p=project(points.slice(i,i+3));if(!p||p[0]<0||p[0]>W||p[1]<0||p[1]>H)continue;let r=points[i+7]*.5,c=points.slice(i+3,i+6),a=points[i+6];if(r<2.2){ctx.fillStyle=css(c,a*.65);ctx.beginPath();ctx.arc(p[0],p[1],r*.6,0,Math.PI*2);ctx.fill();}else{let gr=ctx.createRadialGradient(p[0],p[1],0,p[0],p[1],r);gr.addColorStop(0,css(c,a));gr.addColorStop(.32,css(c,a*.55));gr.addColorStop(1,css(c,0));ctx.fillStyle=gr;ctx.fillRect(p[0]-r,p[1]-r,r*2,r*2);}}ctx.globalCompositeOperation='source-over';
 }
 dispose(){}
}


// ---------- engine.js ----------
/* Small, self-contained instanced WebGL2 renderer. There are no CDN requests.
   A camera-only zoom changes projection, never the byte-to-volume conversion. */
const VOLUME_UNIT=1e9;
const V3={add:(a,b)=>a.map((v,i)=>v+b[i]),sub:(a,b)=>a.map((v,i)=>v-b[i]),scale:(a,s)=>a.map(v=>v*s),dot:(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),cross:(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm:a=>{let l=Math.hypot(...a)||1;return a.map(v=>v/l);}};
function matMul(a,b){let o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return o;}
function perspective(f,aspect,n,far){let s=1/Math.tan(f/2);return new Float32Array([s/aspect,0,0,0,0,s,0,0,0,0,(far+n)/(n-far),-1,0,0,2*far*n/(n-far),0]);}
function lookAt(eye,target){const z=V3.norm(V3.sub(eye,target)),x=V3.norm(V3.cross([0,1,0],z)),y=V3.cross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-V3.dot(x,eye),-V3.dot(y,eye),-V3.dot(z,eye),1]);}
const rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16)/255);
const mixCol=(a,b,t)=>a.map((x,i)=>lerp(x,b[i],t));
function cubic(a,b,c,d,t){const u=1-t;return a.map((x,i)=>u*u*u*x+3*u*u*t*b[i]+3*u*t*t*c[i]+t*t*t*d[i]);}
const VS=`#version 300 es
precision highp float;
layout(location=0) in vec3 position;layout(location=1) in vec3 normal;
layout(location=2) in vec3 offset;layout(location=3) in vec3 size;
layout(location=4) in vec3 color;layout(location=5) in float glow;layout(location=6) in float style;
uniform mat4 vp;uniform vec3 eye;
out vec3 vN;out vec3 vColor;out vec3 vLocal;out vec3 vWorld;out float vGlow;out float vStyle;
void main(){vN=normal;vColor=color;vLocal=position;vGlow=glow;vStyle=style;vWorld=offset+position*size;gl_Position=vp*vec4(vWorld,1.);}`;
const FS=`#version 300 es
precision highp float;
in vec3 vN;in vec3 vColor;in vec3 vLocal;in vec3 vWorld;in float vGlow;in float vStyle;
uniform vec3 eye;out vec4 outColor;
void main(){vec3 n=normalize(vN);vec3 light=normalize(vec3(-.4,.8,.7));float diffuse=max(dot(n,light),0.);
vec3 viewDir=normalize(eye-vWorld);float rim=pow(1.-max(dot(n,viewDir),0.),3.);
vec2 uv=abs(n.y)>.5?vLocal.xz:abs(n.x)>.5?vLocal.zy:vLocal.xy;
vec2 border=.5-abs(uv);float ed=1.-smoothstep(0.,max(fwidth(uv.x),fwidth(uv.y))*1.3+.004,min(border.x,border.y));
float sheen=pow(max(dot(reflect(-light,n),viewDir),0.),40.);
vec3 c=vColor*(.37+.55*diffuse)+vColor*(vGlow*.65+rim*.12)+vec3(.21)*sheen;
c=mix(c,vColor*(1.05+vGlow*.7),ed*.72);
if(vStyle>1.5&&vStyle<2.5){float stripe=step(.96,fract((uv.x+.5)*24.));c+=vColor*stripe*.10;}
if(vStyle>2.5&&vStyle<3.5){float stripe=step(.93,fract((uv.y+.5)*16.));c+=vColor*stripe*.10;}
outColor=vec4(c,1.);}`;
const LINE_VS=`#version 300 es
precision highp float;layout(location=0) in vec3 p;layout(location=1) in vec4 c;uniform mat4 vp;out vec4 vc;void main(){gl_Position=vp*vec4(p,1.);vc=c;}`;
const LINE_FS=`#version 300 es
precision highp float;in vec4 vc;out vec4 outColor;void main(){outColor=vc;}`;
const POINT_VS=`#version 300 es
precision highp float;layout(location=0) in vec3 p;layout(location=1) in vec4 c;layout(location=2) in float size;uniform mat4 vp;uniform float dpr;out vec4 vc;void main(){gl_Position=vp*vec4(p,1.);gl_PointSize=size*dpr;vc=c;}`;
const POINT_FS=`#version 300 es
precision highp float;in vec4 vc;out vec4 outColor;void main(){float r=length(gl_PointCoord-.5)*2.;if(r>1.)discard;float a=exp(-r*r*5.)*(1.-smoothstep(.65,1.,r));outColor=vec4(vc.rgb,vc.a*a);}`;
class GLRenderer{
 constructor(canvas){
  this.canvas=canvas;const gl=this.gl=canvas.getContext('webgl2',{antialias:true,alpha:true,preserveDrawingBuffer:true,powerPreference:'high-performance'});if(!gl)throw Error('WebGL 2 is unavailable. Enable hardware acceleration or try a recent desktop browser.');
  this.resources=[];this.cubeP=this.program(VS,FS);this.lineP=this.program(LINE_VS,LINE_FS);this.pointP=this.program(POINT_VS,POINT_FS);
  const verts=[];const faces=[[[1,0,0],[[.5,-.5,-.5],[.5,.5,-.5],[.5,.5,.5],[.5,-.5,.5]]],[[-1,0,0],[[-.5,-.5,.5],[-.5,.5,.5],[-.5,.5,-.5],[-.5,-.5,-.5]]],[[0,1,0],[[-.5,.5,.5],[.5,.5,.5],[.5,.5,-.5],[-.5,.5,-.5]]],[[0,-1,0],[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,-.5,.5],[-.5,-.5,.5]]],[[0,0,1],[[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5],[-.5,-.5,.5]]],[[0,0,-1],[[-.5,-.5,-.5],[-.5,.5,-.5],[.5,.5,-.5],[.5,-.5,-.5]]]];
  faces.forEach(([n,vs])=>[0,1,2,0,2,3].forEach(i=>verts.push(...vs[i],...n)));
  this.cubeVAO=gl.createVertexArray();gl.bindVertexArray(this.cubeVAO);this.geo=this.buffer();gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(verts),gl.STATIC_DRAW);this.attr(0,3,24,0);this.attr(1,3,24,12);
  this.instances=this.buffer();for(const [loc,n,off] of [[2,3,0],[3,3,12],[4,3,24],[5,1,36],[6,1,40]]){this.attr(loc,n,44,off);gl.vertexAttribDivisor(loc,1);}
  this.lineVAO=gl.createVertexArray();gl.bindVertexArray(this.lineVAO);this.lines=this.buffer();this.attr(0,3,28,0);this.attr(1,4,28,12);
  this.pointVAO=gl.createVertexArray();gl.bindVertexArray(this.pointVAO);this.points=this.buffer();this.attr(0,3,32,0);this.attr(1,4,32,12);this.attr(2,1,32,28);gl.bindVertexArray(null);
 }
 buffer(){const b=this.gl.createBuffer();this.gl.bindBuffer(this.gl.ARRAY_BUFFER,b);this.resources.push(b);return b;}
 attr(i,n,stride,offset){const g=this.gl;g.enableVertexAttribArray(i);g.vertexAttribPointer(i,n,g.FLOAT,false,stride,offset);}
 program(v,f){const g=this.gl;let p=g.createProgram();for(const [type,s] of [[g.VERTEX_SHADER,v],[g.FRAGMENT_SHADER,f]]){let sh=g.createShader(type);g.shaderSource(sh,s);g.compileShader(sh);if(!g.getShaderParameter(sh,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(sh));g.attachShader(p,sh);g.deleteShader(sh);}g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw Error(g.getProgramInfoLog(p));return p;}
 resize(w,h){this.dpr=Math.min(devicePixelRatio||1,2);this.canvas.width=Math.max(1,Math.round(w*this.dpr));this.canvas.height=Math.max(1,Math.round(h*this.dpr));this.gl.viewport(0,0,this.canvas.width,this.canvas.height);}
 render(boxes,lines,points,vp,eye){
  const g=this.gl;g.clearColor(0,0,0,0);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);g.enable(g.DEPTH_TEST);g.disable(g.CULL_FACE);g.disable(g.BLEND);g.depthMask(true);
  const data=new Float32Array(boxes.length*11);boxes.forEach((b,i)=>data.set([...b.pos,...b.size,...b.color,b.glow||0,b.style||0],i*11));
  g.useProgram(this.cubeP);g.uniformMatrix4fv(g.getUniformLocation(this.cubeP,'vp'),false,vp);g.uniform3fv(g.getUniformLocation(this.cubeP,'eye'),eye);g.bindVertexArray(this.cubeVAO);g.bindBuffer(g.ARRAY_BUFFER,this.instances);g.bufferData(g.ARRAY_BUFFER,data,g.DYNAMIC_DRAW);g.drawArraysInstanced(g.TRIANGLES,0,36,boxes.length);
  g.enable(g.BLEND);g.blendFunc(g.SRC_ALPHA,g.ONE_MINUS_SRC_ALPHA);g.depthMask(false);
  if(lines.length){g.useProgram(this.lineP);g.uniformMatrix4fv(g.getUniformLocation(this.lineP,'vp'),false,vp);g.bindVertexArray(this.lineVAO);g.bindBuffer(g.ARRAY_BUFFER,this.lines);g.bufferData(g.ARRAY_BUFFER,new Float32Array(lines),g.DYNAMIC_DRAW);g.drawArrays(g.LINES,0,lines.length/7);}
  if(points.length){g.blendFunc(g.SRC_ALPHA,g.ONE);g.useProgram(this.pointP);g.uniformMatrix4fv(g.getUniformLocation(this.pointP,'vp'),false,vp);g.uniform1f(g.getUniformLocation(this.pointP,'dpr'),this.dpr);g.bindVertexArray(this.pointVAO);g.bindBuffer(g.ARRAY_BUFFER,this.points);g.bufferData(g.ARRAY_BUFFER,new Float32Array(points),g.DYNAMIC_DRAW);g.drawArrays(g.POINTS,0,points.length/8);}
  g.depthMask(true);g.bindVertexArray(null);
 }
 dispose(){const g=this.gl;this.resources.forEach(b=>g.deleteBuffer(b));[this.cubeP,this.lineP,this.pointP].forEach(p=>g.deleteProgram(p));[this.cubeVAO,this.lineVAO,this.pointVAO].forEach(v=>g.deleteVertexArray(v));}
}

window.TensorRenderer={CanvasRenderer,GLRenderer,V3,matMul,perspective,lookAt,rgb};
})();
