import * as T from './vendor/three.module.min.js'
const {sin,cos,PI,pow}=Math
const vec=(...a)=>new T.Vector3(...a), y=vec(0,1,0)
const ease=x=>(x=T.MathUtils.clamp(x,0,1),x*x*(3-2*x))
const lerp=T.MathUtils.lerp
let seed=473
const rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296)
export function studio(width){
 const gl=new T.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true})
 gl.setSize(width,width*9/16,false)
 const scene=new T.Scene(), camera=new T.PerspectiveCamera(36,16/9,.02,100)
 const sculpture=new T.Group()
 scene.add(sculpture)
 // Analytic strip lights reflected in chrome. The cobalt ribs use the same light rig.
 const silver=new T.ShaderMaterial({
 vertexShader:`
 varying vec3 n,v;varying float c;
 void main(){mat3 m=mat3(instanceMatrix);
 n=normalize(normalMatrix*m*(normal/vec3(dot(m[0],m[0]),dot(m[1],m[1]),dot(m[2],m[2]))));
 vec4 p=modelViewMatrix*instanceMatrix*vec4(position,1.);
 c=instanceColor.r; v=-p.xyz;gl_Position=projectionMatrix*p;}`,
 fragmentShader:`
 varying vec3 n,v; varying float c;
 void main(){
 vec3 N=normalize(n),V=normalize(v),R=reflect(-V,N);
 float f=pow(1.-abs(dot(N,V)),3.);
 float a=dot(R,normalize(vec3(.38,.9,.19)));
 float strip=smoothstep(.21,.24,a)*(1.-smoothstep(.32,.73,a));
 float q=dot(R,normalize(vec3(.92,-.18,-.28)));
 float side=smoothstep(.72,.76,q)*(1.-smoothstep(.77,.94,q));
 float key=smoothstep(.79,.83,a);
 float lower=smoothstep(.76,.85,-a);
 vec3 light=vec3(.035,.051,.09)+vec3(.16,.19,.26)*(.5+.5*N.y)+
 vec3(.95,.98,1.)*(strip*.85+side+key)+vec3(.22,.45,.97)*lower+vec3(.53,.75,.99)*f;
 light+=vec3(.16,.24,.55)*pow(max(0.,-R.x),4.);
 if(c<.4)light=light*vec3(.24,.37,.95)+vec3(.025,.05,.18)+vec3(.3,.5,.9)*f;
 if(c>.9)light=vec3(.76,.96,1.);
 gl_FragColor=vec4(light,1.);
 }`})
 const branches=[]
 const dummy=new T.Object3D()
 // 128 binary trees growing from a Fibonacci lattice. Each joint folds toward its parent.
 for(let i=0;i<128;i++){
  const h=1-(i+.5)/64,r=Math.sqrt(1-h*h),phi=i*2.399963
  const axis=vec(r*cos(phi),h,r*sin(phi))
  const right=vec().crossVectors(axis,y).normalize(), up=vec().crossVectors(axis,right)
  const len=.85+.3*rand(),spin=rand()*6.28
  function grow(p,d,l,rad,depth,phase){
   const end=p.clone().addScaledVector(d,l),mid=p.clone().lerp(end,.5)
   branches.push({i,mid,axis,d,depth,rad,l,spin,phase,rot:new T.Quaternion().setFromUnitVectors(y,d),tone:rand()<.18?.15:.7})
   if(!depth)return
   for(let k of [-1,1]){
    const turn=phase+.92*depth
    const delta=right.clone().multiplyScalar(cos(turn)).addScaledVector(up,sin(turn))
    const nd=d.clone().addScaledVector(delta,k*(.32+rand()*.6)).addScaledVector(axis,.3).normalize()
    grow(end,nd,l*(.60+.21*rand()),rad*.69,depth-1,phase+k*.72)
   }
  }
  grow(axis.clone().multiplyScalar(.24),axis.clone().addScaledVector(right,.25).normalize(),len*.56,.039,4,spin)
 }
 const stems=new T.InstancedMesh(new T.CylinderGeometry(.64,1,1,8,1),silver,branches.length)
 const buds=new T.InstancedMesh(new T.OctahedronGeometry(1,0),silver,branches.length)
 for(const mesh of [stems,buds]){mesh.frustumCulled=false;sculpture.add(mesh)}
 let j=0
 branches.forEach((b,i)=>{
  stems.setColorAt(i,new T.Color(b.tone,0,0))
  if(b.depth===0)buds.setColorAt(j++,new T.Color(i%7?.65:1,0,0))
 })
 const center=new T.Mesh(new T.IcosahedronGeometry(.26,2),new T.MeshStandardMaterial({color:0x849dff,emissive:0x193789,metalness:.38,roughness:.29,flatShading:true}))
 sculpture.add(center)
 const point=new T.PointLight(0xb9cfff,16), sun=new T.DirectionalLight(0xffffff,3)
 point.position.set(1,3,3);sun.position.set(-3,6,3)
 scene.add(point,sun,new T.AmbientLight(0xadc4ff,1.1))
 function tree(t,dist,angle,roll,x=0,h=0,cut=0,shatter=0,tilt=.24){
  sculpture.visible=true
  computer.visible=false
  sculpture.rotation.set(tilt,angle,roll,'ZXY')
  groupPos(sculpture,x,h,dist)
  camera.position.set(0,0,dist);camera.lookAt(0,0,0)
  let k=0
  for(const [i,b] of branches.entries()){
   const shrink=(b.i%2)?ease((cut-.22*(b.axis.y+1)-.04*(4-b.depth))/.40):0
   const burst=(b.i%32===0)?0:ease((shatter-.16*(b.axis.y+1)-.06*b.depth)/.44)
   const s=(1-shrink*.998)*(1-burst*.999)
   const pos=dummy.position.copy(b.mid).multiplyScalar(1-shrink*.92)
   pos.addScaledVector(b.axis,burst*(4+3*sin(b.spin))+burst*b.depth*.36)
   pos.x+=burst*cos(b.phase)*1.6;pos.y+=burst*sin(b.phase)*1.6
   dummy.quaternion.copy(b.rot)
   if(shrink+burst>0)dummy.rotateZ(shrink*1.6+burst*6)
   dummy.scale.set(b.rad*s,b.l*1.04*s,b.rad*s)
   dummy.updateMatrix(); stems.setMatrixAt(i,dummy.matrix)
   if(b.depth===0){
    dummy.position.addScaledVector(b.d,b.l*.5*s)
    dummy.scale.set(.021*s,.068*s,.021*s)
    dummy.updateMatrix();buds.setMatrixAt(k++,dummy.matrix)
   }
  }
  buds.count=k;stems.instanceMatrix.needsUpdate=buds.instanceMatrix.needsUpdate=true
  gl.render(scene,camera)
  return gl.domElement
 }
 function groupPos(obj,x,h,d){obj.position.set(x*d*.5776,-h*d*.325,0)}
 const computer=new T.Group();scene.add(computer)
 function box(parent,w,h,d,x,y,z,color,metal=.16){
  const mat=typeof color==='number'?new T.MeshStandardMaterial({color,roughness:.29,metalness:metal}):color
  const m=new T.Mesh(new T.BoxGeometry(w,h,d),mat)
  m.position.set(x,y,z);parent.add(m);return m
 }
 const body=0xadb6c6
 box(computer,5,.105,3,0,0,0,body)
 box(computer,4.97,.038,2.96,0,-.063,0,0x54596b)
 box(computer,4.55,.021,1.52,0,.056,-.52,0x555c68)
 box(computer,1.87,.018,1.02,0,.055,.87,0x9098aa)
 box(computer,1.85,.019,1.,0,.056,.87,body)
 const rows=['1234567890-+=','QWERTYUIOP[]|','ASDFGHJKL:;<>','ZXCVBNM,./?!↑','⌃⌥⌘    ⌘⌥←↓→ ']
 let minus
 for(let i=0;i<5;i++)for(let j=0;j<13;j++){
  const x=(j-6)*.345,z=-1.105+i*.295
  if(i===4&&j>3&&j<7)continue
  const key=box(computer,(i===4&&j===3)?1.348:.319,.062,.267,(i===4&&j===3)?x+.515:x,.089,z,0x10121b)
  const cv=document.createElement('canvas');cv.width=cv.height=96
  const ct=cv.getContext('2d');ct.fillStyle='#11141d';ct.fillRect(0,0,96,96);ct.fillStyle='#fff';ct.font='34px Arial';ct.textAlign='center';ct.fillText(rows[i][j],48,60)
  if(i===0&&j===10){minus=key;ct.fillStyle='#3645db';ct.fillRect(0,0,96,96);ct.fillStyle='white';ct.fillRect(28,45,40,6)}
  const tex=new T.CanvasTexture(cv);tex.colorSpace=T.SRGBColorSpace
  const face=new T.Mesh(new T.PlaneGeometry(key.geometry.parameters.width*.97,.26),new T.MeshBasicMaterial({map:tex}))
  face.rotation.x=-PI/2;face.position.y=.032;key.add(face)
 }
 const lid=new T.Group();lid.position.set(0,.05,-1.44);lid.rotation.x=-.18;computer.add(lid)
 box(lid,5,3.02,.074,0,1.51,0,body)
 box(lid,4.965,2.985,.016,0,1.51,.043,0x04050a)
 const panel=new T.Mesh(new T.PlaneGeometry(4.75,2.672),new T.MeshBasicMaterial())
 panel.position.set(0,1.57,.054);lid.add(panel)
 let tx
 function laptop(t,screen){
  sculpture.visible=false;computer.visible=true
  if(!tx){tx=new T.CanvasTexture(screen);tx.colorSpace=T.SRGBColorSpace;panel.material.map=tx;panel.material.needsUpdate=true}
  tx.needsUpdate=true
  const u=ease((t-54)/1.32),v=ease((t-55.42)/1.3)
  const key=minus.position
  camera.position.set(lerp(-2.45*u,key.x,v),lerp(1.73+u*1.9,.52,v),lerp(2.29+u*4.4,key.z+.015,v))
  camera.lookAt(lerp(0,key.x,v),lerp(1.58-.48*u,key.y,v),lerp(-1.67+u*1.18,key.z,v))
  gl.render(scene,camera)
  return gl.domElement
 }
 return {tree,laptop}
}
