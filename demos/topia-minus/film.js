import {studio} from './sculpture.js'
const width=+new URLSearchParams(location.search).get('render')||1920
const film=document.querySelector('canvas'),W=1920,H=1080
film.width=width;film.height=width*9/16
const c=film.getContext('2d',{alpha:false}),rig=studio(width)
const pelican=new Image();pelican.src='brand/pelican.svg'
await Promise.all([pelican.decode(),document.fonts.load('400 80px Bodoni'),document.fonts.load('italic 400 80px Bodoni'),document.fonts.load('400 40px Plex')])
const {sin,cos,PI,exp,pow}=Math,black='#060812',ink='#0e1321',paper='#f7f8fc',ice='#b9f6ff',blue='#3645db',sky='#a8c2ff'
const clip=x=>Math.max(0,Math.min(1,x)),ease=x=>(x=clip(x),x*x*(3-2*x))
let t
const e=(a,b)=>ease((t-a)/(b-a)),range=(a,b,d=.22)=>e(a,a+d)*(1-e(b-d,b)),rise=(a,d=.6)=>1-pow(1-clip((t-a)/d),4)
function rect(x,y,w,h,color){c.fillStyle=color;c.fillRect(x,y,w,h)}
function fill(color){rect(0,0,W,H,color)}
function group(alpha,f){if(alpha<=0)return;c.save();c.globalAlpha*=alpha;f();c.restore()}
function glow(x,y,r,color,strength=1){
 group(strength,()=>{let g=c.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,color);g.addColorStop(1,'transparent');c.fillStyle=g;c.fillRect(x-r,y-r,r*2,r*2)})
}
function word(s,x,y,size,color=paper,style='',align='center',max=1800,spacing=0){
 c.font=style==='m'?size+'px Plex':(style==='i'?'italic ':'')+'475 '+size+'px Bodoni'
 c.textAlign=align;c.textBaseline='alphabetic';c.letterSpacing=spacing+'px'
 c.fillStyle=color;c.fillText(s,x,y,max);c.letterSpacing='0px'
}
function mono(s,x,y,n=30,col=ice,align='center',max=1800,sp=0){word(s,x,y,n,col,'m',align,max,sp)}
function title(s,x,y,n,a,col=paper,style='',align='center',max=1750){
 const p=rise(a,.75)
 group(p,()=>word(s,x,y+90*(1-p),n,col,style,align,max))
}
function tree(...a){c.drawImage(rig.tree(t,...a),0,0,W,H)}
function minus(x,y,w,h,col=paper){rect(x-w/2,y-h/2,w,h,col)}
function rule(x,y,x2,y2,col,w=2){c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.strokeStyle=col;c.lineWidth=w;c.stroke()}
function shade(left=true){
 const g=c.createLinearGradient(left?0:1920,0,left?1360:560,0)
 g.addColorStop(0,'#04060cff');g.addColorStop(.49,'#04060cee');g.addColorStop(.72,'#04060cba');g.addColorStop(1,'#04060c00')
 fill(g)
}
function check(x,y,a,color=ice){
 let p=rise(a,.48)
 rule(x,y,x+24*Math.min(1,3*p),y+25*Math.min(1,3*p),color,8)
 if(p>.333)rule(x+24,y+25,x+24+56*(p-.333)*1.5,y+25-62*(p-.333)*1.5,color,8)
}
function tag(s,x=104,y=104,col=sky){
 minus(x+28,y-10,56,4,col);mono(s,x+84,y,29,col,'left',1600,3)
}
function studioLight(p=1){fill('#04060c');glow(1320,540,1080,'#14265f',p);glow(1460,460,620,'#3357ab',.22*p)}
function opening(){
 if(t<5){
  const turn=e(.7,2.7),exit=e(4.44,5)
  fill('#000')
  group(e(.7,2.35),()=>{
   studioLight(.65)
   tree(2.32+4.4*turn-5.3*exit,.24*t+turn*1.9+.64*exit,-.55+.44*turn+.25*exit,.55*turn-.47*exit,.02)
   shade()
  })
  group(range(.06,1.69,.5),()=>{
   const x=960+e(.3,1.75)*350
   glow(x,540,285,'#99c9ff',.16)
   minus(960,540,242*rise(.14,1.05)+2050*e(1.02,1.59),3+5*e(.4,1.4))
  })
  group(1-e(4.32,4.67),()=>{
   title('How much of',99,389,112,1.53,paper,'','left')
   title('intelligence',94,551,156,1.68,ice,'i','left')
   title('can you take away?',101,702,99,1.88,paper,'','left')
  })
  group(e(4.8,5)*.78,()=>fill(black))
 }else if(t<10){
  const p=e(5,9.9)
  fill('#040612')
  group(.54,()=>tree(2.01+1.57*p,t*.22,-.33+.36*p,.25-.65*p,.22,0,0,.5))
  fill('#02061680')
  group(range(5,8.32,.34),()=>{
   let sc=1.09-.12*e(5,7.85)
   c.translate(960,540);c.scale(sc,sc)
   mono('THE ORIGINAL AI MODEL',0,-215,31,ice,'center',1500,6)
   word('55,500,000,000',0,56,216,paper,'','center',1680,-5)
   word('parameters',0,214,99,ice,'i')
  })
  group(range(8.18,10,.31),()=>{word('We folded branches',960,484,112,paper); word('of the neural network.',960,660,123,ice,'i')})
  group(e(9.6,10),()=>minus(960,540,1920*e(9.62,10),10))
 }else{
  studioLight()
  const p=e(10,11.84),out=e(13.69,14.35)
  tree(5.85+p*1.55-3.3*out,.85+.19*(t-10)+p*.65+out*.85,-.08+.35*p,-.08+p*.57,.01,p)
  group(e(10.1,11.16),()=>shade())
  group(1-e(10.08,10.7),()=>{glow(960,540,1000,'#4575ff',.54);minus(960,540,2100,15*(1-e(10,10.67)))})
  group(range(10.45,14.35,.3),()=>{
   tag('TOPIA MINUS   /   FIRST CUT')
   title('50%',231,575,313,10.52,paper,'','left');minus(163,474,117*rise(10.5,.38),15,ice)
   title('of expert weights',113,712,89,10.95,ice,'i','left')
   group(e(11.85,12.35),()=>mono('ZERO RETRAINING',119,841,38,paper,'left',900,5))
  })
 }
}
const code=['import json','M = 1000000009','a1, a2, a3 = 2, 2, 2','x0, x1, x2 = 3, 7, 7','N = 797064701641','','def mat_pow(A, p):','    R = [[1,0,0],[0,1,0],[0,0,1]]','    while p:','        if p & 1: R = mat_mul(R, A)','        A = mat_mul(A, A)','        p >>= 1','    return R']
function solver(){
 const pull=e(23.75,24.63)
 fill('#030510')
 c.save();c.translate(960,540);c.scale(1-.96*pull,1-.96*pull);c.translate(-960,-540)
 if(t<17.12){
  glow(960,540,1120,'#14255c',.75)
  tag('50% CUT   /   THE NUMBER PUZZLE')
  title('Add the last three numbers.',960,321,95,14.23)
  title('Then double the sum.',960,455,99,14.5,ice,'i')
  const values=[3,7,7,34,96,274]
  const x=i=>334+i*246
  const j=e(15.7,15.98)+e(16.29,16.57)
  for(let i=0;i<6;i++){
   let p=rise(i<3?14.25+i*.075:15.18+(i-3)*.59,.42)
   group(p,()=>word(String(values[i]),x(i),722+47*(1-p),121,i<3?paper:ice))
  }
  const a=x(j)-82,b=x(j+2)+82
  rule(a,774,b,774,sky,4);rule(a,752,a,774,sky,4);rule(b,752,b,774,sky,4)
  mono(['(3 + 7 + 7) × 2 = 34','(7 + 7 + 34) × 2 = 96','(7 + 34 + 96) × 2 = 274'][Math.round(j)],960,914,50,ice)
 }else if(t<19.7){
  glow(960,540,1100,'#182f86',.68)
  tag('50% CUT   /   THE NUMBER PUZZLE')
  word('What number is at step',960,341,106)
  const n=Math.round(797064701641*rise(17.12,.84))
  word(n.toLocaleString('en-US')+'?',960,610,182,ice,'','center',1660,-4)
  mono('3   7   7   34   96   274   808   …',960,796,56,paper)
  mono('Start at step 0. Take the remainder after division by 1,000,000,009.',960,942,33,sky)
  group(e(19.44,19.7),()=>rect(0,1080*(1-e(19.44,19.7)),1920,1080,paper))
 }else{
  fill(paper)
  group(1-e(24,24.6),()=>{
   tag('50% CUT   /   RECORDED RUN',102,111,blue)
   title('It wrote a Python program to skip ahead.',101,264,80,19.7,ink,'','left')
   for(let i=0;i<code.length;i++){
    const p=rise(19.7+i*.035,.55)
    group(p,()=>mono(code[i],108+110*(1-p),382+i*45,31,i===6?blue:ink,'left',805))
   }
   rule(965,332,965,332+601*rise(19.88), '#acb6cf')
   for(let [i,a,s] of [[0,20.48,'316,757,083'],[1,21.87,'499,728']]){
    const y=500+235*i
    group(e(a,a+.28),()=>{
     mono(i?'WE ASKED AGAIN · STEP 12':'STEP 797,064,701,641',1053,y-80,33,blue,'left',735,1)
     word(s,1046,y+46,107,ink,'','left',610)
     check(1710,y+4,a+.18,blue)
    })
   }
   group(e(22.3,22.73),()=>word('Both answers correct.',1051,925,71,blue,'i','left'))
  })
 }
 c.restore()
 if(t>=24){
  group(e(24,24.56),()=>fill('#030510'))
 }
}
function cut(){
 // Hold the lookup table long enough to read before the second cut.
 t=t<27.38?28+2.38*(t-24.38)/3:t+3

 studioLight(.52)
 if(t<30.38){
  group(1-e(29.5,30.38),()=>{
   for(let j=0;j<22;j++){
    const p=j/22, u=t-28, a=p*PI*2+u*.7
    const z=1/(1.7+cos(a)*.71)
    group(.18+z*.55,()=>{
     c.translate(960+(sin(a)*960+u*u*240)*z,540+(j-11)*65*z)
     c.rotate(-.48+u*.28+cos(a)*.25)
     mono('0.0183   −0.0360   0.9211   −0.1010   0.2617   −0.0064   0.3817   −0.1755   0.0213',0,0,37*z,sky)
    })
   }
  })
  fill('#03061699')
  group(range(28,30.38,.24),()=>{
   word('We removed the lookup table.',960,461,100,paper)
   word('20.5 billion weights.',960,673,133,ice,'i')
  })
 }else{
  let burst=e(30.58,32.72),pull=e(31.42,33.4)
  group(1-e(34.72,35),()=>{
   tree(4.65+pull*9.5,.55+(t-30.38)*.36+.85*burst,.2-.65*burst,.52-.52*pull,-.02-.16*pull,0,burst)
   group(1-pull,()=>shade())
   glow(1459-499*pull,529-86*pull,160+pull*170,'#476aff',.55*burst)
   glow(1459-499*pull,529-86*pull,33+pull*45,ice,.9*burst)
  })
  group(range(30.38,32.95,.21),()=>{
   tag('TOPIA MINUS   /   SECOND CUT')
   title('97%',222,564,323,30.38,paper,'','left');minus(154,463,117*rise(30.38,.35),15,ice)
   title('of expert weights',108,720,92,30.71,ice,'i','left')
   group(e(30.87,31.15),()=>mono('ZERO RETRAINING',117,842,35,paper,'left',900,5))
  })
  group(range(32.85,35,.18),()=>{
   word('55.5B',902,780,144,paper,'','right');word('~3B',1110,780,144,paper,'','left')
   rule(966,737,1056,737,ice,5);rule(1029,714,1056,737,ice,5);rule(1029,760,1056,737,ice,5)
   mono('ESTIMATED CORE  /  32K VOCABULARY',960,895,33,sky,'center',1550,3)
  })
 }
}
function cognition(){
 fill('#060912')
 glow(950,490,1080,'#152769',.51)
 if(t<34.22){
  tag('97% CUT   /   FACT RECALL')
  word('“What is the capital of Burkina Faso?”',960,355,85)
  title('“I don’t know …”',960,580,125,32.32,ice,'i')
  group(e(32.65,32.95),()=>word('It missed all four trivia questions.',960,844,77,paper))
 }else if(t<36.65){
  tag('97% CUT   /   SAME NUMBER PUZZLE   /   SEPARATE RUN')
  word('Same puzzle. This time, no Python.',960,371,90)
  mono('$ (2*3 + 2*2 + 2*3) mod 10',960,585,66,sky)
  title('It typed math the computer couldn’t run.',960,798,80,34.6,ice,'i')
 }else{
  tag(t<39?'97% CUT   /   COULD IT STILL REASON?':'97% CUT   /   IT FOUND THE CONTRADICTION')
  word('Can Gate 1 be open?',960,246,98)
  const gates=['OPEN','SHUT','OPEN','SHUT','SHUT']
  gates.forEach((s,i)=>{
   const x=300+330*i,p=rise(36.88+.46*i,.43),col=i===4?ice:sky
   group(p,()=>{
    if(i){
     rule(x-186,474,x-144,474,ice,4)
     rule(x-156,462,x-144,474,ice,4);rule(x-156,486,x-144,474,ice,4)
    }
    c.save();c.translate(x,474);c.scale(.72+.28*p,.72+.28*p)
    glow(0,40,231,i===4?'#296ad4':'#1c3793',.52)
    for(let n=5;n>=0;n--){
     const h=130+9*n,w=89+8*n
     group(1/(1+n*1.76),()=>{rect(-w,-h,w*2,h*2,col);rect(-w+4,-h+4,w*2-8,h*2-8,black)})
    }
    const w=s==='OPEN'?44:155
    const g=c.createLinearGradient(-79,0,-79+w,0);g.addColorStop(0,'#586ed6');g.addColorStop(1,i===4?ice:'#c0d2ff')
    const edge=s==='OPEN'?27:0
    c.beginPath();c.moveTo(-78,-119);c.lineTo(-78+w,-119+edge);c.lineTo(-78+w,119-edge);c.lineTo(-78,119);c.closePath();c.fillStyle=g;c.fill()
    if(edge){glow(41,100,96,'#4477ff',.65);rule(-25,119,79,119,ice,4)}
    c.restore()
    mono('GATE '+(i%4+1),x,682,32,col);mono(s,x,746,48,i===4?ice:paper)
   })
  })
  group(1-e(38.62,38.94),()=>word('Assume it’s open. Follow each rule.',960,925,79,ice,'i'))
  group(e(38.89,39.24),()=>{
   word('No. The same gate would be open and shut.',960,932,75,ice,'i')
   rule(300,787,1620,787,sky,2)
  })
 }
}
function fileSheet(x,y,name,v,a,angle=0){
 const p=rise(a,.57)
 group(p,()=>{
  c.translate(x,y+(1-p)*230);c.rotate(angle*(1-p))
  c.shadowColor='#07133542';c.shadowBlur=68;c.shadowOffsetY=24
  rect(-241,-226,482,452,'#ffffff')
  c.shadowColor='transparent'
  mono(name,0,-136,40,blue)
  rule(-184,-83,184,-83,'#b4bdd9',2)
  word(v,0,110,157,ink)
 })
}
function workspace(){
 const sw=e(40.98,41.39)
 fill('#080f22')
 rect(0,0,W,H*sw,paper)
 if(t<41.38){minus(960,H*sw,W,7,ice);return}
 tag('97% CUT   /   TOOL REPLAY   /   5 TURNS',102,106,blue)
 if(t<43.15){
  title('Add these two numbers and save the total.',960,312,83,41.32,ink)
  const p=e(42.76,43.15)
  group(1-p,()=>{
   fileSheet(657+p*303,656,'alpha.txt','318',41.39,-.18)
   fileSheet(1263-p*303,656,'beta.txt','429',41.57,.18)
  })
 }else if(t<46.05){
  const p=e(44.37,44.69)
  word('318 + 429',892,635,177,ink,'','right',762)
  minus(1000,551,90,8,ink);minus(1000,599,90,8,ink)
  group(1-p,()=>{
   word('559',1084,640,196,'#6c7281','','left')
   rule(1073,584,1073+369*e(43.69,43.97),584,blue,9)
   title('It got the sum wrong.',960,328,81,43.15,ink,'i')
  })
  group(p,()=>{
   word('747',1084,640,196,blue,'','left')
   word('It used a calculator.',960,328,91,ink,'i')
   mono('calc("318 + 429")',960,818,49,blue)
  })
  minus(1498,659,69,10,(t*2%1)<.66?blue:paper)
 }else{
  const r=e(46.96,47.45),delta=Math.sin(PI*r)
  group(1-delta,()=>fileSheet(569,559,'total.txt','747',46.03,-.11))
  group(delta,()=>minus(569,559,482,5,blue))
  title('Saved 747.',939,450,116,46.07,ink,'','left')
  title('Read it back.',939,609,106,47.08,ink,'','left')
  title('Verified.',939,772,126,47.65,blue,'i','left')
  check(1507,726,47.96,blue)
  group(e(48.71,49),()=>{rect(0,540-540*e(48.71,49),1920,1080*e(48.71,49),black)})
 }
}
function manual(){
 fill(black);glow(960,610,1050,'#122665',.56)
 tag('97% CUT   /   ANOTHER TASK')
 word('Which log file has the most errors?',960,257,88,paper)
 group(1-e(51,51.35),()=>{
  title('It couldn’t find the folder.',960,528,92,49.2,ice,'i')
  title('So it asked for help.',960,682,86,49.86,paper)
  mono('help("shell")',960,860,51,sky)
 })
 const q=rise(51,.82)
 group(q*(1-e(53.84,54.25)),()=>{
  for(const side of [-1,1]){
   c.save()
   c.translate(960+side*6,550)
   c.transform(side*q,.2*(1-q),0,1,0,0)
   let g=c.createLinearGradient(0,0,710,0)
   g.addColorStop(0,'#b9c5df');g.addColorStop(.13,'#ffffff');g.addColorStop(1,'#e2e8f6')
   rect(0,-240,710,480,g)
   c.restore()
   group(e(51.24,51.54),()=>{
    const x=960+side*360*q
    word(side<0?'Search':'Count',x,546,111,ink,'i')
    mono(side<0?'help("man:grep")':'help("man:wc")',x,655,41,blue)
   })
  }
  
  title('It opened the manuals for both tools.',960,950,81,51.41)
 })
}
const tv=document.createElement('canvas');tv.width=1280;tv.height=720
const view=tv.getContext('2d')
function ending(){
 t-=.8
 fill('#050814')
 if(t<56.86){
  const v=e(53.39,54.01)
  group(v,()=>{
   glow(960,590,1040,'#223c88',.7)
   view.fillStyle='#030711';view.fillRect(0,0,1280,720)
   view.drawImage(rig.tree(t,6.83,.29*t,.32,0,0,0,1),0,0,1280,720)
   const g=view.createRadialGradient(640,360,5,640,360,260)
   g.addColorStop(0,'#ecffff');g.addColorStop(.13,'#507fffbb');g.addColorStop(1,'#163ee000')
   view.fillStyle=g;view.fillRect(0,0,1280,720)
   c.drawImage(rig.laptop(t,tv),0,0,W,H)
  })
  group(range(53.48,56.02,.19),()=>{
   const g=c.createLinearGradient(0,720,0,1080);g.addColorStop(0,'#05081400');g.addColorStop(.6,'#050814ef');g.addColorStop(1,'#050814')
   rect(0,720,W,360,g)
   word('A companion build runs offline on a Mac.',960,976,68,paper,'i')
  })
  group(e(56.53,56.72),()=>fill(paper))
 }else fill(paper)
 if(t>=56.59){
  group(e(56.66,57.04),()=>{
   c.drawImage(pelican,864,192,192,192)
   word('Topia',942,606,172,ink,'','right')
   word('Minus',986,606,172,ink,'i','left')
   title('For those who own themselves.',960,795,78,57.12,ink,'i')
  })
 }
}
function shot(){
 if(t<14.35)opening()
 else if(t<24.38)solver()
 else if(t<32)cut()
 else if(t<41)cognition()
 else if(t<49)workspace()
 else if(t<54.25)manual()
 else ending()
}
window.renderAt=s=>{t=s;c.setTransform(width/W,0,0,width/W,0,0);c.save();shot();c.restore()}
window.ready=true
if(!location.search.includes('render')){
 const audio=document.querySelector('audio')
 renderAt(2.6)
 document.onclick=()=>{if(audio.paused){audio.play();requestAnimationFrame(loop)}else audio.pause()}
 function loop(){renderAt(audio.currentTime);if(!audio.paused)requestAnimationFrame(loop)}
}
