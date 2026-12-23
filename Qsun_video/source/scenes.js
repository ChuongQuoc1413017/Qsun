// Introduction video of Qsun: seek(t) draws the frame at t seconds. All numbers come from data.js (results of Qsun).
const X = document.getElementById('c').getContext('2d'), W = 1920, H = 1080
const NAVY='#14243D', NIGHT='#0E1A2E', BLUE='#2F6DB5', MID='#4F77A0', PALE='#CCD9E8', GREY='#5B6776', LINE='#C9D1DB', WHITE='#FFFFFF', ORANGE='#E07A10', AMBER='#F0A020', PEACH='#FCE6CC'
const SANS='"Avenir Next", "Helvetica Neue", Arial', MONO='Menlo, monospace'
const S = [0, 7.5, 17.5, 35, 50, 62.5, 77.5, 92.5, 155, 170, 182.5, 195, 205, 215, 225]   // start of each scene (bars of 2.5 s), end
const cl = (x,a=0,b=1) => Math.min(b,Math.max(a,x)), lerp=(a,b,u)=>a+(b-a)*u
const E = (t,a,d=.7) => 1-Math.pow(1-cl((t-a)/d),3)           // ease out
const IO = (t,a,d) => { const u=cl((t-a)/d); return u*u*(3-2*u) }
function text(s,x,y,size,color,o={}) {
  X.save(); X.globalAlpha*=o.a??1; X.font=`${o.w??500} ${size}px ${o.mono?MONO:SANS}`; X.fillStyle=color; X.textAlign=o.al??'left'; X.textBaseline='alphabetic'
  if (o.ls) X.letterSpacing=o.ls+'px'; X.fillText(s,x,y); const w=X.measureText(s).width; X.restore(); return w }
const rise=(s,x,y,size,color,t,a,o={})=>{ const u=E(t,a,.8); if(u>0) text(s,x,y+(1-u)*26,size,color,{...o,a:u*(o.a??1)}) }
const line=(x1,y1,x2,y2,c,w=3)=>{X.strokeStyle=c;X.lineWidth=w;X.beginPath();X.moveTo(x1,y1);X.lineTo(x2,y2);X.stroke()}
const disc=(x,y,r,c)=>{X.fillStyle=c;X.beginPath();X.arc(x,y,Math.max(0,r),0,7);X.fill()}
const poly=(pts,c,w)=>{X.strokeStyle=c;X.lineWidth=w;X.lineJoin='round';X.beginPath();pts.forEach((p,i)=>i?X.lineTo(...p):X.moveTo(...p));X.stroke()}
const bg=c=>{X.fillStyle=c;X.fillRect(0,0,W,H)}
const fade=(a,f)=>{ if(a<=0) return; X.save(); X.globalAlpha*=a; f(); X.restore() }

const says=(L,t,x,y,size,c,o={})=>L.forEach(([a,s],i)=>{ const b=L[i+1]?.[0]??1e9; if(t>=a&&t<b) fade(cl((b-t)/.25),()=>rise(s,x,y,size,c,t,a,o)) })   // one line that changes with time
const title1=(s,t,c=NAVY)=>rise(s,120,170,76,c,t,.1,{w:700})
const code=(L,x,y,size,t,a,dy)=>L.forEach((s,i)=>fade(E(t,a+.12*i,.5),()=>codeLine(s,x,y+i*(dy??size*1.75),size)))

// the logo of docs/_static/logo.svg, drawn in time u: 0..1
function logo(cx,cy,size,u) {
  const k=size/64; X.save(); X.translate(cx,cy); X.scale(k,k); X.lineCap='round'
  disc(0,0,4.5*E(u,0,.2),AMBER)
  const r=IO(u,.12,.42); X.strokeStyle=ORANGE; X.lineWidth=6
  if(r>0){ X.lineCap='butt'; X.beginPath(); X.arc(0,0,15.5,Math.PI/4,Math.PI/4+2*Math.PI*r); X.stroke(); X.lineCap='round' }
  const q=E(u,.5,.2); if(q>0) line(4,4,4+17*q,4+17*q,ORANGE,6)
  for(let i=1;i<8;i++){ const v=E(u,.55+.04*i,.17); if(v<=0) continue
    const a=Math.PI/4*(i+1), d=i%2; const r0=d?23:23, r1=d?29:29                  // clockwise from the tail
    line(r0*Math.cos(a),r0*Math.sin(a),lerp(r0,r1,v)*Math.cos(a),lerp(r0,r1,v)*Math.sin(a),AMBER,4) }
  X.restore() }

// 1. title
function title(t) { bg(NIGHT)
  const g=X.createRadialGradient(960,400,40,960,400,900); g.addColorStop(0,`rgba(240,160,32,${.20*E(t,.8,3)})`); g.addColorStop(1,'rgba(240,160,32,0)'); X.fillStyle=g; X.fillRect(0,0,W,H)
  logo(960,370,340,cl(t/2.6))
  rise('Qsun',960,730,170,WHITE,t,2.0,{al:'center',w:700})
  rise('A quantum computer you can run in Python',960,830,50,'#D5DEEA',t,2.9,{al:'center'}) }

// what a quantum virtual machine does
const MEM=[[10,'16 KB'],[20,'16 MB'],[30,'16 GB'],[40,'16 TB']]
function idea(t) { bg(WHITE); title1('A quantum computer, simulated on yours',t)
  const n=cl(Math.floor((t-.8)/.42),1,10), c=2**Math.ceil(n/2), rows=2**Math.floor(n/2), z=560, s=z/32, x0=120, y0=300
  for(let i=0;i<1024;i++) { const cx=i%32, cy=Math.floor(i/32), on=cx<c&&cy<rows, nw=on&&(n%2?cx>=c/2:cy>=rows/2)&&n>1; X.fillStyle=on?(nw&&(t-.8)%.42<.2&&n<10?'#FFC766':AMBER):'#EEF1F5'; X.fillRect(x0+cx*s+1.5,y0+cy*s+1.5,s-3,s-3) }
  rise(n+(n>1?' qubits':' qubit'),x0,945,54,NAVY,t,.5,{w:700}); rise((2**n).toLocaleString('en')+' complex numbers',x0,1000,36,GREY,t,.6)
  rise('Each extra qubit doubles the list',800,340,46,NAVY,t,1.4,{w:700}); rise('of numbers that describes the state.',800,398,46,NAVY,t,1.5,{w:700})
  rise('Qsun keeps this list in a NumPy array and',800,480,38,GREY,t,3.2); rise('every gate updates it, exactly.',800,530,38,GREY,t,3.3)
  MEM.forEach(([k,m],i)=>{ const y=660+i*76, a=5+i*.45; rise(k+' qubits',800,y,42,NAVY,t,a,{w:600}); rise(m,1240,y,42,i<3?NAVY:ORANGE,t,a+.1,{w:700,al:'right'}); if(i>1) rise(i==2?'about the limit of a laptop':'more than any laptop has',1290,y,34,GREY,t,a+.3) }) }

// 2. circuit
const CODE=[['from Qsun.Qcircuit import Qubit',.7],['from Qsun.Qgates import H, CNOT',1.2],['from Qsun.Qmeas import measure_all',1.7],['',0],
 ['circuit = Qubit(3)',2.6],['H(circuit, 0)',4.2],['CNOT(circuit, 0, 1)',6.1],['CNOT(circuit, 1, 2)',7.7],['',0],['measure_all(circuit, 1000)',9.6]]
function codeLine(s,x,y,size) { const re=/(#.*)|(from|import|lambda)\b|([A-Za-z_]+)(?=\()|(\d+)|[^\w]+|\w+/g; let m,cx=x
  while((m=re.exec(s))) cx+=text(m[0],cx,y,size,m[1]?'#5F6F80':m[2]?BLUE:m[3]?'#B85F08':m[4]?'#1E7F6B':NAVY,{mono:1,w:400}); return cx }
function gate(x,y,s,r,c,u) { if(u<=0) return; X.save(); X.translate(x,y); X.scale(u,u); X.fillStyle=c; X.fillRect(-r,-r,2*r,2*r); text(s,0,r*.36,r*1.05,WHITE,{al:'center',w:600}); X.restore() }
function cnot(x,y1,y2,u,c,k=1) { if(u<=0) return; line(x,y1,x,lerp(y1,y2,u),c,5*k); disc(x,y1,12*k*u,c); if(u>.6){ const v=(u-.6)/.4; X.strokeStyle=c; X.lineWidth=5*k
    X.fillStyle=WHITE; X.beginPath(); X.arc(x,y2,25*k*v,0,7); X.fill(); X.stroke(); line(x-25*k*v,y2,x+25*k*v,y2,c,5*k); line(x,y2-25*k*v,x,y2+25*k*v,c,5*k) } }
function circuit(t) { bg(WHITE)
  title1('Write a circuit in a few lines',t)
  says([[2.7,'Three qubits start in the state 0.'],[4.3,'H puts qubit 0 in 0 and 1 at the same time.'],[6.3,'CNOT links qubit 1 to qubit 0.'],[7.9,'A second CNOT links qubit 2.'],[9.9,'Measure 1,000 times: always 000 or 111. The qubits are entangled.']],t,120,238,38,GREY)
  rise('26 gates, and import and export with OpenQASM 2 and 3',120,985,36,NAVY,t,13.6,{w:600})
  let caret=null
  CODE.forEach(([s,a],i)=>{ if(!s||t<a) return; const y=345+i*60, n=Math.floor((t-a)*52); const x=codeLine(s.slice(0,n),120,y,33); caret=[x,y] })
  if(caret&&(t%1<.55||t<10.4)) { X.fillStyle=ORANGE; X.fillRect(caret[0]+4,caret[1]-29,4,38) }
  const x0=1120,x1=1800,ys=[330,440,550]
  ys.forEach((y,i)=>{ const u=E(t,2.95+.12*i,.9); if(u>0){ line(x0,y,lerp(x0,x1,u),y,LINE,4); text('0',x0-34,y+13,38,GREY,{al:'center',a:u}) } })
  gate(1240,ys[0],'H',36,ORANGE,E(t,4.6,.5)); cnot(1400,ys[0],ys[1],E(t,6.6,.7),NAVY); cnot(1560,ys[1],ys[2],E(t,8.2,.7),NAVY)
  const m=E(t,10.2,.5); ys.forEach(y=>{ if(m>0){ X.fillStyle=WHITE; X.globalAlpha=m; X.fillRect(1684,y-34,72,68); X.strokeStyle=NAVY; X.lineWidth=4; X.strokeRect(1684,y-34,72,68)
    X.beginPath(); X.arc(1720,y+16,21,Math.PI,0); X.stroke(); line(1720,y+16,1736,y-14,NAVY,4); X.globalAlpha=1 } })
  const h=E(t,10.4,.6); fade(h,()=>{ const by=880; line(x0-30,by,x1,by,LINE,3); const g=IO(t,10.6,2)
    for(let i=0;i<8;i++){ const b=i.toString(2).padStart(3,'0'), n=(D.ghz[b]||0)*g, x=x0+10+i*88; X.fillStyle=ORANGE; X.fillRect(x-24,by-n*.42,48,n*.42)
      text(b,x,by+42,28,D.ghz[b]?NAVY:GREY,{al:'center',w:D.ghz[b]?700:500}); if(D.ghz[b]) text(Math.round(n),x,by-n*.42-14,30,NAVY,{al:'center',w:600}) } })
}

// noise
function noise(t) { bg(WHITE); title1('Add the noise of a real device',t)
  says([[.6,'The density matrix of the same circuit, without errors.'],[3,'Now every gate may fail: the state fades and errors appear.'],[8.2,'Measure at 1, 2 and 3 times the noise, and extrapolate back to zero.']],t,120,238,38,GREY)
  const N=D.noise, z=lerp(IO(t,3.2,4.2)*(N.p.length-1),4,IO(t,8.4,.8)), i=Math.min(N.p.length-2,Math.floor(z)), u=z-i, x0=190, y0=330, s=66, a=E(t,.5,.8)
  fade(a,()=>{ for(let j=0;j<8;j++){ const b=j.toString(2).padStart(3,'0'); text(b,x0-14,y0+j*s+43,26,GREY,{al:'right'}); text(b,x0+j*s+33,y0+8*s+36,26,GREY,{al:'center'}); for(let k=0;k<8;k++){ const v=lerp(N.M[i][j][k],N.M[i+1][j][k],u), w=Math.pow(cl(v/.5),.55); X.fillStyle='#EEF1F5'; X.fillRect(x0+k*s+2,y0+j*s+2,s-4,s-4); X.globalAlpha=a*w; X.fillStyle=ORANGE; X.fillRect(x0+k*s+2,y0+j*s+2,s-4,s-4); X.globalAlpha=a } } })
  rise('Error per gate: '+(lerp(N.p[i],N.p[i+1],u)*100).toFixed(1)+'%',x0,965,38,NAVY,t,3,{w:600})
  const B={x:960,y:350,w:840,h:480}, f=1-IO(t,8,.4)
  fade(E(t,2.6,.6)*f,()=>{ const px=p=>B.x+p/.15*B.w, py=v=>B.y+B.h*(1-(v-.5)/.5); line(B.x,B.y+B.h,B.x+B.w,B.y+B.h,LINE,3); [.5,.75,1].forEach(v=>{ line(B.x,py(v),B.x+B.w,py(v),LINE,v==.5?3:1.5); text(v*100+'%',B.x-14,py(v)+9,26,GREY,{al:'right'}) }); [0,5,10,15].forEach(v=>text(v+'%',px(v/100),B.y+B.h+38,26,GREY,{al:'center'}))
    text('fidelity with the ideal state',B.x,B.y-28,30,NAVY,{w:600}); text('error per gate',B.x+B.w,B.y+B.h+78,28,GREY,{al:'right'}); const P=N.p.slice(0,i+1).map((p,k)=>[px(p),py(N.F[k])]), c=[px(lerp(N.p[i],N.p[i+1],u)),py(lerp(N.F[i],N.F[i+1],u))]; poly([...P,c],ORANGE,7); disc(...c,13,ORANGE) })
  fade(E(t,8.4,.6),()=>{ const Z=D.zne, px=k=>B.x+60+k/3*(B.w-120), py=v=>B.y+B.h*(1-(v-.75)/.3); line(B.x,B.y+B.h,B.x+B.w,B.y+B.h,LINE,3); X.setLineDash([12,9]); line(B.x,py(1),B.x+B.w,py(1),NAVY,2.5); X.setLineDash([]); text('exact value: 1',B.x+B.w,py(1)-16,28,NAVY,{al:'right'})
    text('correlation of qubits 0 and 1',B.x,B.y-28,30,NAVY,{w:600}); [0,1,2,3].forEach(k=>text(k?k+'×':'0',px(k),B.y+B.h+38,26,GREY,{al:'center'})); text('noise level',B.x+B.w,B.y+B.h+78,28,GREY,{al:'right'})
    Z.values.forEach((v,k)=>{ const e=E(t,8.9+.4*k,.4); disc(px(k+1),py(v),14*e,MID); if(e>.5) text(v.toFixed(2),px(k+1)+(k<2?0:-6),py(v)+52,30,NAVY,{al:'center',a:e}) })
    const g=IO(t,10.3,1.1), [a1,a2,a3]=Z.values, L=x=>a1*(x-2)*(x-3)/2-a2*(x-1)*(x-3)+a3*(x-1)*(x-2)/2; if(g>0){ X.setLineDash([4,10]); poly(Array.from({length:40},(_,k)=>{const x=3-3*g*k/39; return [px(x),py(L(x))]}),ORANGE,5); X.setLineDash([]) } const e=E(t,11.4,.5); disc(px(0),py(Z.mitigated),16*e,ORANGE); if(e>0) text('corrected: 1.00',px(0)-10,py(Z.mitigated)-32,34,'#B85F08',{w:700,a:e}) })
  rise('Zero-noise extrapolation, one of the error mitigation tools',960,985,31,NAVY,t,11.8,{w:600}) }

// 3. 300 qubits
function big(t) { bg(NIGHT)
  rise('300 qubits on a laptop',120,170,76,WHITE,t,.1,{w:700})
  const P=i=>{ const r=Math.floor(i/30), c=i%30; return [150+(r%2?29-c:c)*55.9, 268+r*47] }, front=lerp(-1,320,IO(t,.9,3.8))
  for(let i=0;i<300;i++){ const [x,y]=P(i), on=i<=front; if(i&&on){ const p=P(i-1); line(...p,x,y,'#9A5A14',4) } }
  for(let i=0;i<300;i++){ const [x,y]=P(i), a=E(t,.2+i*.0012,.4), on=i<=front, hot=cl(1-(front-i)/14); disc(x,y,(on?9+6*(on?hot:0):7)*a,on?(hot>.05&&front<299?'#FFD58A':AMBER):'#3A4C68') }
  rise('A full state vector needs 2',120,850,44,'#D5DEEA',t,4.3); { const u=E(t,4.3,.8); X.font=`500 44px ${SANS}`; let x=120+X.measureText('A full state vector needs 2').width
    text('300',x+2,850-20+(1-u)*26,28,'#D5DEEA',{a:u}); text('numbers. No computer can store that.',x+64,850+(1-u)*26,44,'#D5DEEA',{a:u}) }
  rise('Qsun picks one of 14 simulators to fit the circuit: solved in 0.03 s.',120,930,44,AMBER,t,5.9,{w:600}) 
  rise('300-qubit GHZ state, matrix product state simulator, 10-core Apple laptop',120,1000,28,'#8FA1B8',t,6.4) }

// choice of the simulator
const SIM=[['10 qubits, dense random rotations','state vector'],['100 qubits, 3,000 random Clifford gates','stabilizer'],['The same circuit with 6 T gates','Clifford+T'],['100 qubits in a chain, few layers','matrix product state'],['50 qubits, 400 Toffoli gates','sparse']]
function choice(t) { bg(WHITE); title1('The right simulator for each circuit',t); rise('simulate(circuit) studies the circuit and picks the cheapest of 14 methods.',120,250,40,GREY,t,.6)
  rise('Circuit',120,370,32,GREY,t,1.4); rise('Chosen by Qsun',1020,370,32,GREY,t,1.4); rise('Time',1800,370,32,GREY,t,1.4,{al:'right'})
  SIM.forEach(([c,m],i)=>{ const y=460+i*104, a=1.9+i*1.7, u=E(t,a,.8); if(u>0) line(120,y-66,120+1680*u,y-66,LINE,2); rise(c,120,y,42,NAVY,t,a,{w:500}); const g=IO(t,a+.55,.45); if(g>0) line(925,y-14,925+65*g,y-14,ORANGE,5); rise(m,1020,y,44,'#B85F08',t,a+.9,{w:700}); rise(D.sims[i][2].toFixed(2)+' s',1800,y,42,NAVY,t,a+1.1,{al:'right',w:600}) })
  rise('A state vector of 100 qubits would need more memory than exists on Earth.',120,1000,36,NAVY,t,11.2,{w:600}) }

// 4. compiler: the circuit that Qsun returns
const T1='T1', GATES=[['H',2],['c',1,2],['H',3],['c',1,3],['T',2],['c',0,2],['T',2],['c',1,2],['H',1],['c',0,1],['T',2],['c',0,2],['T',3],['c',0,3],['H',1],['T',3],['c',1,3],['T',3],['c',0,3],['T',2],['R',2],['T',3],['R',3]]
const COL=(()=>{ const f=[0,0,0,0]; return GATES.map(g=>{ const q=g[0]=='c'?[g[1],g[2]]:[g[1]], a=Math.min(...q), b=Math.max(...q); let c=0; for(let k=a;k<=b;k++) c=Math.max(c,f[k]); for(let k=a;k<=b;k++) f[k]=c+1; return c }) })()
function compiler(t) { bg(WHITE)
  title1('A compiler that checks its own work',t); t=t<2?t:t<3.6?2+(t-2)*.12:t-1.4
  const wires=(x0,x1,y0,a)=>{ for(let i=0;i<4;i++){ const u=E(t,a+.06*i,.8); if(u>0) line(x0,y0+i*74,lerp(x0,x1,u),y0+i*74,LINE,4) } }
  rise('Your circuit',120,280,36,GREY,t,.5,{w:600}); wires(120,560,340,.5)
  const tof=(x,ty,u)=>{ if(u<=0) return; line(x,340,x,lerp(340,ty,u),NAVY,5); disc(x,340,12*u,NAVY); disc(x,414,12*u,NAVY); if(u>.7){ X.fillStyle=WHITE; X.strokeStyle=NAVY; X.lineWidth=5; X.beginPath(); X.arc(x,ty,25,0,7); X.fill(); X.stroke(); line(x-25,ty,x+25,ty,NAVY,5); line(x,ty-25,x,ty+25,NAVY,5) } }
  tof(260,488,E(t,.9,.6)); tof(420,562,E(t,1.2,.6))
  rise('Compiled by Qsun',660,280,36,GREY,t,2.2,{w:600}); wires(660,1800,340,2.2)
  const n=Math.max(...COL)+1, dx=1080/n
  GATES.forEach((g,i)=>{ const u=E(t,2.7+COL[i]*.13,.45), x=660+30+dx*(COL[i]+.5); if(g[0]=='c') cnot(x,340+g[1]*74,340+g[2]*74,u,NAVY,.78); else gate(x,340+g[1]*74,g[0],24,g[0]=='T'?ORANGE:MID,u) })
  // 14 -> 8 T gates
  rise('T gates, the costly ones on error-corrected hardware',120,740,36,GREY,t,1.7,{w:600})
  for(let i=0;i<14;i++){ const u=E(t,1.8+.05*i,.4), off=i>=8?IO(t,5.2+(i-8)*.1,.8):0; if(off<1) fade(1-off,()=>gate(154+i*84,816+off*120,'T',32,ORANGE,u)) }
  const v=IO(t,5.2,1.1); fade(E(t,1.9,.6),()=>{ text(v>0?8+Math.round(6*(1-v)):14,1800,850,150,NAVY,{al:'right',w:700}); fade(v,()=>text('14 →',1670,850,90,'#8A95A3',{al:'right',w:600})) })
  const k=E(t,6.6,.6); if(k>0){ poly([[126,966],[126+16*cl(k*2),966+16*cl(k*2)],...(k>.5?[[142+36*(k*2-1),982-38*(k*2-1)]]:[])],'#1E7F6B',8); rise('Verified equal to the original circuit',200,984,44,NAVY,t,6.6,{w:600}); rise('It also maps circuits to the connections of a real device.',200,1036,32,GREY,t,8.6) } }

// 5. applications
const APPS=[
 ['Algorithms',['from Qsun.Qapplication.Qalgorithm import *','',"grover_search(5, ['10110'])",'shor(21)    # (3, 7)'],['Grover search finds 1 item among 32 in 4 steps.','A classical search needs about 16 tries.'],'QFT, phase estimation, Shor, HHL, QSVT'],
 ['Optimization',['from Qsun.Qapplication.Qoptimization import *','','H = transverse_field_ising(6, 1.0, 1.0)','vqe = VQE(H, n_layers=4, iterations=200)','vqe.run()'],['A variational circuit learns the ground state','of a 6-spin magnet, 0.2% above the exact energy.'],'QAOA with 8 mixers, ADAPT-VQE, QUBO, annealing'],
 ['Machine learning',['from Qsun.Qapplication.Qml import *','from Qsun.Qencodes import qubit_encode','','encode = lambda x: qubit_encode(np.pi * x)','model = QSVC(encode, C=10).fit(X, y)'],['A quantum kernel separates two classes:','99.5% accuracy on 200 new points.'],'neural and graph networks, PCA, reservoirs'],
 ['Finance',['from Qsun.Qapplication.Qfinance.Qoption_pricing \\','    import EuropeanOption','',"option = EuropeanOption(100, 105, 0.05, 0.2,","                        1, 'call', n_qubits=6)",'option.quantum_price(n_count=9)'],['Amplitude estimation prices call options,','close to the Black–Scholes formula.'],'portfolios, risk, credit, fraud, volatility'],
 ['Physics',['from Qsun.Qapplication.Qphysics.Qpde import *','','eq = SchrodingerEquation(barrier, 11, 200)','psi = eq.wave_packet(-25, p, 5)','eq.solve(psi, t, n_steps=400)'],['The barrier is higher than the mean energy.','55% of the wave still tunnels through.'],'Maxwell, heat and flow equations, gauge theories']]
const BX={x:980,y:330,w:820,h:540}, AD=12.5
function axes(xl,yl){ line(BX.x,BX.y+BX.h,BX.x+BX.w,BX.y+BX.h,LINE,3); text(xl,BX.x+BX.w,BX.y+BX.h+(xl?46:0),28,GREY,{al:'right'}); if(yl) text(yl,BX.x,BX.y-18,28,GREY) }
const legend=(x,y,c,s,kind)=>{ if(kind=='dot') disc(x+14,y-9,10,c); else line(x-4,y-9,x+32,y-9,c,5); text(s,x+46,y,28,NAVY) }
const PLOT=[
 t=>{ axes('32 items','probability'); const s=cl((t-.35)/1.6)*4, i=Math.min(3,Math.floor(s)), u=IO(s-i,0,1); for(let k=0;k<32;k++){ const p=lerp(D.grover[i][k],D.grover[i+1][k],u), h=p*BX.h*.94; X.fillStyle=k==22?ORANGE:MID; X.fillRect(BX.x+6+k*25.4,BX.y+BX.h-h,19,h) }
   const p=lerp(D.grover[i][22],D.grover[i+1][22],u); text((p>.995?'99.9':(100*p).toFixed(0))+'%',BX.x+6+22*25.4-18,BX.y+BX.h-p*BX.h*.94+34,42,NAVY,{al:'right',w:700}); text('step '+Math.round(s),BX.x+20,BX.y+60,42,GREY,{w:600}) },
 t=>{ axes('200 optimization steps','energy'); const h=D.vqe.h, lo=-7.6, hi=Math.max(...h)+.2, y=e=>BX.y+BX.h*(1-(e-lo)/(hi-lo)); X.setLineDash([14,10]); line(BX.x,y(D.vqe.E0),BX.x+BX.w,y(D.vqe.E0),NAVY,3); X.setLineDash([])
   const n=Math.max(2,Math.floor(IO(t,.2,1.7)*h.length)); poly(h.slice(0,n).map((e,i)=>[BX.x+i/(h.length-1)*BX.w,y(e)]),ORANGE,7); disc(BX.x+(n-1)/(h.length-1)*BX.w,y(h[n-1]),12,ORANGE); legend(1470,340,ORANGE,'variational circuit'); X.setLineDash([10,7]); legend(1470,390,NAVY,'exact energy'); X.setLineDash([]) },
 t=>{ const s=BX.h/60, x0=BX.x+140, m=.955, r=IO(t,.7,1.1); X.save(); X.beginPath(); X.rect(x0,BX.y,BX.h*r,BX.h); X.clip(); X.fillStyle='#DCE6F2'; X.fillRect(x0,BX.y,BX.h,BX.h); X.translate(x0+BX.h/2,BX.y+BX.h/2); X.scale(m,m); X.translate(-x0-BX.h/2,-BX.y-BX.h/2); D.ml.grid.forEach((v,i)=>{ X.fillStyle=v?PEACH:'#DCE6F2'; X.fillRect(x0+(i%60)*s,BX.y+BX.h-(Math.floor(i/60)+1)*s,s+.6,s+.6) }); X.restore()
   D.ml.X.forEach((p,i)=>{ const u=E(t,.05+i*.003,.3), a=x0+(p[0]*m+1)/2*BX.h, b=BX.y+BX.h*(1-(p[1]*m+1)/2); disc(a,b,10*u,WHITE); disc(a,b,8*u,D.ml.y[i]?ORANGE:BLUE) }) },
 t=>{ axes('','option price'); const f=D.fin, x=k=>BX.x+(k-83)/44*BX.w, y=v=>BX.y+BX.h*(1-v/23), n=Math.max(2,Math.floor(IO(t,.15,1)*f.KK.length)); poly(f.KK.slice(0,n).map((k,i)=>[x(k),y(f.bs[i])]),MID,6); f.K.forEach((k,i)=>disc(x(k),y(f.q[i]),14*E(t,.9+.1*i,.35),ORANGE)); [80,90,100,110,120].forEach(k=>k>83&&text(k,x(k),BX.y+BX.h+46,28,GREY,{al:'center'})); text('strike',BX.x-10,BX.y+BX.h+46,28,GREY)
   legend(1500,340,ORANGE,'Qsun, 16 qubits','dot'); legend(1500,390,MID,'Black–Scholes') },
 t=>{ axes('position','probability density'); const w=D.wave, s=cl((t-.25)/2.4)*(w.f.length-1), i=Math.min(w.f.length-2,Math.floor(s)), u=s-i, x=v=>BX.x+(v+45)/90*BX.w, b=BX.y+BX.h; X.fillStyle=NAVY; X.fillRect(x(-.55),BX.y+60,x(.45)-x(-.55),BX.h-60); text('barrier',x(0),BX.y+40,28,NAVY,{al:'center'})
   const pts=w.x.map((v,j)=>[x(v),b-lerp(w.f[i][j],w.f[i+1][j],u)*BX.h*.8]); X.fillStyle='rgba(224,122,16,.25)'; X.beginPath(); X.moveTo(pts[0][0],b); pts.forEach(p=>X.lineTo(...p)); X.lineTo(pts.at(-1)[0],b); X.fill(); poly(pts,ORANGE,6)
   fade(E(t,2.1,.4),()=>text('55% passes',x(25),BX.y+BX.h*.42,40,NAVY,{al:'center',w:700})) }]
function apps(t) { bg(WHITE); const k=cl(Math.floor(t/AD),0,4), s=t-k*AD, [n,c,why,also]=APPS[k], out=k<4?cl((AD-s)/.35):1
  fade(out,()=>{ title1(n,s); code(c,120,335,28,s,.7,50); why.forEach((w,i)=>rise(w,120,690+i*54,36,NAVY,s,2.2+.1*i,{w:600})); rise('Also: '+also,120,840,30,GREY,s,8.6)
    fade(E(s,1,.6),()=>PLOT[k]((s-2)/2.9)) })
  let x=120; APPS.forEach(([m],i)=>{ const w=text(m,x,1010,32,i==k?NAVY:'#8A95A3',{w:i==k?700:500,a:E(t,.4+.1*i,.6)}); X.fillStyle='#E1E6EC'; X.fillRect(x,1030,w,6); X.fillStyle=ORANGE; X.fillRect(x,1030,w*(i<k?1:i==k?s/AD:0),6); x+=w+70 }) }

// quantum networks and error correction
function network(t) { bg(WHITE); title1('Networks of quantum computers',t); const N=D.net, P=N.pos.map(([x,y])=>[140+x*8.0,1000-y*7.0]), on=IO(t,2.6,2.2)*3
  N.E.forEach(([a,b],i)=>{ const u=E(t,.6+i*.012,.5); if(u>0) line(...P[a],lerp(P[a][0],P[b][0],u),lerp(P[a][1],P[b][1],u),'#D5DCE5',3) })
  for(let i=0;i<3;i++){ const u=cl(on-i); if(u>0){ const a=P[N.path[i]], b=P[N.path[i+1]]; line(...a,lerp(a[0],b[0],u),lerp(a[1],b[1],u),ORANGE,9) } }
  P.forEach((p,i)=>{ const j=N.path.indexOf(i), h=j>=0&&on>=j-.05&&t>2.5; disc(...p,(h?17:11)*E(t,.3+i*.02,.5),h?ORANGE:MID) }); if(t>2.4){ text('A',P[0][0]+26,P[0][1]-14,36,NAVY,{w:700}); text('B',P[13][0]-24,P[13][1]-18,36,NAVY,{w:700,al:'right'}) }
  const f=cl((7-t)/.35); fade(f,()=>{ rise('25 nodes linked by entangled pairs',1020,340,40,NAVY,t,1,{w:600}); rise('route() finds the best path from A to B:',1020,430,36,GREY,t,2.4); rise('3 links, 41 km',1020,520,60,NAVY,t,4.2,{w:700}); rise('92% fidelity',1020,600,60,'#B85F08',t,4.5,{w:700}); rise('Entanglement swapping joins the links.',1020,690,36,GREY,t,4.9) })
  const s=t-7.2; if(s>0){ const B={x:1130,y:400,w:670,h:440}, S1=D.steane, lx=v=>(Math.log10(v)+3)/2.3*B.w+B.x, ly=v=>B.y+B.h*(1-(Math.log10(v)+5.2)/5.2)
    rise('Error correction protects the qubits',1020,270,40,NAVY,s,0,{w:600}); fade(E(s,.3,.6),()=>{ [-4,-3,-2,-1,0].forEach(k=>{ line(B.x,ly(10**k),B.x+B.w,ly(10**k),'#E4E8EE',2); text(k?(10**k*100).toPrecision(1)*1+'%':'100%',B.x-14,ly(10**k)+9,26,GREY,{al:'right'}) }); [.001,.01,.1].forEach(v=>text(v*100+'%',lx(v),B.y+B.h+40,26,GREY,{al:'center'})); text('error of the channel',B.x+B.w,B.y+B.h+82,28,GREY,{al:'right'}); text('error of the qubit',1020,B.y-40,28,GREY)
      const g=IO(s,.8,2), m=Math.max(2,Math.round(g*S1.p.length)); poly(S1.p.slice(0,m).map(v=>[lx(v),ly(.75*v)]),MID,6); poly(S1.p.slice(0,m).map((v,i)=>[lx(v),ly(S1.L[i])]),ORANGE,7) })
    fade(E(s,2.6,.5),()=>{ text('one qubit',lx(.002),ly(.0075),30,NAVY,{w:600}); text('Steane code, 7 qubits',lx(.0085),ly(.00012)+4,30,'#B85F08',{w:700}) })
    rise('Below about 10% error, the code wins.',1020,1000,36,NAVY,s,3.6,{w:600}) } }

// verification
function check(t) { bg(WHITE); title1('Check that a result is right',t)
  const row=(y,a,s,ok,res)=>{ rise(s,120,y,42,NAVY,t,a,{w:500}); const k=E(t,a+1.2,.5); if(k>0){ const c=ok?'#1E7F6B':'#B3372B', x=1250, z=y-14; fade(k,()=>ok?poly([[x-18,z],[x-4,z+14],[x+22,z-18]],c,8):(line(x-16,z-16,x+16,z+16,c,8),line(x+16,z-16,x-16,z+16,c,8))); text(res,1300,y,42,c,{w:700,a:k}) } }
  rise('Exact checks of circuits',120,280,34,GREY,t,.6,{w:600}); row(355,.9,'The original against the compiled circuit',true,'accepted'); row(430,2.6,'The original against a copy with one extra T gate',false,'rejected')
  rise('Checks from measurements',120,570,34,GREY,t,5,{w:600}); rise('How close is a noisy state to the ideal one? Qsun estimates it from 8,000 shots.',120,645,42,NAVY,t,5.2)
  fade(E(t,5.9,.6),()=>{ const x=v=>120+(v-.75)/.25*1680, y=790; line(120,y,1800,y,LINE,4); [.75,.8,.85,.9,.95,1].forEach(v=>text(Math.round(v*100)+'%',x(v),y+64,28,GREY,{al:v==.75?'left':v==1?'right':'center'})); const g=IO(t,6.5,1); X.fillStyle=PEACH; X.fillRect(lerp(x(.911),x(.811),g),y-26,lerp(0,x(1)-x(.811),g),52); line(120,y,1800,y,LINE,4)
    line(x(.9125),y-46,x(.9125),y+30,NAVY,5); disc(x(.911),y,15*E(t,6.4,.4),ORANGE) })
  const l=E(t,7.6,.6); fade(l,()=>{ disc(136,940,13,ORANGE); text('estimate: 91.1%',166,951,34,NAVY); line(520,918,520,962,NAVY,5); text('true value: 91.25%',544,951,34,NAVY); X.fillStyle=PEACH; X.fillRect(920,922,56,36); text('90% confidence interval',994,951,34,NAVY) }) }

// 6. speed: the bars run in real time
function speed(t) { bg(WHITE); title1('Up to 100 times faster than Qsun 1.x',t); rise('One 18-qubit circuit, shown in real time',120,250,38,GREY,t,.4)
  const s=Math.max(0,t-1.1), L=1450; [['Qsun 1.x',5.7,MID,330],['Qsun 2.0',.05,ORANGE,470]].forEach(([n,T,c,y],i)=>{ rise(n,120,y,40,NAVY,t,.5+.1*i,{w:600}); const u=cl(s/T); fade(E(t,.6,.5),()=>{ X.fillStyle='#E9EDF2'; X.fillRect(120,y+22,L,54) }); X.fillStyle=c; X.fillRect(120,y+22,L*u,54)
    if(s>0) text(u<1?s.toFixed(1)+' s':T+' s',L+150,y+65,46,u<1?GREY:NAVY,{w:700}) })
  rise('A bigger circuit, 26 qubits: change the backend, keep the code',120,650,38,GREY,t,5.6); fade(E(t,5.9,.5),()=>codeLine("set_backend('numba')",1390,650,30))
  ;[['NumPy',39.9,MID],['Numba',7.8,ORANGE],['Qiskit Aer',9.6,MID]].forEach(([n,T,c],i)=>{ const y=740+i*76; rise(n,120,y,38,NAVY,t,6+.15*i,{w:600}); const u=IO(t,6.3+.15*i,1.1); X.fillStyle=c; X.fillRect(360,y-34,T/39.9*1210*u,46); if(u>.9) text(T+' s',360+T/39.9*1210*u+20,y+3,38,NAVY,{w:700}) })
  rise('Also on NVIDIA GPUs with CuPy, and with automatic gradients in JAX',120,985,36,NAVY,t,8,{w:600}); rise('Layers of rotations and CNOT gates on a 10-core Apple laptop',120,1035,28,GREY,t,8.2) }

// 7. structure
const LAY=[['Performance','measure and verify',PEACH,NAVY,440],['Applications','solve problems',PALE,NAVY,345],['Tools','simulate and compile',MID,WHITE,247],['Core','build circuits','#1F3A5F',WHITE,149]]
const SUB=['Analysis, verification, data complexity','Algorithms, optimization, learning, finance, physics','Simulators, compiler, noise, encoding, networks','Circuits, gates, measurements, OpenQASM']
function structure(t) { bg(WHITE); const cx=560, by=1010; rise('13 sub-packages. Each layer builds on the ones inside it.',1090,312,29,GREY,t,.5)
  for(let i=3;i>=0;i--); LAY.forEach(([n,d,c,ink,r],i)=>{ const u=E(t,.2+(3-i)*.35,.9); if(u<=0) return; disc(cx,by-r*u,r*u+(i?5:0),WHITE); disc(cx,by-r*u,r*u,c); const y=i<3?by-2*r+(2*r-2*LAY[i+1][4])/2-6:by-r-6; fade(cl((u-.6)/.4),()=>{ text(n,cx,y+6,42,ink,{al:'center',w:700}); text(d,cx,y+46,28,ink,{al:'center'}) }) })
  rise('One package, four layers',1090,250,60,NAVY,t,.1,{w:700})
  LAY.forEach(([n,,c],i)=>{ const y=400+i*150, a=1.6+(3-i)*.3-1; rise(n,1090,y,44,NAVY,t,a,{w:700}); rise(SUB[i],1090,y+50,31,GREY,t,a+.1); }) }

// 8. end
function start(t) { bg(WHITE); title1('Start in two commands',t)
  const cmd=(s,y,a)=>{ if(t<a) return; text('$',120,y,38,'#B85F08',{mono:1}); const k=s.slice(0,Math.floor((t-a)*60)); text(k,170,y,38,NAVY,{mono:1,w:400}) }
  cmd('git clone https://github.com/ChuongQuoc1413017/Qsun.git',320,.7); cmd('pip install numpy',395,2.1); rise('NumPy is the only requirement.',120,480,38,GREY,t,3)
  ;[['16','example notebooks','each explains the problem, the formulas and every step'],['790+','automatic tests','known answers, other libraries, and every fixed bug'],['13','guides on the website','one for every sub-package, with a reference of all functions']].forEach(([n,a,b],i)=>{ const y=640+i*130, u=3.8+i*.8; rise(n,385,y+18,100,ORANGE,t,u,{w:700,al:'right'}); rise(a,435,y-12,46,NAVY,t,u+.1,{w:700}); rise(b,435,y+38,34,GREY,t,u+.2) }) }
function end(t) { bg(NIGHT); const g=X.createRadialGradient(960,300,40,960,300,900); g.addColorStop(0,'rgba(240,160,32,.2)'); g.addColorStop(1,'rgba(240,160,32,0)'); X.fillStyle=g; X.fillRect(0,0,W,H)
  logo(960,250,240,cl(t/1.6)); rise('Qsun is free and open source',960,520,84,WHITE,t,.8,{al:'center',w:700})
  rise('github.com/ChuongQuoc1413017/Qsun',960,650,48,AMBER,t,1.5,{al:'center',w:600}); rise('chuongquoc1413017.github.io/Qsun',960,725,48,AMBER,t,1.7,{al:'center',w:600})
  rise('Q. C. Nguyen, L. B. Ho, L. Nguyen Tran and H. Q. Nguyen,',960,870,30,'#A9B8CB',t,2.4,{al:'center'}); rise('Machine Learning: Science and Technology 3, 015034 (2022)',960,915,30,'#A9B8CB',t,2.5,{al:'center'}) 
  const o=IO(t,8.9,.9); if(o>0){ X.fillStyle=`rgba(14,26,46,${o})`; X.fillRect(0,0,W,H) } }

const SC=[title,idea,circuit,noise,big,choice,compiler,apps,network,check,speed,structure,start,end]
function seek(t) { let i=0; while(i<SC.length-1&&t>=S[i+1]) i++; X.globalAlpha=1; SC[i](t-S[i])
  const n=i+1, D0=.55; if(n<SC.length&&t>S[n]-D0){ const u=(t-S[n]+D0)/D0, v=u*u; X.save(); X.beginPath(); X.arc(960,n==1?370:540,1250*v,0,7); X.clip(); SC[n](0); X.restore()      // the next scene opens as a sun
    if(v<1){ X.strokeStyle=AMBER; X.lineWidth=26*(1-v)+2; X.beginPath(); X.arc(960,n==1?370:540,1250*v,0,7); X.stroke() } } }
window.ready=document.fonts.ready.then(()=>{seek(0);return S.at(-1)})
