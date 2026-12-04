import json, numpy as np
B='REFS/out'
def rayleigh(ph):
    n=len(ph); C=np.cos(ph).sum(); S=np.sin(ph).sum(); R=np.hypot(C,S)/n
    z=n*R*R; p=np.exp(-z)*(1+(2*z-z*z)/(4*n)-(24*z-132*z**2+76*z**3-9*z**4)/(288*n*n))
    return R, max(min(p,1),0), np.arctan2(S,C)
print('id  cuts | beat-phase R  p   mean offset | half-beat R  p  offset | tempo')
out={}
for n in ['r01','r02','r03','r04','r05','r06','r07','r08','r09','r11','r12','r13','r14']:
    C=json.load(open(f'{B}/{n}/cuts.json')); A=json.load(open(f'{B}/{n}/audio.json'))
    cuts=np.array([e['t'] for e in C['events'] if e['kind']=='cut']); bt=np.array(A['beats'])
    if len(bt)<4: continue
    per=np.median(np.diff(bt))
    res=[]
    for div in (1,2):
        P=per/div
        idx=np.clip(np.searchsorted(bt,cuts)-1,0,len(bt)-1)
        ph=2*np.pi*(((cuts-bt[idx])%P)/P)
        R,p,mu=rayleigh(ph); off=(mu/(2*np.pi))*P
        if off>P/2: off-=P
        res.append((R,p,off))
    out[n]=dict(beat=dict(R=round(res[0][0],2),p=round(res[0][1],4),offset_ms=round(res[0][2]*1000)),half=dict(R=round(res[1][0],2),p=round(res[1][1],4),offset_ms=round(res[1][2]*1000)),period_ms=round(per*1000))
    print(f"{n} {len(cuts):3d} | {res[0][0]:.2f} {res[0][1]:.4f} {res[0][2]*1000:+5.0f}ms | {res[1][0]:.2f} {res[1][1]:.4f} {res[1][2]*1000:+5.0f}ms | {60/per:.1f} bpm")
json.dump(out,open('REFS/phase.json','w'),indent=1)
