import sys, os, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from training.ppo import deal_round, masked_logits
from evaluation.ppo_bot import load_ppo
NC=49; num=lambda c: c//7+1; col=lambda c: c%7
net=load_ppo(sys.argv[1]).eval(); torch.set_num_threads(2); rng=np.random.default_rng(5)
E=128; states=[deal_round(rng) for _ in range(E)]
# per env per player: dict card -> (kind, decision index when excluded)
ex=[[{},{}] for _ in range(E)]
stats={}  # kind -> [in_hand, total, base_sum]
done=0
while done<400:
    obs=np.zeros((E,208),np.float32); mask=np.zeros((E,2500),bool)
    for i,s in enumerate(states): obs[i]=s.obs(s.parts()[7]); mask[i,s.legal()]=True
    with torch.no_grad():
        lo,_=net(torch.from_numpy(obs)); act=masked_logits(lo,torch.from_numpy(mask)).argmax(-1).numpy()
    for i,s in enumerate(states):
        p=s.parts(); cur=p[7]; opp=1-cur; oh=p[0][opp]; k=bin(oh).count("1")
        seen=p[0][cur]|p[1][0]|p[1][1]|p[4]|p[2][0]|p[2][1]
        U=[c for c in range(NC) if not (seen>>c)&1]
        if k:
            for c,kind in ex[i][opp].items():
                if (seen>>c)&1: continue
                st=stats.setdefault(kind,[0,0,0.0]); st[0]+=(oh>>c)&1; st[1]+=1; st[2]+=k/len(U)
        aa=int(act[i]); hand=p[0][cur]; pal=p[1][cur]
        if aa>=50:
            if aa<99: pc,cc=None,aa-50
            else: o=aa-99; pc,cc=o//49,o%49
            m=bin(pal).count("1")+(1 if pc is not None else 0); n,C=num(cc),col(cc)
            for c in range(NC):
                if col(c)!=C or c in (cc,pc): continue
                if n>m and m<num(c)<n: ex[i][cur][c]="draw: lower drawing card"
                elif n<=m and num(c)>m: ex[i][cur][c]="nodraw: card that would draw"
                elif n<=m and num(c)<n: ex[i][cur][c]="nodraw: lower card"
            # sanity: at the moment of the play, were excluded cards really absent?
            for c,kind in ex[i][cur].items():
                st=stats.setdefault("AT PLAY "+kind,[0,0,0.0]); st[0]+=(hand>>c)&1 if c not in (cc,pc) else 0; st[1]+=1
        ns=s.step(aa); q=ns.parts()
        if q[9]:
            ex[i]=[{},{}]
            nr=None if q[10] else deal_round(rng,tuple(q[8]),tuple(q[2]))
            if nr is None: done+=1; nr=deal_round(rng)
            ns=nr
        states[i]=ns
for kind,(h,t,b) in sorted(stats.items()):
    print(f"{kind:40s} n={t:7d} in-hand rate {h/max(t,1):.3f}" + (f"  uniform base {b/max(t,1):.3f}" if b else ""))
