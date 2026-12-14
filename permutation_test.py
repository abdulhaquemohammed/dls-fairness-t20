import numpy as np, pandas as pd, sys
root=sys.argv[1] if len(sys.argv)>1 else "."
table=pd.read_csv(f"{root}/reference/dls_standard_edition.csv").sort_values("overs_left")
def res(bl,w):
    ol=np.asarray(bl)/6; w=np.asarray(w); out=np.zeros(len(ol))
    for k in range(10):
        m=w==k; out[m]=np.interp(ol[m],table["overs_left"],table[f"w{k}"])
    return out
R1=res([120],[0])[0]
df=pd.read_csv(f"{root}/data/chases.csv")
df["par"]=(df["target"]-1)*(R1-res(df["balls_left"],df["wickets"]))/R1
df["margin"]=df["runs"]-df["par"]
n=df[~df["dls"]]; n=n[n.groupby("match_id")["balls_left"].transform("max")>=119]
s=n[(n.balls_left<=90)&(n.balls_left>0)&(n.wickets<10)]
print("chases",n.match_id.nunique())
# replicate main
op=s[s.margin.abs()<=2].sort_values("balls_left",ascending=False).drop_duplicates(["match_id","wickets"])
late=op[op.balls_left<=30]
a=late[late.wickets.between(3,5)].won; b=late[late.wickets.between(6,9)].won
print("main: %.3f (n=%d) vs %.3f (n=%d)"%(a.mean(),len(a),b.mean(),len(b)))
# one obs per match: first time on par in last 5 overs, 3-9 down
l=s[(s.margin.abs()<=2)&(s.balls_left<=30)&(s.wickets.between(3,9))].sort_values("balls_left",ascending=False).drop_duplicates("match_id")
g=l.wickets.between(3,5).values; w=l.won.values
obs=w[g].mean()-w[~g].mean()
print("one-per-match: %.3f (n=%d) vs %.3f (n=%d) gap %.1f"%(w[g].mean(),g.sum(),w[~g].mean(),(~g).sum(),obs*100))
rng=np.random.default_rng(42); R=10000; cnt=0
for _ in range(R):
    p=rng.permutation(w); 
    if p[g].mean()-p[~g].mean()>=obs: cnt+=1
print("one-sided p", (cnt+1)/(R+1), "count",cnt)
cnt2=0
for _ in range(R):
    p=rng.permutation(w)
    if abs(p[g].mean()-p[~g].mean())>=abs(obs): cnt2+=1
print("two-sided p",(cnt2+1)/(R+1),"count",cnt2)
