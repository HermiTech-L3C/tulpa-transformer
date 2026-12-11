import numpy as np, json
def det(r,c,seed=0.0,scale=0.1):
    i=np.arange(r)[:,None]; j=np.arange(c)[None,:]
    return scale*np.sin(seed+7.0*i+3.0*j)
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
T,D,H=4,8,2; dh=D//H
x=det(T,D,0.5,1.0)
out={}
out["softmax"]=softmax(det(3,5,1.0,2.0)).tolist()
mu=x.mean(1,keepdims=True); var=((x-mu)**2).mean(1,keepdims=True)
out["layernorm"]=((x-mu)/np.sqrt(var+1e-5)).tolist()
out["rmsnorm"]=(x/np.sqrt((x**2).mean(1,keepdims=True)+1e-6)).tolist()
pe=np.zeros((T,D))
for p in range(T):
    for i in range(D):
        k=i-i%2; a=p/10000**(k/D); pe[p,i]=np.sin(a) if i%2==0 else np.cos(a)
out["sinusoidal"]=pe.tolist()
def rope(v,off=0):
    t,d=v.shape; o=v.copy()
    for p in range(t):
        for i in range(0,d,2):
            th=(p+off)*10000**(-i/d); c,s=np.cos(th),np.sin(th)
            o[p,i]=v[p,i]*c-v[p,i+1]*s; o[p,i+1]=v[p,i+1]*c+v[p,i]*s
    return o
out["rope"]=rope(det(T,4,2.0,1.0)).tolist()
Wq,Wk,Wv,Wo=[det(D,D,s,0.3) for s in (1.0,2.0,3.0,4.0)]
def mha(x,mask=None,use_rope=False):
    q,k,v=x@Wq,x@Wk,x@Wv; outs=[]
    for h in range(H):
        qh,kh,vh=q[:,h*dh:(h+1)*dh],k[:,h*dh:(h+1)*dh],v[:,h*dh:(h+1)*dh]
        if use_rope: qh,kh=rope(qh),rope(kh)
        s=qh@kh.T/np.sqrt(dh)
        if mask is not None: s=s+mask
        outs.append(softmax(s)@vh)
    return np.concatenate(outs,1)@Wo
causal=np.where(np.tril(np.ones((T,T)))>0,0.0,-1e9)
pad=np.array([[0,0,0,-1e9]])
out["mha"]=mha(x).tolist(); out["mha_causal"]=mha(x,causal).tolist()
out["mha_pad"]=mha(x,pad).tolist(); out["mha_rope_causal"]=mha(x,causal,True).tolist()
g=det(T,D,0.0,1.0)
out["gelu"]=(0.5*g*(1+np.tanh(np.sqrt(2/np.pi)*(g+0.044715*g**3)))).tolist()
lg=det(3,5,1.0,2.0); tg=[1,4,0]
ls=lg-lg.max(1,keepdims=True); ls=ls-np.log(np.exp(ls).sum(1,keepdims=True))
out["cross_entropy"]=float(-np.mean([ls[i,t] for i,t in enumerate(tg)]))
json.dump(out,open("tests/reference.json","w"))
print({k:(np.array(v).shape if isinstance(v,list) else v) for k,v in out.items()})
