"""Part 7: how many bytes one token really reads, from the tensor table inside two GGUF files (headers only, no weights).

A MoE token reads 8 of 256 routed experts in each layer, all other weights, and one row of the embedding table.
Writes results/part7_gguf_bytes.json. Run on 2027-01-01."""
from common import save
import collections, json, re, struct, urllib.request
def rng(u,a,b): return urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={a}-{b}','User-Agent':'Mozilla/5.0'}),timeout=100).read()
class R:
    def __init__(s,u): s.u=u;s.b=b'';s.p=0
    def rd(s,n):
        while s.p+n>len(s.b): s.b+=rng(s.u,len(s.b),len(s.b)+12_000_000-1)
        x=s.b[s.p:s.p+n];s.p+=n;return x
    def i(s,f): return struct.unpack('<'+f,s.rd(struct.calcsize(f)))[0]
    def st(s): return s.rd(s.i('Q'))
    def val(s,t):
        if t==8: return s.st()
        if t==9:
            t2=s.i('I');n=s.i('Q')
            if t2==8:
                for _ in range(n): s.st()
            else: s.rd(n*{0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t2])
            return None
        return s.i({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}[t])
def run(repo,pat):
    q=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/tree/main?recursive=true&limit=1000'))
    g=collections.Counter();n=collections.Counter();tot=0
    for f in sorted((f for f in q if re.search(pat,f['path'])),key=lambda f:f['path']):
        r=R(f'https://huggingface.co/{repo}/resolve/main/{f["path"]}');assert r.rd(4)==b'GGUF';r.i('I');nt=r.i('Q');nk=r.i('Q')
        for _ in range(nk): r.st();r.val(r.i('I'))
        L=[]
        for _ in range(nt):
            nm=r.st().decode();nd=r.i('I');k=1
            for _ in range(nd): k*=r.i('Q')
            r.i('I');L.append((r.i('Q'),nm,k))
        base=(r.p+31)//32*32;L.sort();ends=[a[0] for a in L[1:]]+[f['size']-base]
        for (o,nm,k),e in zip(L,ends):
            c='embed' if nm.startswith('token_embd') else 'experts' if '_exps' in nm else 'rest'
            g[c]+=e-o;n[c]+=k
        tot+=f['size']
    print(repo,pat,'file GB',tot/1e9)
    for c in g: print(' ',c,'GB',round(g[c]/1e9,2),'params B',round(n[c]/1e9,3),'bits',round(g[c]*8/n[c],2))
    ex=g['experts']*8/256;print('  read per token GB: experts',round(ex/1e9,2),'rest',round(g['rest']/1e9,2),'sum',round((ex+g['rest'])/1e9,2))
    return dict(repo=repo, file_gb=round(tot/1e9,1), gb={c:round(v/1e9,2) for c,v in g.items()}, bits={c:round(g[c]*8/n[c],2) for c in g},
                experts_read_gb=round(ex/1e9,2), read_gb=round((ex+g['rest'])/1e9,2))
save('part7_gguf_bytes', dict(v3=run('unsloth/DeepSeek-R1-0528-GGUF', 'Q4_K_M/.*gguf'), d70=run('unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF', 'Q4_K_M.*gguf')))
