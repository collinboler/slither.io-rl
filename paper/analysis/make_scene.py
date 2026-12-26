"""Simulates two minutes of a full 480-snake arena and saves the state drawn in the paper.
usage: python make_scene.py CHECKPOINT.pt   (the shipped policy as a torch checkpoint)"""
import os,sys,torch,time,numpy as np
here=os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode=True; sys.path.insert(0,os.path.join(here,'../../train'))
from sim import heuristic_action,encircler_action
from arena import ArenaSim
from ppo_model import load_actor
torch.manual_seed(0); pol=load_actor(sys.argv[1]); N,H=480,425
sim=ArenaSim(1,N,R=14300.,food_density=79e-6,device='cpu',seed=3,obs_v2=True,spawn_big=.6); sim.big_slots[H:]=True; sim.big_range=(3000.,30000.); sim.reset()
g=torch.Generator().manual_seed(2); t0=time.time(); n=0
while n<2400 and time.time()-t0<520:
    o=sim.obs()
    with torch.no_grad(): ls,lb=pol(o[:,:H])
    hs,hb=encircler_action(sim,slice(H,N),o,g)
    sim.step(torch.cat([ls.argmax(-1),hs],1),torch.cat([lb.argmax(-1).bool(),hb],1)); n+=1
o=sim.obs()[0]; pts,valid=sim.points(); pts,valid=pts[0],valid[0]; sct=sim.sct()[0]
sc=[]
for i in range(H):
    d=(pts-sim.head[0,i]).norm(dim=-1); near=int(((d<700)&valid).any(-1).sum())-1
    sc.append(near*1.+(1000<sim.S[0,i]<5000)*3+(((d<450)&valid).any(-1).sum()>1)*2+(o[i,:32]>.1).float().mean().item()*3+(o[i,7*32:8*32].max()==0)*2)
i=int(np.argmax([float(x) for x in sc])); print(n,round(time.time()-t0),i,float(sim.S[0,i]),float(sc[i]),float(sim.S.median()),float(sim.S.max()))
np.savez_compressed(os.path.join(here,'scene.npz'),i=i,pts=pts.numpy().astype('f4'),valid=valid.numpy(),ang=float(sim.ang[0,i]),fp=sim.food_pos[0].numpy().astype('f4'),fv=sim.food_val[0].numpy().astype('f4'),sct=sct.numpy(),obs=o[i].numpy())
