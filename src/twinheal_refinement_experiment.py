from __future__ import annotations
import argparse, json, math, random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

INCIDENTS=("node_failure","load_surge","link_failure","service_degradation","compromised_node")
ACTIONS=("restart","reroute","repair_link","replicate","isolate","none")
CORRECT={
 "node_failure":"restart", "load_surge":"reroute", "link_failure":"repair_link",
 "service_degradation":"replicate", "compromised_node":"isolate"
}
ACTION_COST={"restart":.75,"reroute":.45,"repair_link":.55,"replicate":.65,"isolate":.50,"none":0.0}

@dataclass
class Scenario:
    seed:int; site:int; incident:str; severity:float; base_load:float; capacity:float
    heterogeneity:float; cascade_risk:float; forecast_quality:float; target_node:int
    topology_vulnerability:float; forecast_incident:str; forecast_severity:float

class SiteTopology:
    """Deterministic 12-node topology per site."""
    def __init__(self, site:int, n:int=12):
        self.site=site; self.n=n
        rng=np.random.default_rng(4100+site)
        A=np.zeros((n,n),dtype=np.float32)
        for i in range(n):
            j=(i+1)%n; A[i,j]=A[j,i]=1.0
        extra=[5,8,11][site]
        pairs=set()
        while len(pairs)<extra:
            u,v=sorted(rng.choice(n,2,replace=False).tolist())
            if A[u,v]==0:
                pairs.add((u,v)); A[u,v]=A[v,u]=1.0
        self.A=A
        deg=A.sum(1)
        self.degree_norm=(deg/max(1.0,deg.max())).astype(np.float32)
        self.A_norm=(A/np.maximum(1.0,deg[:,None])).astype(np.float32)

TOPOLOGIES=[SiteTopology(i) for i in range(3)]

class ScenarioFactory:
    def __init__(self, seed:int, force_quality:float|None=None, quality_randomization:bool=False,
                 severity_shift:float=0.0, load_shift:float=0.0, cascade_shift:float=0.0):
        self.rng=np.random.default_rng(seed)
        self.force_quality=force_quality
        self.quality_randomization=quality_randomization
        self.severity_shift=severity_shift
        self.load_shift=load_shift
        self.cascade_shift=cascade_shift
    def sample(self, site:int, idx:int)->Scenario:
        incident=INCIDENTS[(idx+site*2)%len(INCIDENTS)]
        site_shift=[-.08,.02,.12][site]
        severity=float(np.clip(self.rng.beta(5,2)*.55+.35+site_shift+self.severity_shift,.45,.99))
        capacity=float([1.20,1.00,.82][site]+self.rng.normal(0,.03))
        base_load=float(np.clip([.55,.67,.74][site]+self.rng.normal(0,.05)+self.load_shift,.35,1.00))
        heterogeneity=float([.15,.45,.75][site])
        target=int(self.rng.integers(0,12))
        topo=float(TOPOLOGIES[site].degree_norm[target])
        cascade=float(np.clip(.12+.44*severity+.16*heterogeneity+.20*topo+self.rng.normal(0,.04)+self.cascade_shift,.12,.99))
        if self.force_quality is not None:
            quality=float(self.force_quality)
        elif self.quality_randomization:
            quality=float(self.rng.uniform(.55,.95))
        else:
            quality=float(np.clip(.90-.18*heterogeneity+self.rng.normal(0,.03),.55,.95))
        if self.rng.random()<quality:
            f_inc=incident
        else:
            f_inc=self.rng.choice([x for x in INCIDENTS if x!=incident]).item()
        f_sev=float(np.clip(severity+self.rng.normal(0,.16*(1-quality)+.025),.30,1.0))
        return Scenario(int(self.rng.integers(1,2**31-1)),site,incident,severity,base_load,capacity,
                        heterogeneity,cascade,quality,target,topo,f_inc,f_sev)

def flat_state(sc:Scenario, dt:bool, global_context:Tuple[float,float]=(0,0), preincident:bool=False):
    one=np.zeros(len(INCIDENTS),dtype=np.float32)
    if preincident and dt:
        one[INCIDENTS.index(sc.forecast_incident)]=1.0
        sev=sc.forecast_severity
        risk=sc.forecast_severity*sc.forecast_quality
    elif not preincident:
        one[INCIDENTS.index(sc.incident)]=1.0
        sev=sc.severity; risk=sc.severity if not dt else sc.forecast_severity*sc.forecast_quality
    else:
        sev=0.; risk=0.
    load_ratio=sc.base_load/sc.capacity
    return np.array([*one,load_ratio,sev,sc.cascade_risk,sc.heterogeneity,risk,float(dt),
                     global_context[0],global_context[1]],dtype=np.float32)

def graph_observation(sc:Scenario, dt:bool, preincident:bool=False, confidence_aware:bool=False):
    topo=TOPOLOGIES[sc.site]
    rng=np.random.default_rng(sc.seed+17)
    n=topo.n
    capacities=np.clip(sc.capacity+rng.normal(0,.08,n),.55,1.45)
    loads=np.clip(sc.base_load+rng.normal(0,.06,n),.15,1.10)
    service=np.clip(1.0-.24*(loads/np.maximum(capacities,.1))+rng.normal(0,.025,n),.35,1.0)
    compromised=np.zeros(n,dtype=np.float32)
    target=np.zeros(n,dtype=np.float32); target[sc.target_node]=1.0
    if sc.incident=="compromised_node" and not preincident:
        compromised[sc.target_node]=1.0
    local_risk=np.zeros(n,dtype=np.float32)
    if preincident and dt:
        local_risk[sc.target_node]=sc.forecast_severity*sc.forecast_quality
    elif not preincident:
        local_risk[sc.target_node]=sc.severity
    X=np.stack([loads/np.maximum(capacities,.1), capacities, service, topo.degree_norm,
                compromised,target,local_risk],axis=1).astype(np.float32)
    g=flat_state(sc,dt,(0,0),preincident)
    if confidence_aware:
        q = sc.forecast_quality if dt else 0.0
        g=np.concatenate([g,np.array([q],dtype=np.float32)])
    return X,topo.A_norm.copy(),g

class FlatQNet(nn.Module):
    def __init__(self,nin=13,nout=len(ACTIONS)):
        super().__init__(); self.net=nn.Sequential(nn.Linear(nin,48),nn.ReLU(),nn.Linear(48,48),nn.ReLU(),nn.Linear(48,nout))
    def forward(self,x): return self.net(x)

class GraphQNet(nn.Module):
    """Two-layer message-passing DQN with target-conditioned and global graph pooling."""
    def __init__(self,node_dim=7,global_dim=14,nout=len(ACTIONS)):
        super().__init__()
        self.self1=nn.Linear(node_dim,32); self.neigh1=nn.Linear(node_dim,32)
        self.self2=nn.Linear(32,32); self.neigh2=nn.Linear(32,32)
        self.norm1=nn.LayerNorm(32); self.norm2=nn.LayerNorm(32)
        # target embedding + mean graph embedding + max graph embedding + global state
        self.head=nn.Sequential(nn.Linear(32*3+global_dim,64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,nout))
    def forward(self,x,adj,g):
        h=F.relu(self.norm1(self.self1(x)+self.neigh1(torch.bmm(adj,x))))
        h=F.relu(self.norm2(self.self2(h)+self.neigh2(torch.bmm(adj,h))))
        target_mask=x[:,:,5:6]
        target_emb=(h*target_mask).sum(1)/(target_mask.sum(1).clamp_min(1.0))
        mean_emb=h.mean(1)
        max_emb=h.max(1).values
        return self.head(torch.cat([target_emb,mean_emb,max_emb,g],dim=1))

class FlatAgent:
    def __init__(self,seed,nin=13,lr=1.5e-3):
        torch.manual_seed(seed); self.rng=random.Random(seed); self.online=FlatQNet(nin); self.target=FlatQNet(nin)
        self.target.load_state_dict(self.online.state_dict()); self.opt=torch.optim.Adam(self.online.parameters(),lr=lr)
        self.buf=[]; self.eps=1.0; self.learn_steps=0
    def act(self,s,explore=True):
        if explore and self.rng.random()<self.eps:return self.rng.randrange(len(ACTIONS))
        with torch.no_grad():return int(self.online(torch.tensor(s).unsqueeze(0)).argmax(1).item())
    def add(self,*x): self.buf.append(x); self.buf=self.buf[-12000:]
    def learn(self,batch=48):
        if len(self.buf)<batch:return
        b=self.rng.sample(self.buf,batch); s,a,r,ns,d=zip(*b)
        s=torch.tensor(np.asarray(s),dtype=torch.float32); ns=torch.tensor(np.asarray(ns),dtype=torch.float32)
        a=torch.tensor(a);r=torch.tensor(r,dtype=torch.float32);d=torch.tensor(d,dtype=torch.float32)
        q=self.online(s).gather(1,a[:,None]).squeeze(1)
        with torch.no_grad():
            na=self.online(ns).argmax(1,keepdim=True);nq=self.target(ns).gather(1,na).squeeze(1);y=r+.95*(1-d)*nq
        loss=F.smooth_l1_loss(q,y);self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.online.parameters(),5);self.opt.step()
        self.learn_steps+=1
        if self.learn_steps%80==0:self.sync()
    def end(self):self.eps=max(.04,self.eps*.992)
    def sync(self):self.target.load_state_dict(self.online.state_dict())
    def weights(self):return {k:v.detach().clone() for k,v in self.online.state_dict().items()}
    def set_weights(self,w):self.online.load_state_dict(w);self.target.load_state_dict(w)

class GraphAgent:
    def __init__(self,seed,lr=7e-4):
        torch.manual_seed(seed);self.rng=random.Random(seed);self.online=GraphQNet();self.target=GraphQNet()
        self.target.load_state_dict(self.online.state_dict());self.opt=torch.optim.Adam(self.online.parameters(),lr=lr)
        self.buf=[];self.eps=1.0;self.learn_steps=0
    def act(self,obs,explore=True):
        if explore and self.rng.random()<self.eps:return self.rng.randrange(len(ACTIONS))
        x,adj,g=obs
        with torch.no_grad():
            q=self.online(torch.tensor(x).unsqueeze(0),torch.tensor(adj).unsqueeze(0),torch.tensor(g).unsqueeze(0))
            return int(q.argmax(1).item())
    def add(self,*x):self.buf.append(x);self.buf=self.buf[-12000:]
    def learn(self,batch=32):
        if len(self.buf)<batch:return
        b=self.rng.sample(self.buf,batch); obs,a,r,nobs,d=zip(*b)
        x=torch.tensor(np.asarray([o[0] for o in obs]),dtype=torch.float32)
        adj=torch.tensor(np.asarray([o[1] for o in obs]),dtype=torch.float32)
        g=torch.tensor(np.asarray([o[2] for o in obs]),dtype=torch.float32)
        nx=torch.tensor(np.asarray([o[0] for o in nobs]),dtype=torch.float32)
        nadj=torch.tensor(np.asarray([o[1] for o in nobs]),dtype=torch.float32)
        ng=torch.tensor(np.asarray([o[2] for o in nobs]),dtype=torch.float32)
        a=torch.tensor(a);r=torch.tensor(r,dtype=torch.float32);d=torch.tensor(d,dtype=torch.float32)
        q=self.online(x,adj,g).gather(1,a[:,None]).squeeze(1)
        with torch.no_grad():
            na=self.online(nx,nadj,ng).argmax(1,keepdim=True);nq=self.target(nx,nadj,ng).gather(1,na).squeeze(1);y=r+.95*(1-d)*nq
        loss=F.smooth_l1_loss(q,y);self.opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.online.parameters(),5);self.opt.step()
        self.learn_steps+=1
        if self.learn_steps%80==0:self.sync()
    def end(self):self.eps=max(.04,self.eps*.992)
    def sync(self):self.target.load_state_dict(self.online.state_dict())
    def weights(self):return {k:v.detach().clone() for k,v in self.online.state_dict().items()}
    def set_weights(self,w):self.online.load_state_dict(w);self.target.load_state_dict(w)

def fedavg(weighted):
    total=sum(n for _,n in weighted);out={}
    for k in weighted[0][0]:out[k]=sum(w[k].float()*(n/total) for w,n in weighted)
    return out

def preferred_action(sc:Scenario)->str:
    """Scenario-dependent recovery choice used by the simulator.

    The target-node topology and operating condition now affect which mitigation
    is most effective. This makes graph context operationally relevant rather
    than merely adding a topology-correlated penalty to the outcome.
    """
    high_topology = sc.topology_vulnerability >= 0.70
    high_severity = sc.severity >= 0.78
    load_ratio = sc.base_load / max(sc.capacity, 1e-6)
    if sc.incident == "node_failure":
        return "replicate" if (high_topology or high_severity) else "restart"
    if sc.incident == "load_surge":
        return "reroute" if (load_ratio >= 0.72 or high_topology) else "replicate"
    if sc.incident == "link_failure":
        return "reroute" if high_topology else "repair_link"
    if sc.incident == "service_degradation":
        return "replicate" if (high_severity or high_topology) else "restart"
    return "isolate"

def transition(sc:Scenario,action:str,dt:bool,proactive:bool=False):
    preferred=preferred_action(sc)
    correct=(action==preferred)
    forecast_correct=(sc.forecast_incident==sc.incident)
    proactive_ok=dt and proactive and correct and forecast_correct
    eff_sev=sc.severity*(.76 if proactive_ok else 1.0)
    eff_cascade=sc.cascade_risk*(.70 if proactive_ok else 1.0)

    # Context-dependent mitigation effectiveness. The same incident can require
    # a different action at a highly connected target than at a peripheral one.
    high_topology = sc.topology_vulnerability >= 0.70
    high_severity = sc.severity >= 0.78
    load_ratio = sc.base_load/max(sc.capacity,1e-6)
    effects={a:-.20 for a in ACTIONS}; effects['none']=0.0
    if sc.incident=='node_failure':
        effects['restart']=.90 if not (high_topology or high_severity) else .58
        effects['replicate']=.92 if (high_topology or high_severity) else .45
    elif sc.incident=='load_surge':
        effects['reroute']=.90 if (load_ratio>=.72 or high_topology) else .62
        effects['replicate']=.76 if (load_ratio<.72 and not high_topology) else .42
    elif sc.incident=='link_failure':
        effects['repair_link']=.92 if not high_topology else .58
        effects['reroute']=.88 if high_topology else .40
    elif sc.incident=='service_degradation':
        effects['replicate']=.88 if (high_severity or high_topology) else .56
        effects['restart']=.82 if not (high_severity or high_topology) else .48
    elif sc.incident=='compromised_node':
        effects['isolate']=.92
    effectiveness=effects[action]

    topo_penalty=.18*sc.topology_vulnerability*eff_cascade
    residual=np.clip(eff_sev*(1-effectiveness)+.30*eff_cascade+topo_penalty-(.16 if correct else 0),0,1.7)
    unresolved=residual>.50
    sla=max(0.0,sc.base_load+residual*.70+.05*sc.topology_vulnerability-sc.capacity)
    latency=float(min(10,1+round(7*min(residual,1.0))))
    containment=float(min(10,1+round(5*min(eff_cascade+.10*sc.topology_vulnerability if not correct else residual,1.0))))
    resilience=float(np.clip(1-.46*residual-.25*sla-.09*eff_cascade-.05*sc.topology_vulnerability,0,1))
    cost=ACTION_COST[action]
    success=(not unresolved) and sla<.08 and resilience>.58
    reward=2.4*resilience+1.2*float(success)-1.0*sla-.55*cost-.7*float(unresolved)
    return dict(success=int(success),unresolved=int(unresolved),sla_violations=float(sla),recovery_latency=latency,
                containment_time=containment,resilience_score=resilience,action_cost=cost,reward=float(reward),
                residual_severity=float(residual),forecast_correct=int(forecast_correct),correct_action=int(correct))

def run_episode(sc,agent,dt,graph=False,central=False,train=True,confidence_aware=False):
    glob=(sc.base_load/sc.capacity,sc.cascade_risk) if central else (0,0)
    pre=graph_observation(sc,dt,preincident=dt,confidence_aware=confidence_aware) if graph else flat_state(sc,dt,glob,preincident=dt)
    a=agent.act(pre,explore=train);action=ACTIONS[a]
    res=transition(sc,action,dt,proactive=dt)
    post=graph_observation(sc,dt,preincident=False,confidence_aware=confidence_aware) if graph else flat_state(sc,dt,glob,preincident=False)
    if train:
        agent.add(pre,a,res['reward'],post,True);agent.learn();agent.end()
    return res,action

def train_local(seed,episodes=170):
    agents=[FlatAgent(seed+100*s) for s in range(3)];fac=ScenarioFactory(seed+77)
    for site,a in enumerate(agents):
        for ep in range(episodes):run_episode(fac.sample(site,ep),a,False,False,False,True)
        a.sync()
    return agents,0

def train_fed_flat(seed,dt=True,rounds=7,local_eps=20):
    agents=[FlatAgent(seed+100*s) for s in range(3)];fac=ScenarioFactory(seed+91);global_w=agents[0].weights();comm=0
    for rnd in range(rounds):
        local=[]
        for site,a in enumerate(agents):
            a.set_weights(global_w);before=len(a.buf)
            for ep in range(local_eps):run_episode(fac.sample(site,rnd*local_eps+ep),a,dt,False,False,True)
            a.sync();local.append((a.weights(),max(1,len(a.buf)-before)))
        global_w=fedavg(local);npar=sum(v.numel() for v in global_w.values());comm+=2*3*npar
    for a in agents:a.set_weights(global_w)
    return agents,comm

def train_fed_graph(seed,dt=True,rounds=7,local_eps=20,quality_randomization=True):
    agents=[GraphAgent(seed+100*s) for s in range(3)]
    fac=ScenarioFactory(seed+91,quality_randomization=(dt and quality_randomization))
    global_w=agents[0].weights();comm=0
    for rnd in range(rounds):
        local=[]
        for site,a in enumerate(agents):
            a.set_weights(global_w);before=len(a.buf)
            for ep in range(local_eps):run_episode(fac.sample(site,rnd*local_eps+ep),a,dt,True,False,True,confidence_aware=True)
            a.sync();local.append((a.weights(),max(1,len(a.buf)-before)))
        global_w=fedavg(local);npar=sum(v.numel() for v in global_w.values());comm+=2*3*npar
    for a in agents:a.set_weights(global_w)
    return agents,comm

def train_central(seed,episodes=510):
    a=FlatAgent(seed+500);fac=ScenarioFactory(seed+101)
    for ep in range(episodes):
        site=ep%3;run_episode(fac.sample(site,ep),a,False,False,True,True)
    a.sync();return [a,a,a],0

def choose_baseline(sc,method,rng):
    if method=='no_healing':return 'none'
    if method=='random':return rng.choice(ACTIONS)
    if method=='rule_based':
        return {"node_failure":"restart","load_surge":"reroute","link_failure":"reroute",
                "service_degradation":"restart","compromised_node":"isolate"}[sc.incident]
    raise ValueError(method)

def train_method(method,seed):
    if method=='local_dqn':return train_local(seed)
    if method=='centralized_dqn':return train_central(seed)
    if method=='fedrl_no_dt':return train_fed_flat(seed,False)
    if method=='twinheal_flat':return train_fed_flat(seed,True)
    if method=='graph_fedrl_no_dt':return train_fed_graph(seed,False,quality_randomization=False)
    if method=='twinheal_graph_refined':return train_fed_graph(seed,True,quality_randomization=False)
    return [None]*3,0

def evaluate_with_agents(method,seed,agents,comm,n_eval=45,force_quality=None,
                         severity_shift=0.0,load_shift=0.0,cascade_shift=0.0,scenario_tag='nominal'):
    fac=ScenarioFactory(900000+seed,force_quality=force_quality,severity_shift=severity_shift,
                        load_shift=load_shift,cascade_shift=cascade_shift)
    rows=[]
    for site in range(3):
        for ep in range(n_eval):
            sc=fac.sample(site,ep);rng=random.Random(sc.seed)
            if method in ('no_healing','random','rule_based'):
                action=choose_baseline(sc,method,rng);res=transition(sc,action,False,False)
            else:
                dt=method in ('twinheal_flat','twinheal_graph_refined')
                graph=method in ('graph_fedrl_no_dt','twinheal_graph_refined')
                glob=(sc.base_load/sc.capacity,sc.cascade_risk) if method=='centralized_dqn' else (0,0)
                obs=graph_observation(sc,dt,preincident=dt,confidence_aware=graph) if graph else flat_state(sc,dt,glob,preincident=dt)
                action=ACTIONS[agents[site].act(obs,False)];res=transition(sc,action,dt,proactive=dt)
            rows.append({**res,'method':method,'training_seed':seed,'site_id':site,'evaluation_case':ep,
                         'incident_type':sc.incident,'severity':sc.severity,'target_node':sc.target_node,
                         'topology_vulnerability':sc.topology_vulnerability,'forecast_quality':sc.forecast_quality,
                         'action':action,'communication_parameters':comm,'scenario':scenario_tag})
    return rows

def evaluate(method,seed,n_eval=45,**kwargs):
    agents,comm=train_method(method,seed)
    return evaluate_with_agents(method,seed,agents,comm,n_eval=n_eval,**kwargs)

def ci95(x):
    x=np.asarray(x,float)
    if len(x)<=1:return 0.0
    critical=float(student_t.ppf(0.975,df=len(x)-1))
    return critical*x.std(ddof=1)/math.sqrt(len(x))

def summarize(raw):
    seed=raw.groupby(['scenario','method','training_seed']).agg(
      recovery_success_rate=('success','mean'),unresolved_incident_ratio=('unresolved','mean'),
      recovery_latency=('recovery_latency','mean'),containment_time=('containment_time','mean'),
      sla_violations=('sla_violations','mean'),resilience_score=('resilience_score','mean'),
      action_cost=('action_cost','mean'),communication_parameters=('communication_parameters','max'),
      communication_bytes=('communication_bytes','max'),communication_mb=('communication_mb','max'),
      mean_reward=('reward','mean'),forecast_accuracy=('forecast_correct','mean'),correct_action_rate=('correct_action','mean')).reset_index()
    metrics=['recovery_success_rate','unresolved_incident_ratio','recovery_latency','containment_time','sla_violations','resilience_score','action_cost','mean_reward','forecast_accuracy','correct_action_rate']
    out=[]
    for (scenario,method),d in seed.groupby(['scenario','method']):
        r={'scenario':scenario,'method':method,'n_training_seeds':len(d),'communication_parameters':d.communication_parameters.max(),'communication_bytes':d.communication_bytes.max(),'communication_mb':d.communication_mb.max()}
        for m in metrics:r[m+'_mean']=d[m].mean();r[m+'_ci95']=ci95(d[m])
        out.append(r)
    return seed,pd.DataFrame(out)

def plot_metric(seed,order,labels,metric,title,ylabel,path,scenario='nominal'):
    vals=[];errs=[]
    for m in order:
        d=seed[(seed.method==m)&(seed.scenario==scenario)][metric];vals.append(d.mean());errs.append(ci95(d))
    plt.figure(figsize=(10,5.3));plt.bar(labels,vals,yerr=errs,capsize=4);plt.xticks(rotation=25,ha='right');plt.ylabel(ylabel);plt.title(title);plt.tight_layout();plt.savefig(path,dpi=220);plt.close()


def load_config(path:Path):
    with open(path, 'r', encoding='utf-8') as f:
        cfg=json.load(f)
    if int(cfg.get('fog_sites',3)) != 3:
        raise ValueError('Current simulator defines exactly 3 heterogeneous fog-site topologies; set fog_sites=3.')
    if int(cfg.get('nodes_per_site',12)) != 12:
        raise ValueError('Current topology implementation defines 12 nodes per site; set nodes_per_site=12.')
    return cfg

def add_communication_units(df):
    out=df.copy()
    # Model parameters are exchanged as float32 tensors in the current PyTorch implementation.
    out['communication_bytes']=out['communication_parameters'].astype(float)*4.0
    out['communication_mb']=out['communication_bytes']/1_000_000.0
    return out

def write_protocol_snapshot(cfg, outdir:Path):
    snap={
        'config_source':'configs/default.json',
        'matched_evaluation_streams':True,
        'scenario_stream_seed_rule':'900000 + training_seed; identical across compared methods',
        'confidence_interval':'two-sided Student-t 95% CI over seed-level aggregates',
        'communication_accounting':'float32 model-parameter transmissions; upload + redistribution at each FedAvg round',
        'limitations':[
            'simulation-based digital twin; no real-network deployment validation',
            'three fixed 12-node site topologies in the current study',
            'communication metric excludes protocol/header overhead and compression'
        ],
        'configuration':cfg
    }
    (outdir/'evaluation_protocol.json').write_text(json.dumps(snap,indent=2),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--config',type=Path,default=Path('configs/default.json'))
    args=ap.parse_args()
    cfg=load_config(args.config)
    args.out.mkdir(parents=True,exist_ok=True);figdir=args.out.parent/'figures';figdir.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    methods=['no_healing','random','rule_based','local_dqn','centralized_dqn','fedrl_no_dt','twinheal_flat','graph_fedrl_no_dt','twinheal_graph_refined']
    labels=['No healing','Random','Rule based','Local DQN','Centralized DQN','FedRL no DT','TwinHeal flat','Graph-FedRL no DT','Refined Graph+DT']
    seeds=[int(x) for x in cfg['training_seeds']];rows=[];trained={}
    nominal_n=int(cfg['nominal_evaluation_cases_per_site'])
    robust_n=int(cfg['robustness_evaluation_cases_per_site'])
    qualities=[float(x) for x in cfg['forecast_quality_levels']]
    write_protocol_snapshot(cfg,args.out)
    for seed in seeds:
        for method in methods:
            print(seed,method,flush=True)
            agents,comm=train_method(method,seed)
            trained[(seed,method)]=(agents,comm)
            rows.extend(evaluate_with_agents(method,seed,agents,comm,n_eval=nominal_n))
    nominal=add_communication_units(pd.DataFrame(rows))
    nominal.to_csv(args.out/'nominal_raw_results.csv',index=False)
    seed_nom,summ_nom=summarize(nominal)
    seed_nom.to_csv(args.out/'nominal_seed_level_results.csv',index=False)
    summ_nom.to_csv(args.out/'nominal_summary_mean_ci.csv',index=False)

    # Controlled robustness conditions use the same trained policies and held-out scenario streams.
    rcfg=cfg['robustness_conditions']
    stress_specs={
        'high_severity':dict(severity_shift=float(rcfg['high_severity']['severity_shift'])),
        'high_load':dict(load_shift=float(rcfg['high_load']['load_shift'])),
        'high_cascade':dict(cascade_shift=float(rcfg['high_cascade']['cascade_shift'])),
        'degraded_forecast':dict(force_quality=float(rcfg['degraded_forecast']['forecast_quality'])),
    }
    robust_rows=[]
    focus=['centralized_dqn','fedrl_no_dt','twinheal_flat','graph_fedrl_no_dt','twinheal_graph_refined']
    for seed in seeds:
        for method in focus:
            agents,comm=trained[(seed,method)]
            for tag,kw in stress_specs.items():
                robust_rows.extend(evaluate_with_agents(method,seed,agents,comm,n_eval=robust_n,scenario_tag=tag,**kw))
    robust=add_communication_units(pd.DataFrame(robust_rows));robust.to_csv(args.out/'robustness_raw_results.csv',index=False)
    seed_rob,summ_rob=summarize(robust);seed_rob.to_csv(args.out/'robustness_seed_level_results.csv',index=False);summ_rob.to_csv(args.out/'robustness_summary_mean_ci.csv',index=False)

    # Forecast-quality sensitivity for the refined graph+DT policy.
    sens=[]
    for seed in seeds:
        agents,comm=trained[(seed,'twinheal_graph_refined')]
        for q in qualities:
            r=evaluate_with_agents('twinheal_graph_refined',seed,agents,comm,n_eval=robust_n,force_quality=q,scenario_tag=f'forecast_{q:.2f}')
            d=pd.DataFrame(r);sens.append({'training_seed':seed,'quality':q,'recovery_success_rate':d.success.mean(),
                'resilience_score':d.resilience_score.mean(),'sla_violations':d.sla_violations.mean(),
                'forecast_accuracy':d.forecast_correct.mean(),'correct_action_rate':d.correct_action.mean()})
    sens=pd.DataFrame(sens);sens.to_csv(args.out/'forecast_quality_sensitivity.csv',index=False)
    qagg=sens.groupby('quality').agg(resilience=('resilience_score','mean'),resilience_ci=('resilience_score',ci95),
        success=('recovery_success_rate','mean'),success_ci=('recovery_success_rate',ci95),
        sla=('sla_violations','mean'),sla_ci=('sla_violations',ci95),forecast_accuracy=('forecast_accuracy','mean'),
        correct_action_rate=('correct_action_rate','mean')).reset_index()
    qagg.to_csv(args.out/'forecast_quality_sensitivity_summary.csv',index=False)

    plot_metric(seed_nom,methods,labels,'recovery_success_rate','Recovery success under nominal evaluation','Rate',figdir/'recovery_success_rate.png')
    plot_metric(seed_nom,methods,labels,'resilience_score','Resilience under nominal evaluation','Score',figdir/'resilience_score.png')
    plot_metric(seed_nom,methods,labels,'sla_violations','SLA violations under nominal evaluation','Mean violation magnitude',figdir/'sla_violations.png')
    plot_metric(seed_nom,methods,labels,'recovery_latency','Recovery latency under nominal evaluation','Decision epochs',figdir/'recovery_latency.png')
    plot_metric(seed_nom,methods,labels,'unresolved_incident_ratio','Unresolved incident ratio under nominal evaluation','Ratio',figdir/'unresolved_incident_ratio.png')
    plot_metric(seed_nom,methods,labels,'containment_time','Containment time under nominal evaluation','Decision epochs',figdir/'containment_time.png')
    # Communication is reported separately because non-federated baselines do not exchange model parameters.
    comm_methods=['fedrl_no_dt','twinheal_flat','graph_fedrl_no_dt','twinheal_graph_refined']
    comm_labels=['FedRL no DT','TwinHeal flat','Graph-FedRL no DT','Refined Graph+DT']
    comm_vals=[seed_nom[(seed_nom.method==m)&(seed_nom.scenario=='nominal')].communication_mb.max() for m in comm_methods]
    plt.figure(figsize=(7.5,4.8));plt.bar(comm_labels,comm_vals);plt.ylabel('Model communication (MB)');plt.title('Federated model communication per training run');plt.xticks(rotation=20,ha='right');plt.tight_layout();plt.savefig(figdir/'communication_cost_mb.png',dpi=220);plt.close()
    summ_nom.sort_values('method').to_csv(args.out/'baseline_comparison_nominal.csv',index=False)
    ab=['fedrl_no_dt','twinheal_flat','graph_fedrl_no_dt','twinheal_graph_refined'];abl=['FedRL no DT','TwinHeal flat','Graph-FedRL no DT','Refined Graph+DT']
    plot_metric(seed_nom,ab,abl,'resilience_score','Architecture ablation: resilience','Score',figdir/'architecture_ablation_resilience.png')
    plot_metric(seed_nom,ab,abl,'recovery_success_rate','Architecture ablation: recovery success','Rate',figdir/'architecture_ablation_recovery.png')
    plt.figure(figsize=(7.2,4.8));plt.errorbar(qagg.quality,qagg.resilience,yerr=qagg.resilience_ci,marker='o',capsize=4);plt.xlabel('Configured digital-twin forecast quality');plt.ylabel('Resilience score');plt.title('Forecast-quality sensitivity');plt.ylim(0,1);plt.tight_layout();plt.savefig(figdir/'forecast_quality_sensitivity.png',dpi=220);plt.close()

    # Compact robustness plot for refined method only.
    r=seed_rob[seed_rob.method=='twinheal_graph_refined'].groupby('scenario').resilience_score.agg(['mean']).reset_index()
    order=['high_severity','high_load','high_cascade','degraded_forecast'];
    vals=[seed_rob[(seed_rob.method=='twinheal_graph_refined')&(seed_rob.scenario==s)].resilience_score.mean() for s in order]
    errs=[ci95(seed_rob[(seed_rob.method=='twinheal_graph_refined')&(seed_rob.scenario==s)].resilience_score) for s in order]
    plt.figure(figsize=(8,4.8));plt.bar(['High severity','High load','High cascade','Forecast q=0.60'],vals,yerr=errs,capsize=4);plt.ylabel('Resilience score');plt.title('Refined Graph+DT robustness checks');plt.xticks(rotation=20,ha='right');plt.tight_layout();plt.savefig(figdir/'robustness_resilience.png',dpi=220);plt.close()

    print('\nNOMINAL SUMMARY\n',summ_nom.to_string(index=False))
    print('\nROBUSTNESS SUMMARY\n',summ_rob.to_string(index=False))
    print('\nFORECAST QUALITY\n',qagg.to_string(index=False))

if __name__=='__main__':main()
