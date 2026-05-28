#!/usr/bin/env python3
import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, os
CSV='results.csv'
if not os.path.exists(CSV): print(f"Error: {CSV} not found"); exit(1)
df=pd.read_csv(CSV)
colors={'naive':'#e74c3c','41warp':'#3498db','opt':'#2ecc71','tiled':'#f39c12','tiled_v2':'#9b59b6','pipeV':'#e67e22','splitkv':'#8e44ad'}
markers={'naive':'s-','41warp':'o-','opt':'D-','tiled':'^-','tiled_v2':'v-','pipeV':'h-','splitkv':'*-'}
kernels=['naive','41warp','opt','tiled','tiled_v2','pipeV','splitkv']
head_dims=sorted(df['head_dim'].unique())
fig,axes=plt.subplots(1,len(head_dims),figsize=(5*len(head_dims),4.5))
if len(head_dims)==1: axes=[axes]
for idx,hd in enumerate(head_dims):
    ax=axes[idx];subset=df[df['head_dim']==hd]
    for k in kernels:
        kd=subset[subset['kernel']==k]
        if len(kd): ax.plot(kd['seqlen'],kd['time_ms'],markers.get(k,'o-'),color=colors.get(k,'#000'),label=k,markersize=6,linewidth=1.5)
    ax.set_xlabel('SeqLen');ax.set_ylabel('Time (ms)');ax.set_title(f'head_dim={hd}');ax.legend();ax.grid(True,alpha=0.3);ax.set_xscale('log',base=2)
plt.tight_layout();plt.savefig('bench_time.png',dpi=150,bbox_inches='tight');print("Saved bench_time.png")
fig,axes=plt.subplots(1,len(head_dims),figsize=(5*len(head_dims),4.5))
if len(head_dims)==1: axes=[axes]
for idx,hd in enumerate(head_dims):
    ax=axes[idx];subset=df[df['head_dim']==hd]
    for k in kernels:
        kd=subset[subset['kernel']==k]
        if len(kd): ax.plot(kd['seqlen'],kd['tflops'],markers.get(k,'o-'),color=colors.get(k,'#000'),label=k,markersize=6,linewidth=1.5)
    ax.set_xlabel('SeqLen');ax.set_ylabel('TFLOPS');ax.set_title(f'head_dim={hd}');ax.legend();ax.grid(True,alpha=0.3);ax.set_xscale('log',base=2)
plt.tight_layout();plt.savefig('throughput.png',dpi=150,bbox_inches='tight');print("Saved throughput.png")
print("Done")
