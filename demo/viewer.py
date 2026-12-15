"""Local rehearsal window. Simulator cases advance through inference on each timer tick."""
from collections import deque
import argparse
import secrets
import time
from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from scenarios import CASE_NAMES, CKPT, FIXED_POLICY_SEEDS, ROOT, S, Simulation, torch

MEDIA = ROOT/'demo/media'   # --export writes the case videos here; 'Full live match' plays a video you put here
SIM_CASES = (*CASE_NAMES[:2], "Swarm at both bridges (PPO)", "Swarm at both bridges (IL)")
SCENARIOS = (0, 1, 2, 2)
OPTIONS = [*SIM_CASES, 'Full live match']
TITLES = SIM_CASES
FILES = ['01 - Simulated Hog defense.mp4','02 - Simulated Barrel defense.mp4','04 - Simulated swarm defense.mp4','03 - Simulated swarm defense IL.mp4']
OWN='#494949'
RED='#a63839'
INK='#252525'
WIDTH,HEIGHT=972,674

@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)

@lru_cache(None)
def art(name,size):
    slug=name.lower().replace(' ','-')
    slug={'hero-musketeer':'musketeer-hero','evolved-cannon':'cannon-ev1','evolved-skeletons':'skeletons-ev1',
          'skeleton':'skeletons','goblin':'goblins','barbarian':'barbarians'}.get(slug,slug)
    path=ROOT/'data/card_art/cards-150'/f'{slug}.png'
    if path.exists():
        with Image.open(path) as src:
            img=src.convert('RGBA')
        img.thumbnail((size,size),Image.Resampling.LANCZOS)
        return img

def percent(value):
    if value is None:
        return '—'
    if 0 < value < .001:
        return '<0.1%'
    return f'{100 * value:.1f}%'


def board(sim,case,recording=False):
    img=Image.new('RGB',(WIDTH,HEIGHT),'white');d=ImageDraw.Draw(img)
    def label(pos,s,size=18,color=INK,bold=False,anchor=None):
        d.text(pos,str(s),font=font(size,bold),fill=color,anchor=anchor)
    def pt(x,y):return 40+(x+.5)*18, 25+(33.5-y)*18
    show_map = sim.target is not None and sim.time - sim.target[0] <= 2
    for row in range(34):
        for col in range(18):
            x=40+18*col;y=25+18*row
            color=('#d6e3bc','#dce9c5')[(row+col)%2]
            if row in (16,17):color='#8db5cb' if col not in (2,3,14,15) else '#ccb48a'
            d.rectangle((x,y,x+17,y+17),fill=color)
    if show_map:
        # Scale color to the peak of this play. Keep each square on its actual engine tile.
        heat = sim.placement_map
        intensity = np.sqrt(heat / heat.max())
        overlay = Image.new('RGBA', img.size)
        cells = ImageDraw.Draw(overlay)
        for ty,tx in np.argwhere(intensity >= 1/255):
            cx,cy = pt(tx,ty)
            cells.rectangle((cx-9,cy-9,cx+8,cy+8), fill=(163,22,132,round(235*intensity[ty,tx])))
        img.paste(overlay, mask=overlay.getchannel('A'))
    units=sorted(sim.g.get_units(),key=lambda u:not u['tower'])
    # Teams have separate marker colors. Show the live target lock for Hog when available.
    byid={u['id']:u for u in units}
    for u in units:
        if u['card_id']==15 and u['team']==1 and u['target_id'] in byid:
            t=byid[u['target_id']];d.line([pt(u['x'],u['y']),pt(t['x'],t['y'])],fill='#b20050',width=3)
    for u in units:
        x,y=pt(u['x'],u['y']); c=RED if u['team'] else OWN
        if u['tower']:
            d.rounded_rectangle((x-22,y-14,x+22,y+14),4,fill=c)
            label((x,y),int(u['hp']),13,'white',True,'mm');continue
        size=24; d.ellipse((x-12,y-12,x+12,y+12),fill=c)
        icon=art(u['name'],size)
        if icon:img.paste(icon,(round(x-icon.width/2),round(y-icon.height/2)),icon)
        else:label((x,y),u['name'][:2],11,'white',True,'mm')
        if len(units)<16 or u['building'] or u['card_id']==15:
            tx=max(40,min(362-d.textlength(u['name'],font=font(12,True)),x-12))
            d.text((tx,y+10),u['name'],font=font(12,True),fill=c,stroke_width=2,stroke_fill='#fbfbf5')
    for sp in sim.g.get_pending_spells():
        x,y=pt(sp['x'],sp['y']);d.ellipse((x-16,y-16,x+16,y+16),outline=RED if sp['team'] else OWN,width=3)
        label((x,y-24),S.info(sp['card_id'])['name'],13,INK,True,'mm')
    if show_map:
        _,x,y=sim.target;x,y=pt(x,y)
        d.ellipse((x-10,y-10,x+10,y+10),outline='white',width=5)
        d.ellipse((x-10,y-10,x+10,y+10),outline='#312031',width=2)
    label((40,646),'Policy',15,OWN,True)
    label((254,646),'Opponent',15,RED,True)

    ox = 398
    label((ox,40),TITLES[case],27,INK,True)
    source = 'Recorded simulation' if recording else 'Live model inference'
    label((ox,80),source,17)
    label((ox,112),'2 Hz decisions    10 Hz board',15)
    label((ox,162),f'{sim.time:.1f} s',18)
    label((ox+115,162),f'{sim.g.get_elixir_for_team(0):.1f} elixir',18)
    label((ox+255,162),f'{int(sim.start_hp-sim.hp())} tower HP lost',18)
    d.line((ox,202,940,202),fill='#cccccc')

    play = sim.play_probability
    heading = f'Decision {len(sim.actions)} at {sim.actions[-1][0]:.1f} s' if sim.actions else 'Decision'
    label((ox,230),heading,17)
    label((ox,258),sim.actions[-1][1] if sim.actions else sim.last,23,INK,True)
    label((ox+304,230),'Play',17)
    label((ox+304,258),percent(play),23,INK,True)
    label((ox+435,230),'Wait',17)
    label((ox+435,258),percent(None if play is None else 1-play),23,INK,True)

    label((ox,330),'Card',17,INK,True)
    label((ox+370,330),'If playing',17,INK,True,'ra')
    label((ox+540,330),'This step',17,INK,True,'ra')
    d.line((ox,358,940,358),fill='#cccccc')
    hand = sim.decision_hand if sim.decision_hand is not None else sim.g.get_hand_for_team(0)
    for i,cid in enumerate(hand):
        name = S.info(cid)['name'] if cid >= 0 else 'Empty slot'
        y = 377 + i*45
        icon = art(name,33)
        if icon: img.paste(icon,(ox,y-4),icon)
        label((ox+42,y),name,18)
        cond = sim.card_probabilities[i] if sim.card_probabilities is not None else None
        joint = (play * cond if cond is not None else 0.) if play is not None else None
        label((ox+370,y),percent(cond),18,INK,False,'ra')
        label((ox+540,y),percent(joint),18,INK,False,'ra')
    if show_map:
        _,tx,ty = sim.target
        probability = percent(float(heat[int(ty),int(tx)]))
        label((ox,582),f'Tile ({tx:.0f}, {ty:.0f}) had {probability} probability.',18)
    return img

class Window:
    def __init__(self,root,initial_case=0):
        self.root=root;self.sim=Simulation();self.job=None;self.movie=None
        root.title('Hog 2.6 simulator')
        bar=ttk.Frame(root,padding=8);bar.pack(fill='x')
        self.selector=ttk.Combobox(bar,values=OPTIONS,state='readonly',width=33);self.selector.current(initial_case);self.selector.pack(side='left')
        self.button=ttk.Button(bar,text='Run',command=self.toggle);self.button.pack(side='left',padx=8)
        ttk.Button(bar,text='Reset',command=self.reset).pack(side='left')
        self.status=tk.StringVar();ttk.Label(bar,textvariable=self.status).pack(side='right')
        self.canvas=tk.Label(root,background='white');self.canvas.pack(fill='both',expand=True)
        self.selector.bind('<<ComboboxSelected>>',lambda e:self.reset(fresh_seed=False))
        root.bind('<space>',lambda e:self.toggle())
        root.bind('<Escape>',lambda e:root.attributes('-fullscreen',False))
        root.bind('<Configure>',self.resize)
        self.image=None;self.reset(fresh_seed=False)

    def resize(self,event):
        if event.widget==self.canvas and self.image is not None:self.paint(self.image)

    def paint(self,img):
        self.image=img
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        if w>4 and h>4:
            scale=min(w/img.width,h/img.height);img=img.resize((max(1,int(img.width*scale)),max(1,int(img.height*scale))),Image.Resampling.BILINEAR)
        self.photo=ImageTk.PhotoImage(img);self.canvas.configure(image=self.photo)

    def reset(self, *, fresh_seed=True):
        self.pause()
        self.frames=deque()
        if self.movie is not None:self.movie.release();self.movie=None
        idx=self.selector.current()
        if idx < len(SIM_CASES):
            policy_seed = None
            if fresh_seed and SCENARIOS[idx] not in FIXED_POLICY_SEEDS:
                policy_seed = secrets.randbits(63)
            self.sim.reset(SCENARIOS[idx], policy_seed=policy_seed, imitation=idx == 3)
            self.paint(board(self.sim,idx))
            self.status.set('Ready')
        else:
            path = MEDIA / 'Full live match.mp4'
            if not path.exists():
                path = MEDIA / '05 - Full phone win 3-1.mp4'
            self.movie=cv2.VideoCapture(str(path))
            if not self.read_frame():raise RuntimeError(f'Cannot open {path}')
            self.status.set('Recorded phone match')
        self.ended=False

    def read_frame(self):
        ok,bgr=self.movie.read()
        if ok:self.paint(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
        return ok

    def pause(self):
        if self.job is not None:self.root.after_cancel(self.job);self.job=None
        self.button.configure(text='Run')

    def toggle(self):
        if self.job is not None:self.pause();return
        if self.ended:self.reset()
        self.deadline=time.monotonic();self.button.configure(text='Pause');self.advance()

    def advance(self):
        if self.movie is None:
            if not self.frames:
                case = self.selector.current()
                self.sim.step(lambda: self.frames.append(board(self.sim, case)))
            self.paint(self.frames.popleft())
            self.ended = self.sim.done and not self.frames
            ms = 100
            self.status.set('Finished' if self.ended else '')
        else:
            self.ended=not self.read_frame();ms=round(1000/self.movie.get(cv2.CAP_PROP_FPS))
        if self.ended:self.job=None;self.button.configure(text='Run again')
        else:
            self.deadline+=ms/1000
            self.job=self.root.after(max(1,round((self.deadline-time.monotonic())*1000)),self.advance)

def export(cases):
    s=Simulation();MEDIA.mkdir(exist_ok=True)
    for case in cases:
        file = FILES[case]
        s.reset(SCENARIOS[case], imitation=case == 3);writer=cv2.VideoWriter(str(MEDIA/file),cv2.VideoWriter_fourcc(*'avc1'),10,(WIDTH,HEIGHT));assert writer.isOpened()
        def write(n):
            frame=cv2.cvtColor(np.array(board(s,case,recording=True)),cv2.COLOR_RGB2BGR)
            for _ in range(n):writer.write(frame)
        write(10)
        while not s.done:
            s.step(lambda: write(1))
        write(15);writer.release();print(file,s.history,int(s.start_hp-s.hp()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--export',action='store_true')
    p.add_argument('--case',choices=(*SIM_CASES, CASE_NAMES[2]),help='Start with or export this simulator scenario')
    a=p.parse_args()
    torch.set_num_threads(1)
    selected = SIM_CASES[2] if a.case == CASE_NAMES[2] else a.case
    case = SIM_CASES.index(selected) if selected else 0
    if a.export:export([case] if a.case else range(len(FILES)))
    else:
        root=tk.Tk();root.geometry('1000x740');app=Window(root,case);root.mainloop()
