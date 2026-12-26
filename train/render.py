"""GIF of a policy playing in the simulator.
usage: python render.py ../extension/policy.json play.gif [--seconds 30]"""
import argparse, math, torch
from PIL import Image, ImageDraw
from evaluate import small_arena
from sim import heuristic_action, encircler_action, N_STEER, MACRO_ENCIRCLE
from ppo_model import load_actor, actor_input

dev = "cuda" if torch.cuda.is_available() else "cpu"
p = argparse.ArgumentParser()
p.add_argument("ckpt"); p.add_argument("out")
p.add_argument("--seconds", type=float, default=30); p.add_argument("--warmup", type=int, default=1200)
p.add_argument("--size", type=int, default=480); p.add_argument("--encirclers", action="store_true"); p.add_argument("--view", type=float, default=2600)
a = p.parse_args()
N, H = 64, 48
pol = load_actor(a.ckpt).to(dev)
sim = small_arena(1, N, dev, [pol], seed=7)
MACRO = pol.out.out_features - 2 > N_STEER  # 17-steer policy (n_steer = logits - 2 boost logits)
last = {}  # snake 0's latest steer index (tensor; read only when drawing a 17-steer policy's frame)
g = torch.Generator(device=dev).manual_seed(2)
if a.encirclers:
    sim.big_slots[H:] = True
    sim.reset()
COLS = [(90, 220, 120)] + [(80, 160, 255)] * (H - 1) + [(240, 120, 80)] * (N - H)

def step():
    o = sim.obs()
    with torch.no_grad():
        ls, lb = pol(actor_input(pol, o[:, :H]))
    hs, hb = encircler_action(sim, slice(H, N), o, g) if a.encirclers else heuristic_action(o[:, H:], g)
    s0 = ls.argmax(-1)
    last["s0"] = s0[0, 0]
    sim.step(torch.cat([s0, hs], 1), torch.cat([lb.argmax(-1).bool(), hb], 1))

for _ in range(a.warmup):
    step()
frames = []
n_enc = 0
W, sc = a.size, a.size / a.view
for t in range(int(a.seconds / 0.05)):
    step()
    if t % 2:
        continue
    cx, cy = sim.head[0, 0].tolist()
    img = Image.new("RGB", (W, W), (17, 21, 30))
    d = ImageDraw.Draw(img)
    tx = lambda x, y: ((x - cx) * sc + W / 2, (y - cy) * sc + W / 2)
    R = sim.Rv[0].item()
    x0, y0 = tx(-R, -R); x1, y1 = tx(R, R)
    d.ellipse([x0, y0, x1, y1], outline=(160, 40, 40), width=3)
    fp, fv = sim.food_pos[0].cpu(), sim.food_val[0].cpu()
    for (x, y), v in zip(fp.tolist(), fv.tolist()):
        if v <= 0: continue
        X, Y = tx(x, y)
        if 0 <= X < W and 0 <= Y < W:
            r = max(1, math.sqrt(v) * 0.6)
            d.ellipse([X - r, Y - r, X + r, Y + r], fill=(200, 200, 90))
    pts, valid = sim.points()
    pts, valid = pts[0].cpu(), valid[0].cpu()
    sct = sim.sct()[0].cpu()
    for n in range(N):
        rr = max(2, 14.5 * min(6, 1 + (sct[n].item() - 2) / 106) * sc)
        ps = pts[n][valid[n]].tolist()
        for x, y in ps[::-1]:
            X, Y = tx(x, y)
            if -20 <= X < W + 20 and -20 <= Y < W + 20:
                d.ellipse([X - rr, Y - rr, X + rr, Y + rr], fill=COLS[n])
        X, Y = tx(*ps[0])
        if 0 <= X < W and 0 <= Y < W:
            d.ellipse([X - rr * 0.5, Y - rr * 0.5, X + rr * 0.5, Y + rr * 0.5], fill=(255, 255, 255))
    d.text((8, 8), f"green = RL policy (len {sim.S[0,0].item():.0f})   blue = other RL   orange = scripted bots", fill=(230, 230, 230))
    if MACRO and last["s0"].item() == MACRO_ENCIRCLE:
        n_enc += 1
        rr = max(2, 14.5 * min(6, 1 + (sct[0].item() - 2) / 106) * sc) * 2.2
        d.ellipse([W / 2 - rr, W / 2 - rr, W / 2 + rr, W / 2 + rr], outline=(255, 210, 60), width=2)  # camera is on snake 0's head
        d.text((8, 22), "ENCIRCLE", fill=(255, 210, 60))
    frames.append(img)
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
print("saved", a.out, len(frames), "frames" + (f", snake 0 used ENCIRCLE in {n_enc}" if MACRO else ""))
