import base64, json, os
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim import OBS_DIM, N_STEER, ACT_OFFSETS, K, N_SCALARS, MACROS


class Actor(nn.Module):
    """obs -> (steer logits [..., n_steer], boost logits [..., 2]). n_steer = 16 (ACT_OFFSETS) or 17 (+ the ENCIRCLE
    macro, sim.MACRO_ENCIRCLE); the out layer holds the steer rows first, then the 2 boost rows.
    in_dim = OBS_DIM (298, observation v1) or sim.OBS_V2 (401: v1 + the FAR block); feed it actor_input(actor, obs)
    when the observation may be wider than the actor (a v1 actor in an obs_v2 sim reads obs[..., :298])."""

    def __init__(self, h1=512, h2=256, n_steer=N_STEER, in_dim=OBS_DIM):
        super().__init__()
        self.n_steer, self.in_dim = n_steer, in_dim
        self.l1, self.l2 = nn.Linear(in_dim, h1), nn.Linear(h1, h2)
        self.out = nn.Linear(h2, n_steer + 2)
        nn.init.orthogonal_(self.out.weight, 0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x = F.relu(self.l2(F.relu(self.l1(x))))
        o = self.out(x)
        return o[..., : self.n_steer], o[..., self.n_steer :]


class Critic(nn.Module):
    def __init__(self, h=512, in_dim=OBS_DIM):
        super().__init__()
        self.in_dim = in_dim
        self.net = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)[..., 0]


def dist(actor, obs):
    ls, lb = actor(obs)
    return torch.distributions.Categorical(logits=ls), torch.distributions.Categorical(logits=lb)


def steer_count(state_dict):
    """Number of steering logits of an Actor state dict (out layer rows minus the 2 boost rows)."""
    return state_dict["out.weight"].shape[0] - 2


def insert_steer_rows(t, n_old, n_new, fill):
    """t: out-layer tensor (weight [n_old+2, h] or bias [n_old+2]); returns it with n_new - n_old rows filled with
    `fill` (a number, or a tensor broadcastable to one row) inserted after the steer rows, before the 2 boost rows."""
    add = n_new - n_old
    rows = t.new_zeros((add,) + tuple(t.shape[1:])) + fill
    return torch.cat([t[:n_old], rows.to(t.dtype), t[n_old:]], 0)


def expand_actor(state_dict, n_steer_new=N_STEER + 1, bias=-2.0):
    """Warm-start a wider Actor from an old state dict: new steer rows (zero weights, `bias`) go in BEFORE the 2 boost
    rows, so every old steer and boost logit is unchanged and each new action starts at logit `bias`. Returns a new
    state dict (the input is not modified); returns it unchanged if it already has n_steer_new steer logits."""
    n_old = steer_count(state_dict)
    if n_old == n_steer_new:
        return state_dict
    if n_old > n_steer_new:
        raise ValueError(f"cannot shrink an Actor from {n_old} to {n_steer_new} steering logits")
    sd = OrderedDict(state_dict)
    if hasattr(state_dict, "_metadata"):
        sd._metadata = state_dict._metadata
    sd["out.weight"] = insert_steer_rows(state_dict["out.weight"], n_old, n_steer_new, 0.0)
    sd["out.bias"] = insert_steer_rows(state_dict["out.bias"], n_old, n_steer_new, float(bias))
    return sd


def expand_adam_state(opt_state, weight_key, bias_key, n_old, n_new):
    """Adam/AdamW state dict to go with expand_actor: insert rows for the new steer logits into the moments of the
    out layer (state keys weight_key / bias_key). exp_avg starts at 0; exp_avg_sq at the mean of the old steer rows,
    so the first updates of the new rows have the usual size (a zero second moment would make them several x lr).
    Returns a new state dict; other parameters' state is shared with the input."""
    st = dict(opt_state["state"])
    for key in (weight_key, bias_key):
        if key not in st:  # optimizer has not stepped yet
            continue
        s = dict(st[key])
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in s:
                t = s[name]
                fill = 0.0 if name == "exp_avg" else t[:n_old].mean(0)
                s[name] = insert_steer_rows(t, n_old, n_new, fill)
        st[key] = s
    return {**opt_state, "state": st}


FIRST_LAYER = ("l1.weight", "net.0.weight")  # first Linear of an Actor / a Critic state dict


def first_layer_key(state_dict):
    for k in FIRST_LAYER:
        if k in state_dict:
            return k
    raise KeyError(f"not an Actor / Critic state dict (no {' or '.join(FIRST_LAYER)}; found {list(state_dict)[:6]})")


def in_dim_of(x):
    """Observation width an Actor / Critic (module or state dict) reads: its first layer's input count."""
    if isinstance(x, nn.Module):
        return (x.l1 if hasattr(x, "l1") else x.net[0]).in_features
    return x[first_layer_key(x)].shape[1]


def actor_input(net, obs):
    """The part of obs [..., D] that net (Actor / Critic) reads: obs itself when D == its in_dim, else the first in_dim
    features (observation v2 = the v1 observation unchanged + the FAR block, so a 298-input network in an obs_v2 sim
    sees exactly its v1 observation). A narrower obs than the network is an error."""
    d, n = in_dim_of(net), obs.shape[-1]
    if n == d:
        return obs
    if n < d:
        raise ValueError(f"{n}-dim observation for a network with {d} inputs (build the sim with obs_v2=True)")
    return obs[..., :d]


ATTACK_DEFAULT = {"p": 0.5, "r": 800.0, "beta": 1.5, "lead": 300.0, "boost": 1.0}  # when the checkpoint has no 'attack' block
ATTACK_MODES = ("flag", "tilt", "cutter", "cutter_any")


def sim_obs_kw(actors):
    """Extra SlitherSim / ArenaSim constructor kwargs for a sim these actors (None entries ignored) play in:
    {'obs_v2': True} when any reads more than the 298-dim v1 observation, else {} (sim built exactly as before)."""
    return {"obs_v2": True} if any(a is not None and in_dim_of(a) > OBS_DIM for a in actors) else {}


def expand_input(state_dict, new_in):
    """Warm-start a wider-input Actor or Critic from an old state dict: zero columns for the new inputs are appended
    to the first Linear (l1 / net.0), so every output is unchanged whatever the new inputs hold (the old inputs must
    stay first, as observation v2 keeps v1 in front). Returns a new state dict (the input is not modified); returns it
    unchanged if it already has new_in inputs."""
    key = first_layer_key(state_dict)
    w = state_dict[key]
    n_old = w.shape[1]
    if n_old == new_in:
        return state_dict
    if n_old > new_in:
        raise ValueError(f"cannot shrink a network's input from {n_old} to {new_in}")
    sd = OrderedDict(state_dict)
    if hasattr(state_dict, "_metadata"):
        sd._metadata = state_dict._metadata
    sd[key] = torch.cat([w, w.new_zeros(w.shape[0], new_in - n_old)], 1)
    return sd


def expand_adam_input(opt_state, weight_key, n_old, n_new):
    """Adam/AdamW state dict to go with expand_input: append columns for the new inputs to the moments of a first-layer
    weight (state key weight_key, [out, n_old]). exp_avg starts at 0; exp_avg_sq at each row's mean over the old
    columns, so the first updates of the new weights have the usual size (a zero second moment would make them
    several x lr). Returns a new state dict; other parameters' state is shared with the input."""
    st = dict(opt_state["state"])
    if weight_key in st:  # else the optimizer has not stepped yet
        s = dict(st[weight_key])
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in s:
                t = s[name]
                if t.shape[1] != n_old:
                    raise ValueError(f"Adam {name} of state {weight_key} has {t.shape[1]} columns, expected {n_old}")
                fill = t.new_zeros(t.shape[0], n_new - n_old) if name == "exp_avg" else \
                    t.mean(1, keepdim=True).expand(-1, n_new - n_old)
                s[name] = torch.cat([t, fill], 1)
        st[weight_key] = s
    return {**opt_state, "state": st}


def export_json(actor, path, meta):
    layers = []
    for lin in [actor.l1, actor.l2, actor.out]:
        w = lin.weight.detach().float().cpu().numpy().astype("<f4")
        b = lin.bias.detach().float().cpu().numpy().astype("<f4")
        layers.append({"in": w.shape[1], "out": w.shape[0],
                       "w": base64.b64encode(w.tobytes()).decode(), "b": base64.b64encode(b.tobytes()).decode()})
    n_steer = getattr(actor, "n_steer", N_STEER)
    out = {"obs_dim": in_dim_of(actor), "K": K, "n_scalars": N_SCALARS, "act_offsets": ACT_OFFSETS, "n_steer": n_steer}
    if n_steer > N_STEER:  # steer indices >= len(act_offsets) are scripted macros (bot.js computes their offset)
        if any(i not in MACROS for i in range(N_STEER, n_steer)):
            raise ValueError(f"actor has {n_steer} steering logits but only macros {MACROS} are defined")
        out["macro"] = {str(i): MACROS[i] for i in range(N_STEER, n_steer)}
    out["layers"] = layers
    out.update(meta)
    with open(path + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)


def load_actor(path):
    """Actor from a checkpoint (latest.pt-style {'actor': sd, ...} or a plain state dict; a path or the loaded dict);
    hidden sizes, the number of steering logits (16, or 17 with the ENCIRCLE macro) and the input width (298 = obs v1,
    401 = obs v2) come from the weights."""
    if str(path).endswith(".json"):  # an exported policy (extension/policy.json)
        f = lambda s: torch.frombuffer(bytearray(base64.b64decode(s)), dtype=torch.float32)
        path = {f"{n}.{k}": v for n, l in zip(("l1", "l2", "out"), json.load(open(path))["layers"])
                for k, v in (("weight", f(l["w"]).view(l["out"], l["in"])), ("bias", f(l["b"])))}
    sd = torch.load(path, map_location="cpu") if isinstance(path, (str, os.PathLike)) else path
    sd = sd["actor"] if "actor" in sd else sd
    a = Actor(sd["l1.weight"].shape[0], sd["l2.weight"].shape[0], n_steer=steer_count(sd), in_dim=in_dim_of(sd))
    a.load_state_dict(sd)
    return a.eval()


