import base64, json, os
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


