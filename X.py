"""
조작
  WASD 이동 / 회피 시 마우스 방향 조준
  좌클릭(J) 공격   우클릭(K) 누르고 있기 = 방어   SPACE 회피
  Q 강공격   E 출혈 베기   F 페인트   LSHIFT 독병   CAPSLOCK 파편탄   C 회복
  H 도움말  P 일시정지  R 재시작  TAB 배속  F1 자동 전투  F2 난이도  F11 전체화면  ESC 종료

상성
  방어는 공격을 75% 막는다  ->  강공격은 방어를 깬다  ->  빠른 공격은 강공격 준비 초반을 끊는다
  페인트는 강공격과 똑같아 보인다. 속아서 방어/회피하면 균형 상실 + 집중력 감소.
"""

import argparse
import math
import os
import subprocess
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

# ============================================================================
# [config]
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "ai_model-alpha.pt")
LEGACY_MODEL_FILE = os.path.join(BASE_DIR, "ai_model.npz")
PLAYER_LOG = os.path.join(BASE_DIR, "player_log.npz")

TICK = 1.0 / 30
DECIDE_EVERY = 3
ARENA = np.array([1000.0, 540.0], np.float32)
RADIUS = 26.0
HIT_R2 = (RADIUS + 9.0) ** 2
MAX_HP = 1000.0
ATTACK_POWER = 62.0
SPEED = 235.0
DASH_SPEED = 640.0
IFRAME = 0.20
SUDDEN_DEATH = 60.0
MAX_TIME = 90.0

NONE, ATTACK, HEAVY, FEINT, BLEED, POISON, FRAG, GUARD, DODGE, HEAL = range(10)
N_SKILL, N_MOVE = 10, 9
SKILL_KO = ["", "공격", "강공격", "페인트", "출혈 베기", "독병", "파편탄", "방어", "회피", "회복"]
WINDUP = np.array([0.0, 0.22, 0.58, 0.32, 0.30, 0.30, 0.48, 0.0, 0.0, 0.85], np.float32)
RECOVER = np.array([0.0, 0.22, 0.42, 0.10, 0.28, 0.22, 0.28, 0.0, 0.22, 0.10], np.float32)
COOLDOWN = np.array([0.0, 0.65, 2.4, 2.8, 3.5, 4.0, 5.0, 0.0, 1.2, 6.0], np.float32)
COST = np.array([0, 0, 10, 4, 8, 10, 14, 0, 0, 0], np.float32)
REACH = np.array([0, 100, 128, 150, 104, 0, 0, 0, 0, 0], np.float32)
ARC = np.array([0, 110, 130, 130, 100, 0, 0, 0, 0, 0], np.float32)
COS_HALF_ARC = np.cos(np.radians(ARC * 0.5)).astype(np.float32)
MOVE_MULT = np.array([1.0, 0.45, 0.22, 0.22, 0.40, 0.55, 0.30, 0.40, 0.0, 0.30], np.float32)

FRAGMENTS = 7
SLOTS = FRAGMENTS + 1
DIRS = np.array(
    [[0, 0]] + [[math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)] for i in range(8)],
    np.float32,
)


# ============================================================================
# [sim]
# ============================================================================
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], -1)


class Sim:
    VIS = 19
    HISTORY = 4

    def __init__(self, n=1, seed=None, events=False):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.events = [] if events else None
        z = lambda *s: np.zeros((n, 2) + s, np.float32)
        self.pos, self.face, self.vel = z(2), z(2), z(2)
        self.hp, self.focus, self.t, self.stagger, self.offbal = z(), z(), z(), z(), z()
        self.poison, self.poison_t, self.bleed, self.bleed_t = z(), z(), z(), z()
        self.cd = z(N_SKILL)
        self.act = np.zeros((n, 2), np.int64)
        self.heals = z()
        self.fired = np.zeros((n, 2), bool)
        self.ppos, self.pvel, self.plife = z(SLOTS, 2), z(SLOTS, 2), z(SLOTS)
        self.time = np.zeros(n, np.float32)
        self.done = np.zeros(n, bool)
        self.winner = np.full(n, -1, np.int64)
        self.delay = np.full(n, 2, np.int64)
        self.hist = np.zeros((self.HISTORY, n, 2, self.VIS), np.float32)
        self.hist_head = 0
        self._env_idx = np.arange(n)
        self.reset()

    def reset(self, mask=None):
        m = np.ones(self.n, bool) if mask is None else mask
        k = int(m.sum())
        if not k:
            return
        for a in (
            self.vel, self.t, self.stagger, self.offbal, self.poison,
            self.poison_t, self.bleed, self.bleed_t, self.cd, self.act, self.fired, self.plife,
        ):
            a[m] = 0
        jitter = self.rng.uniform(-1, 1, (k, 2, 2)).astype(np.float32) * (90, 180)
        pos = np.array([[260, 270], [740, 270]], np.float32) + jitter
        self.pos[m] = pos
        self.face[m] = unit(pos[:, ::-1] - pos)
        self.hp[m], self.focus[m], self.heals[m] = MAX_HP, 70, 3
        self.time[m], self.done[m], self.winner[m] = 0, False, -1
        vis_m = self.visible()[m]
        self.hist[:, m] = vis_m

    def emit(self, *e):
        if self.events is not None:
            self.events.append(e)

    def available(self):
        free = ((self.act == NONE) | (self.act == GUARD)) & (self.stagger <= 0)
        ok = (self.cd <= 0) & (self.focus[..., None] >= COST) & free[..., None]
        ok[..., HEAL] &= (self.heals > 0) & (self.hp < MAX_HP * 0.95)
        ok[..., NONE] = True
        return ok

    def damage(self, attacker_mask, mult, kind, source):
        v = attacker_mask[:, ::-1] & ~((self.act == DODGE) & (self.t < IFRAME))
        if not v.any():
            return v
        src = source[:, ::-1]
        front = (self.face * unit(src - self.pos)).sum(-1) > 0.26
        guard = v & (self.act == GUARD) & front
        crit = v & (self.rng.random(v.shape) < 0.12)
        dmg = ATTACK_POWER * mult * self.rng.uniform(0.9, 1.1, v.shape)
        dmg = dmg * np.where(crit, 1.7, 1.0) * np.where(self.offbal > 0, 1.35, 1.0)
        dmg = dmg * np.where(guard, 0.5 if kind == HEAVY else 0.4 if kind == FRAG else 0.25, 1.0)
        dmg = np.where(v, dmg, 0).astype(np.float32)
        self.hp -= dmg

        stun = np.zeros_like(self.hp)
        if kind == HEAVY:
            stun = np.where(guard, 0.9, np.where(v, 0.55, 0))
        elif kind == ATTACK:
            early = self.t < WINDUP[HEAVY] * 0.5
            interrupt = ((((self.act == HEAVY) | (self.act == FEINT)) & early) | (self.act == HEAL)) & ~self.fired
            stun = np.where(v & ~guard & (interrupt | (self.rng.random(v.shape) < 0.15)), 0.28, 0)
            stun = np.where((self.act == HEAVY) & ~early & ~self.fired, 0, stun)
        stunned = stun > 0
        self.stagger = np.maximum(self.stagger, stun).astype(np.float32)
        self.act[stunned] = NONE

        if self.events is not None:
            for a in (0, 1):
                if v[0, a]:
                    self.emit("hit", a, float(dmg[0, a]), bool(crit[0, a]), bool(guard[0, a]), kind)
        return (v & ~guard) | (guard & (kind == POISON))

    def add_status(self, victims, key, stacks):
        if not victims.any():
            return
        if key == "bleed":
            self.bleed_t = np.where(
                victims, np.where(self.bleed > 0, np.minimum(9, self.bleed_t + 3), 6), self.bleed_t
            ).astype(np.float32)
            self.bleed = np.where(victims, np.minimum(4, self.bleed + stacks), self.bleed).astype(np.float32)
        else:
            self.poison_t = np.where(victims, 6, self.poison_t).astype(np.float32)
            add = np.where((self.act == GUARD), 1, stacks)
            self.poison = np.where(victims, np.minimum(5, self.poison + add), self.poison).astype(np.float32)

    def step(self, move, skill, aim=None):
        dt = TICK
        live = ~self.done[:, None]
        self.time += dt * ~self.done
        np.maximum(self.cd - dt, 0, out=self.cd)
        np.maximum(self.stagger - dt, 0, out=self.stagger)
        np.maximum(self.offbal - dt, 0, out=self.offbal)
        for stacks, timer in ((self.poison, self.poison_t), (self.bleed, self.bleed_t)):
            np.maximum(timer - dt, 0, out=timer)
            stacks[timer <= 0] = 0

        busy = (self.act != NONE) & (self.act != GUARD)
        self.t += dt * (self.act != NONE)
        self.act[busy & (self.t >= WINDUP[self.act] + RECOVER[self.act])] = NONE
        self.act[(self.act == GUARD) & (skill != GUARD)] = NONE

        gap0 = self.pos[:, ::-1] - self.pos
        to_foe = unit(gap0)
        # 공격 방향은 양쪽 모두 상대방을 향한다. aim은 회피 방향에만 사용한다.
        look = to_foe

        ok = np.take_along_axis(self.available(), skill[..., None], -1)[..., 0]
        start = ok & (skill > 0) & live & ~((self.act == GUARD) & (skill == GUARD))
        if start.any():
            self.act[start] = skill[start]
            self.t[start] = 0
            self.fired[start] = False
            self.focus -= np.where(start, COST[skill], 0)
            idx = np.nonzero(start)
            self.cd[idx[0], idx[1], skill[start]] = COOLDOWN[skill[start]]
            moving = (np.abs(move).sum(-1) > 0)[..., None]
            side = np.stack([-to_foe[..., 1], to_foe[..., 0]], -1)
            dash = np.where(moving, move, side)
            if aim is not None:
                manual_dodge = (skill == DODGE) & (np.abs(aim).sum(-1) > 0)
                dash = np.where(manual_dodge[..., None], aim, dash)
            self.face = np.where(
                start[..., None], np.where((skill == DODGE)[..., None], dash, look), self.face
            ).astype(np.float32)
            if self.events is not None:
                for a in (0, 1):
                    if start[0, a]:
                        self.emit("start", a, int(skill[0, a]))
        idle = (self.act == NONE) | (self.act == GUARD)
        self.face = np.where((idle & (self.stagger <= 0))[..., None], look, self.face).astype(np.float32)

        speed = SPEED * MOVE_MULT[self.act] * (self.stagger <= 0) * live
        vel = move * speed[..., None]
        dashing = (self.act == DODGE) & (self.t < IFRAME)
        vel = np.where((dashing & live)[..., None], self.face * DASH_SPEED, vel).astype(np.float32)
        old = self.pos.copy()
        np.clip(self.pos + vel * dt, RADIUS, ARENA - RADIUS, out=self.pos)
        gap = self.pos[:, 1] - self.pos[:, 0]
        dist = np.linalg.norm(gap, axis=-1, keepdims=True)
        push = unit(gap) * np.maximum(2 * RADIUS - dist, 0) * 0.5
        self.pos[:, 0] -= push
        self.pos[:, 1] += push
        np.clip(self.pos, RADIUS, ARENA - RADIUS, out=self.pos)
        self.vel = (self.pos - old) / dt

        self._release(live, gap0, to_foe)
        self._projectiles(dt)

        opening = 1 + 0.4 * ((self.act >= ATTACK) & (self.act <= FRAG))
        dot = 4.2 * self.poison * (1 + 0.15 * np.maximum(self.poison - 1, 0)) + 5.0 * self.bleed * opening
        dot += np.maximum(self.time - SUDDEN_DEATH, 0)[:, None] * 2.0
        self.hp -= (dot * dt * live).astype(np.float32)
        regen = np.where(self.act == GUARD, 9.0, 5.0)
        np.minimum(self.focus + regen * dt * live, 100, out=self.focus)

        dead = self.hp <= 0
        ended = ~self.done & (dead.any(1) | (self.time >= MAX_TIME))
        if ended.any():
            ratio = self.hp[ended]
            w = np.where(np.abs(ratio[:, 0] - ratio[:, 1]) < 1, -1, np.argmax(ratio, 1))
            self.winner[ended] = w
            self.done |= ended
        np.maximum(self.hp, 0, out=self.hp)

    def _release(self, live, gap=None, fwd=None):
        ready = live & (self.act != NONE) & ~self.fired & (self.t >= WINDUP[self.act]) & (WINDUP[self.act] > 0)
        if not ready.any():
            return
        act = self.act.copy()
        self.fired |= ready
        if gap is None:
            gap = self.pos[:, ::-1] - self.pos
            fwd = unit(gap)
        dist = np.linalg.norm(gap, axis=-1)
        cosang = (self.face * fwd).sum(-1)
        inside = (dist <= REACH[act]) & (cosang >= COS_HALF_ARC[act])

        for kind, mult in ((ATTACK, 1.0), (HEAVY, 2.9), (BLEED, 0.8)):
            hit = ready & (act == kind) & inside
            if hit.any():
                landed = self.damage(hit, mult, kind, self.pos)
                if kind == BLEED:
                    self.add_status(landed, "bleed", 1)

        fooled = ready & (act == FEINT) & inside & (((self.act == GUARD) | (self.act == DODGE))[:, ::-1])
        if fooled.any():
            v = fooled[:, ::-1]
            self.offbal = np.where(v, 2.5, self.offbal).astype(np.float32)
            self.focus = np.where(v, np.maximum(self.focus - 18, 0), self.focus).astype(np.float32)
            self.act[v] = NONE
            self.stagger = np.where(v, np.maximum(self.stagger, 0.35), self.stagger).astype(np.float32)
            if self.events is not None and fooled[0].any():
                self.emit("fooled", 0 if v[0, 0] else 1)

        heal = ready & (act == HEAL) & (self.act == HEAL)
        if heal.any():
            self.hp = np.where(heal, np.minimum(MAX_HP, self.hp + MAX_HP * 0.22), self.hp).astype(np.float32)
            self.heals -= heal
            self.bleed = np.where(heal, 0, self.bleed).astype(np.float32)
            self.poison = np.where(heal, np.maximum(self.poison - 2, 0), self.poison).astype(np.float32)
            if self.events is not None:
                for a in (0, 1):
                    if heal[0, a]:
                        self.emit("heal", a)

        vial = ready & (act == POISON)
        if vial.any():
            self.ppos[vial, FRAGMENTS] = self.pos[vial]
            self.pvel[vial, FRAGMENTS] = self.face[vial] * 520
            self.plife[vial, FRAGMENTS] = 1.3
        frag = ready & (act == FRAG)
        if frag.any():
            spread = np.linspace(-0.42, 0.42, FRAGMENTS, dtype=np.float32)
            dirs = rotate(self.face[frag][:, None, :], spread[None, :])
            n, a = np.nonzero(frag)
            self.ppos[n, a, :FRAGMENTS] = self.pos[n, a][:, None, :]
            self.pvel[n, a, :FRAGMENTS] = dirs * 600
            self.plife[n, a, :FRAGMENTS] = 0.62

    def _projectiles(self, dt):
        alive = self.plife > 0
        if not alive.any():
            return
        self.ppos[alive] += self.pvel[alive] * dt
        self.plife[alive] -= dt
        oob = alive & ((self.ppos < 0) | (self.ppos > ARENA)).any(-1)
        self.plife[oob] = 0

        diff = self.ppos - self.pos[:, ::-1][:, :, None, :]
        d2 = (diff * diff).sum(-1)
        dodging = ((self.act == DODGE) & (self.t < IFRAME))[:, ::-1]
        hit = (self.plife > 0) & (d2 < HIT_R2) & ~dodging[..., None]
        if not hit.any():
            return
        for k in np.nonzero(hit.any(axis=(0, 1)))[0]:
            h = hit[..., k]
            source = self.ppos[:, :, k] - self.pvel[:, :, k] * 0.1
            if k == FRAGMENTS:
                landed = self.damage(h, 0.7, POISON, source)
                self.add_status(landed, "poison", 2)
            else:
                self.damage(h, 0.42, FRAG, source)
            self.plife[..., k][h] = 0

    def visible(self):
        shown = np.where(self.act == FEINT, HEAVY, self.act)
        out = np.zeros((self.n, 2, self.VIS), np.float32)
        np.put_along_axis(out, shown[..., None], 1, -1)
        out[..., 10] = np.where(self.act != NONE, np.minimum(self.t, 1), 0)
        out[..., 11] = self.hp / MAX_HP
        out[..., 12] = self.focus / 100
        out[..., 13] = self.heals / 3
        out[..., 14] = self.stagger
        out[..., 15] = self.offbal / 2.5
        out[..., 16] = self.poison / 5
        out[..., 17] = self.bleed / 4
        out[..., 18] = self.cd[..., DODGE] <= 0
        return out

    def remember(self):
        self.hist_head = (self.hist_head - 1) % self.HISTORY
        self.hist[self.hist_head] = self.visible()

    def observe(self):
        n = self.n
        gap = self.pos[:, ::-1] - self.pos
        dist = np.linalg.norm(gap, axis=-1)
        fwd = unit(gap)
        side = np.stack([-fwd[..., 1], fwd[..., 0]], -1)

        def local(v):
            extra = (slice(None),) * 2 + (None,) * (v.ndim - 3)
            return np.stack([(v * fwd[extra]).sum(-1), (v * side[extra]).sum(-1)], -1)

        me = self.visible()
        slot = (self.hist_head + self.delay) % self.HISTORY
        foe = self.hist[slot, self._env_idx][:, ::-1]
        real = np.where(self.act != NONE, np.maximum(WINDUP[self.act] - self.t, 0), 0)
        own = np.concatenate(
            [me, self.cd / 6.0, real[..., None], (self.act == FEINT)[..., None], self.fired[..., None]], -1
        )
        geo = [
            dist / 500, (dist <= REACH[ATTACK]), (dist <= REACH[HEAVY]), dist / 120,
            np.broadcast_to(self.time[:, None] / MAX_TIME, dist.shape),
        ]
        for d in (fwd, -fwd, side, -side):
            room = np.where(d > 0, ARENA - self.pos, self.pos) / np.maximum(np.abs(d), 1e-3)
            geo.append(np.minimum(room.min(-1) / 300, 1.5))
        geo_arr = np.stack(geo, -1)

        ppos, pvel, plife = self.ppos[:, ::-1], self.pvel[:, ::-1], self.plife[:, ::-1]
        rel = ppos - self.pos[:, :, None, :]
        pd = np.linalg.norm(rel, axis=-1)
        coming = (plife > 0) & ((rel * pvel).sum(-1) < 0)
        order = np.argsort(np.where(coming, pd, 1e9), -1)[..., :3]
        pick = lambda a: np.take_along_axis(a, order[..., None], 2)
        flag = np.take_along_axis(coming, order, 2)[..., None]
        proj = np.concatenate([pick(local(rel)) / 300, pick(local(pvel)) / 600, flag], -1) * flag
        obs = np.concatenate(
            [own, foe, geo_arr, local(self.vel) / SPEED, local(self.vel[:, ::-1]) / SPEED,
             local(self.face[:, ::-1]), proj.reshape(n, 2, -1)], -1
        )
        return obs.astype(np.float32)

    def to_world(self, move_idx):
        fwd = unit(self.pos[:, ::-1] - self.pos)
        d = DIRS[move_idx]
        side = np.stack([-fwd[..., 1], fwd[..., 0]], -1)
        return fwd * d[..., :1] + side * d[..., 1:]

    def to_local_index(self, side, world):
        if not np.any(world):
            return 0
        fwd = unit(self.pos[0, 1 - side] - self.pos[0, side])
        angle = math.atan2(world[1], world[0]) - math.atan2(fwd[1], fwd[0])
        return int(round(angle / (math.pi / 4))) % 8 + 1


OBS_DIM = int(Sim(1, 0).observe().shape[-1])


# ============================================================================
# [net - PyTorch GPU]
# ============================================================================
class TorchMLP(nn.Module):
    def __init__(self, sizes, out_scale=1.0):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            lin = nn.Linear(a, b)
            if i < len(sizes) - 2:
                nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(lin.bias)
                layers.extend([lin, nn.Tanh()])
            else:
                nn.init.orthogonal_(lin.weight, gain=out_scale)
                nn.init.zeros_(lin.bias)
                layers.append(lin)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def masked_softmax_logits(logits, mask):
    masked = logits.masked_fill(~mask, -1e9)
    return F.softmax(masked, dim=-1)


class Brain:
    def __init__(self, seed=0, device=DEVICE):
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.pi = TorchMLP([OBS_DIM, 128, 128, N_MOVE + N_SKILL], out_scale=0.01).to(self.device)
        self.vf = TorchMLP([OBS_DIM, 128, 128, 1], out_scale=1.0).to(self.device)
        self.iterations = 0

    def _to_tensor(self, arr, dtype=torch.float32):
        if isinstance(arr, torch.Tensor):
            return arr.to(self.device, dtype=dtype)
        return torch.as_tensor(arr, device=self.device, dtype=dtype)

    @torch.inference_mode()
    def act(self, obs, mask, rng=None, temperature=1.0, keep=False):
        obs_t = self._to_tensor(obs, torch.float32)
        mask_t = self._to_tensor(mask, torch.bool)
        single = obs_t.ndim == 1
        if single:
            obs_t = obs_t.unsqueeze(0)
            mask_t = mask_t.unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            logits = self.pi(obs_t).float() / max(float(temperature), 1e-4)

        full_mask = torch.ones((obs_t.shape[0], N_MOVE), device=self.device, dtype=torch.bool)
        pm = masked_softmax_logits(logits[:, :N_MOVE], full_mask)
        ps = masked_softmax_logits(logits[:, N_MOVE:], mask_t)

        move_t = torch.multinomial(pm, 1).squeeze(-1)
        skill_t = torch.multinomial(ps, 1).squeeze(-1)

        move = move_t.cpu().numpy().astype(np.int64)
        skill = skill_t.cpu().numpy().astype(np.int64)
        if not keep:
            if single:
                return int(move[0]), int(skill[0])
            return move, skill

        row = torch.arange(obs_t.shape[0], device=self.device)
        logp = (torch.log(pm[row, move_t] + 1e-9) + torch.log(ps[row, skill_t] + 1e-9)).cpu().numpy().astype(np.float32)
        return move, skill, logp

    @torch.inference_mode()
    def value(self, obs):
        obs_t = self._to_tensor(obs, torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            v = self.vf(obs_t).float().squeeze(-1)
        return v.cpu().numpy().astype(np.float32)

    def copy(self):
        other = Brain(device=self.device)
        other.pi.load_state_dict({k: v.detach().clone() for k, v in self.pi.state_dict().items()})
        other.vf.load_state_dict({k: v.detach().clone() for k, v in self.vf.state_dict().items()})
        other.iterations = self.iterations
        return other

    def save(self, path=MODEL_FILE, compress=True):
        payload = {
            "obs_dim": OBS_DIM,
            "iterations": int(self.iterations),
            "pi": {k: v.detach().cpu() for k, v in self.pi.state_dict().items()},
            "vf": {k: v.detach().cpu() for k, v in self.vf.state_dict().items()},
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temp = path + ".tmp"
        torch.save(payload, temp)
        os.replace(temp, path)

    @staticmethod
    def load(path=MODEL_FILE, device=DEVICE):
        dev = torch.device(device)
        if os.path.exists(path):
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                if int(ckpt.get("obs_dim", -1)) != OBS_DIM:
                    print("AI 모델의 입력 형식이 달라 불러오지 않습니다.", file=sys.stderr)
                    return None
                brain = Brain(device=dev)
                brain.pi.load_state_dict(ckpt["pi"])
                brain.vf.load_state_dict(ckpt["vf"])
                brain.iterations = int(ckpt.get("iterations", 0))
                return brain
            except (OSError, RuntimeError, KeyError, ValueError) as error:
                print(f"AI 모델 로드 실패: {error}", file=sys.stderr)
                return None

        if path == MODEL_FILE and os.path.exists(LEGACY_MODEL_FILE):
            try:
                with np.load(LEGACY_MODEL_FILE, allow_pickle=False) as d:
                    if int(d["obs_dim"]) != OBS_DIM:
                        return None
                    brain = Brain(device=dev)
                    linears_pi = [m for m in brain.pi.net if isinstance(m, nn.Linear)]
                    linears_vf = [m for m in brain.vf.net if isinstance(m, nn.Linear)]
                    for i, lin in enumerate(linears_pi):
                        lin.weight.copy_(torch.from_numpy(d[f"pi{i * 2}"].T))
                        lin.bias.copy_(torch.from_numpy(d[f"pi{i * 2 + 1}"]))
                    for i, lin in enumerate(linears_vf):
                        lin.weight.copy_(torch.from_numpy(d[f"vf{i * 2}"].T))
                        lin.bias.copy_(torch.from_numpy(d[f"vf{i * 2 + 1}"]))
                    brain.iterations = int(d["iterations"])
                    return brain
            except (OSError, ValueError, KeyError, RuntimeError):
                return None
        return None


# ============================================================================
# [agents]
# ============================================================================
def bot_policy(sim, side, style, rng):
    n = sim.n
    foe = 1 - side
    dist = np.linalg.norm(sim.pos[:, foe] - sim.pos[:, side], axis=-1)
    ok = sim.available()[:, side]
    hp = sim.hp[:, side] / MAX_HP
    skill = np.zeros(n, np.int64)
    move = np.where(dist > 85, 1, 0)
    move = np.where((style == 1) & (dist < 230), 2, move)
    move = np.where((style == 1) & (dist >= 230) & (dist < 330), 4, move)
    cornered = (np.abs(sim.pos[:, side] - ARENA / 2) > ARENA / 2 - 80).any(-1)
    move = np.where(cornered & (move == 2), 3, move)

    def want(cond, s, p):
        nonlocal skill
        skill = np.where((skill == 0) & cond & ok[:, s] & (rng.random(n) < p), s, skill)

    threat = (np.isin(sim.act[:, foe], (HEAVY, FEINT))) & (sim.t[:, foe] > 0.3) & (dist < 150)
    want(threat, DODGE, np.where(style == 2, 0.6, 0.3))
    want((hp < 0.5) & (dist > 190), HEAL, 0.25)
    want((sim.act[:, foe] == ATTACK) & (dist < 110) & (style == 2), GUARD, 0.7)
    want(dist < 105, HEAVY, np.where(sim.act[:, foe] == GUARD, 0.6, 0.06))
    want(dist < 100, BLEED, 0.12)
    want(dist < 120, FEINT, 0.04)
    want(dist < 98, ATTACK, np.where(style == 0, 0.7, 0.4))
    want((dist > 130) & (dist < 330), FRAG, np.where(style == 1, 0.25, 0.1))
    want((dist > 130) & (dist < 450), POISON, np.where(style == 1, 0.25, 0.1))
    want((dist < 140) & (style == 2), GUARD, 0.15)
    return move, skill


# ============================================================================
# [train - GPU PPO]
# ============================================================================
SELF, PAST, BOT, CLONE = 0, 1, 2, 3


class Trainer:
    def __init__(self, brain, envs=1024, horizon=48, seed=0, lr=7e-4, clone=None):
        self.brain, self.clone = brain, clone
        self.device = brain.device
        self.n, self.horizon = envs, horizon
        self.rng = np.random.default_rng(seed)
        self.sim = Sim(envs, seed)
        self.sim.delay[:] = self.rng.integers(1, 4, envs)
        mix = [0.45, 0.2, 0.35, 0.0] if clone is None else [0.25, 0.1, 0.2, 0.45]
        counts = [int(round(m * envs)) for m in mix]
        counts[BOT] += envs - sum(counts)
        self.kind = np.repeat(np.arange(4), counts)[:envs]
        self.style = self.rng.integers(0, 3, envs)
        self.past = [brain.copy()]
        self.opt_pi = torch.optim.Adam(brain.pi.parameters(), lr=lr)
        self.opt_vf = torch.optim.Adam(brain.vf.parameters(), lr=lr * 1.5)
        self.scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
        self.wins, self.games = np.zeros(4), np.zeros(4)

    def rollout(self):
        sim, n, T = self.sim, self.n, self.horizon
        obs = np.zeros((T, n, 2, OBS_DIM), np.float32)
        masks = np.zeros((T, n, 2, N_SKILL), bool)
        moves, skills = np.zeros((T, n, 2), np.int64), np.zeros((T, n, 2), np.int64)
        logps, values = np.zeros((T, n, 2), np.float32), np.zeros((T, n, 2), np.float32)
        rewards, dones = np.zeros((T, n, 2), np.float32), np.zeros((T, n), np.float32)

        past_ix = self.kind == PAST
        clone_ix = self.kind == CLONE
        bot_ix = self.kind == BOT

        for t in range(T):
            sim.remember()
            o, m = sim.observe(), sim.available()
            obs[t], masks[t] = o, m
            fo, fm = o.reshape(n * 2, -1), m.reshape(n * 2, -1)
            mv, sk, lp = self.brain.act(fo, fm, self.rng, keep=True)
            mv, sk = mv.reshape(n, 2), sk.reshape(n, 2)
            moves[t], skills[t] = mv, sk
            logps[t] = lp.reshape(n, 2)
            values[t] = self.brain.value(fo).reshape(n, 2)

            mv_s, sk_s = mv.copy(), sk.copy()
            if past_ix.any():
                pm = self.past[self.rng.integers(len(self.past))]
                mv_s[past_ix, 0], sk_s[past_ix, 0] = pm.act(o[past_ix, 0], m[past_ix, 0], self.rng)
            if clone_ix.any() and self.clone is not None:
                mv_s[clone_ix, 0], sk_s[clone_ix, 0] = self.clone.act(o[clone_ix, 0], m[clone_ix, 0], self.rng)
            if bot_ix.any():
                bm, bs = bot_policy(sim, 0, self.style, self.rng)
                mv_s[bot_ix, 0], sk_s[bot_ix, 0] = bm[bot_ix], bs[bot_ix]

            before = sim.hp / MAX_HP
            world = sim.to_world(mv_s)
            for _ in range(DECIDE_EVERY):
                sim.step(world, sk_s)
            after = sim.hp / MAX_HP
            delta = before - after
            r = (delta[:, ::-1] - delta * 0.9) * 2.0 - 0.002
            end = sim.done.copy()
            if end.any():
                for s in (0, 1):
                    r[:, s] += np.where(end, np.where(sim.winner == s, 1.0, -1.0), 0)
                np.add.at(self.games, self.kind[end], 1)
                np.add.at(self.wins, self.kind[end], sim.winner[end] == 1)
                sim.reset(end)
                k = int(end.sum())
                sim.delay[end] = self.rng.integers(1, 4, k)
                self.style[end] = self.rng.integers(0, 3, k)
            rewards[t], dones[t] = r, end

        sim.remember()
        last = self.brain.value(sim.observe().reshape(n * 2, -1)).reshape(n, 2)
        adv, gae = np.zeros_like(rewards), np.zeros((n, 2), np.float32)
        for t in reversed(range(T)):
            nxt = last if t == T - 1 else values[t + 1]
            keep = (1 - dones[t])[:, None]
            delta = rewards[t] + 0.995 * nxt * keep - values[t]
            gae = delta + 0.995 * 0.95 * keep * gae
            adv[t] = gae
        ret = adv + values

        use = np.zeros((T, n, 2), bool)
        use[:, :, 1] = True
        use[:, self.kind == SELF, 0] = True
        return (
            torch.from_numpy(obs[use]).to(self.device),
            torch.from_numpy(masks[use]).to(self.device),
            torch.from_numpy(moves[use]).to(self.device, dtype=torch.long),
            torch.from_numpy(skills[use]).to(self.device, dtype=torch.long),
            torch.from_numpy(logps[use]).to(self.device),
            torch.from_numpy(adv[use]).to(self.device),
            torch.from_numpy(ret[use]).to(self.device),
        )

    def update(self, data, epochs=3, batch=16384, entropy=0.01):
        obs, masks, moves, skills, old_logp, adv, ret = data
        total = obs.shape[0]
        if total == 0:
            return
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        batch = min(batch, total)

        for _ in range(epochs):
            perm = torch.randperm(total, device=self.device)
            for start in range(0, total - batch + 1, batch):
                ix = perm[start:start + batch]
                b_obs = obs[ix]
                b_mask = masks[ix]
                b_move = moves[ix]
                b_skill = skills[ix]
                b_old = old_logp[ix]
                b_adv = adv[ix]
                b_ret = ret[ix]

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=USE_AMP):
                    logits = self.brain.pi(b_obs).float()
                    val = self.brain.vf(b_obs).float().squeeze(-1)

                full_m = torch.ones((batch, N_MOVE), device=self.device, dtype=torch.bool)
                pm = masked_softmax_logits(logits[:, :N_MOVE], full_m)
                ps = masked_softmax_logits(logits[:, N_MOVE:], b_mask)
                row = torch.arange(batch, device=self.device)
                logp = torch.log(pm[row, b_move] + 1e-9) + torch.log(ps[row, b_skill] + 1e-9)

                ratio = torch.exp(torch.clamp(logp - b_old, -10.0, 10.0))
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv
                pg_loss = -torch.min(surr1, surr2).mean()

                ent_m = -(pm * torch.log(pm + 1e-9)).sum(-1)
                ent_s = -((ps * torch.log(ps + 1e-9)) * b_mask).sum(-1)
                pi_loss = pg_loss - entropy * (ent_m + ent_s).mean()

                self.opt_pi.zero_grad(set_to_none=True)
                self.scaler.scale(pi_loss).backward()
                self.scaler.unscale_(self.opt_pi)
                nn.utils.clip_grad_norm_(self.brain.pi.parameters(), 0.5)
                self.scaler.step(self.opt_pi)

                vf_loss = 0.5 * F.mse_loss(val, b_ret)
                self.opt_vf.zero_grad(set_to_none=True)
                self.scaler.scale(vf_loss).backward()
                self.scaler.unscale_(self.opt_vf)
                nn.utils.clip_grad_norm_(self.brain.vf.parameters(), 0.5)
                self.scaler.step(self.opt_vf)
                self.scaler.update()

    def train(self, iterations, log_every=10, save_path=None, anneal=True):
        started = time.time()
        lr0 = self.opt_pi.param_groups[0]["lr"]
        lr1 = self.opt_vf.param_groups[0]["lr"]
        for i in range(1, iterations + 1):
            frac = 1 - 0.75 * (i / iterations) if anneal else 1.0
            self.opt_pi.param_groups[0]["lr"] = lr0 * frac
            self.opt_vf.param_groups[0]["lr"] = lr1 * frac
            self.update(self.rollout(), entropy=0.004 + 0.016 * frac)
            self.brain.iterations += 1
            if i % 15 == 0:
                self.past = (self.past + [self.brain.copy()])[-8:]
            if log_every and (i % log_every == 0 or i == iterations):
                rate = self.wins / np.maximum(self.games, 1)
                print(
                    f"반복 {i:4d}/{iterations}  승률: 과거모델 {rate[PAST]:.0%}  봇 {rate[BOT]:.0%}  "
                    f"판수 {int(self.games.sum()):5d}  {time.time() - started:.0f}s  [{DEVICE}]",
                    flush=True,
                )
                self.wins[:], self.games[:] = 0, 0
                if save_path:
                    self.brain.save(save_path, compress=False)


def evaluate(brain, opponent="bot", games=300, seed=123, delay=2, margin=False):
    sim = Sim(games, seed)
    sim.delay[:] = delay
    rng = np.random.default_rng(seed)
    style = np.arange(games) % 3
    while not sim.done.all():
        sim.remember()
        o, m = sim.observe(), sim.available()
        mv = np.zeros((games, 2), np.int64)
        sk = mv.copy()
        mv[:, 1], sk[:, 1] = brain.act(o[:, 1], m[:, 1], rng)
        if isinstance(opponent, Brain):
            mv[:, 0], sk[:, 0] = opponent.act(o[:, 0], m[:, 0], rng)
        elif opponent == "bot":
            mv[:, 0], sk[:, 0] = bot_policy(sim, 0, style, rng)
        else:
            mv[:, 0] = rng.integers(0, N_MOVE, games)
            sk[:, 0] = (rng.random((games, N_SKILL)) * m[:, 0]).argmax(-1)
        world = sim.to_world(mv)
        for _ in range(DECIDE_EVERY):
            sim.step(world, sk)
    if margin:
        return float((sim.hp[:, 1] - sim.hp[:, 0]).mean() / MAX_HP)
    return float((sim.winner == 1).mean())


def append_player_log(records, limit=30000, path=PLAYER_LOG):
    if not records:
        return 0
    obs, mask, move, skill = (np.array(x) for x in zip(*records))
    old = load_player_log(path)
    if old:
        obs, mask, move, skill = (np.concatenate([a, b])[-limit:] for a, b in zip(old, (obs, mask, move, skill)))
    np.savez_compressed(path + ".tmp.npz", obs=obs, mask=mask, move=move, skill=skill)
    os.replace(path + ".tmp.npz", path)
    return len(obs)


def load_player_log(path=PLAYER_LOG):
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            if d["obs"].shape[1] != OBS_DIM:
                return None
            return d["obs"], d["mask"], d["move"], d["skill"]
    except (OSError, ValueError, KeyError):
        return None


def clone_player(data, base, epochs=12, seed=0):
    obs, mask, move, skill = data
    clone = base.copy()
    opt = torch.optim.Adam(clone.pi.parameters(), lr=1e-3)
    dev = clone.device
    obs_t = torch.as_tensor(obs, device=dev, dtype=torch.float32)
    mask_t = torch.as_tensor(mask, device=dev, dtype=torch.bool)
    move_t = torch.as_tensor(move, device=dev, dtype=torch.long)
    skill_t = torch.as_tensor(skill, device=dev, dtype=torch.long)
    total = obs_t.shape[0]
    batch = min(256, total)
    for _ in range(epochs):
        perm = torch.randperm(total, device=dev)
        for start in range(0, total - batch + 1, batch):
            ix = perm[start:start + batch]
            logits = clone.pi(obs_t[ix])
            full_m = torch.ones((batch, N_MOVE), device=dev, dtype=torch.bool)
            pm = masked_softmax_logits(logits[:, :N_MOVE], full_m)
            ps = masked_softmax_logits(logits[:, N_MOVE:], mask_t[ix])
            loss = -(torch.log(pm.gather(1, move_t[ix, None]) + 1e-9) +
                     torch.log(ps.gather(1, skill_t[ix, None]) + 1e-9)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(clone.pi.parameters(), 1.0)
            opt.step()
    return clone


def adapt(iterations=25, model_path=MODEL_FILE, log_path=PLAYER_LOG):
    brain, data = Brain.load(model_path), load_player_log(log_path)
    if brain is None or data is None or len(data[0]) < 300:
        print("학습할 모델 또는 플레이 기록(300개 이상)이 없습니다.")
        return False
    clone = clone_player(data, brain)
    score = lambda b: (0.6 * evaluate(b, clone, 400, margin=True) + 0.4 * evaluate(b, "bot", 400, margin=True))
    before = score(brain)
    candidate = brain.copy()
    Trainer(candidate, envs=256, clone=clone, lr=2e-4, seed=int(time.time())).train(
        iterations, log_every=0, anneal=False
    )
    after = score(candidate)
    accepted = after > before + 0.01
    print(f"당신 패턴 상대 체력 우위 {before:+.0%} -> {after:+.0%}  {'적용' if accepted else '버림(나아지지 않음)'}")
    if accepted:
        backup = model_path + ".original"
        if not os.path.exists(backup):
            brain.save(backup, compress=True)
        candidate.save(model_path, compress=True)
    return accepted


# ============================================================================
# [game]
# ============================================================================
W, H = 1280, 720
AW, AH = float(ARENA[0]), float(ARENA[1])
OX, OY = 140, 92
LEVELS = {
    "easy": dict(delay=3, temperature=2.2, lapse=0.75, hp=0.7, name="쉬움"),
    "normal": dict(delay=2, temperature=1.1, lapse=0.25, hp=1.0, name="보통"),
    "hard": dict(delay=1, temperature=0.8, lapse=0.0, hp=1.0, name="어려움"),
}
BG, FLOOR, GRID = (14, 16, 22), (22, 25, 34), (30, 34, 46)
WHITE, DIM = (232, 236, 244), (120, 128, 148)
COLORS = [(76, 156, 255), (255, 92, 92)]
POISON_C, BLEED_C, HEAL_C, GOLD = (112, 222, 96), (222, 44, 70), (110, 236, 156), (255, 208, 90)
SCANCODE_CAPSLOCK = 57
DEFAULT_BINDINGS = {
    "up": [("key", 26, "W")], "left": [("key", 4, "A")],
    "down": [("key", 22, "S")], "right": [("key", 7, "D")],
    ATTACK: [("mouse", 1, "좌클릭"), ("key", 13, "J")],
    GUARD: [("mouse", 3, "우클릭"), ("key", 14, "K")],
    DODGE: [("key", 44, "SPACE")],
    HEAVY: [("key", 20, "Q")],
    FEINT: [("key", 9, "F")],
    BLEED: [("key", 8, "E")],
    POISON: [("key", 225, "LSHIFT")],
    FRAG: [("key", SCANCODE_CAPSLOCK, "CAPS")],
    HEAL: [("key", 6, "C")],
    "quit": [("key", 41, "ESC")], "restart": [("key", 21, "R")], "pause": [("key", 19, "P")],
    "help": [("key", 11, "H")], "speed": [("key", 43, "TAB")], "auto": [("key", 58, "F1")],
    "level": [("key", 59, "F2")], "fullscreen": [("key", 68, "F11")],
}
BAR = (ATTACK, HEAVY, FEINT, BLEED, POISON, FRAG, GUARD, DODGE, HEAL)


def build_lookup(binds):
    lookup = {}
    for action, inputs in binds.items():
        for device, code, label in inputs:
            if (device, code) in lookup:
                raise ValueError(f"키 설정 중복: {label}")
            lookup[device, code] = action
    return lookup


# ============================================================================
# [super_test - 룰 검증 + 병렬 10배속 200판 지표 산출]
# ============================================================================
ULT_SKILLS = ()  # 룰에 궁 스킬이 추가되면 예: (HEAVY,) 또는 (ULT,) 형태로 지정


def _verify_ult_rules():
    issues = []
    if not ULT_SKILLS:
        issues.append("스킬 테이블(NONE~HEAL)에 '궁' 스킬이 없음 -> 시도/성공/캔슬/명중은 0으로 집계됨")
    for s in ULT_SKILLS:
        if s < 0 or s >= N_SKILL:
            issues.append(f"잘못된 궁 스킬 ID: {s}")
        elif WINDUP[s] <= 0:
            issues.append(f"궁 스킬({s}) WINDUP <= 0 이라 캔슬 판정 불가")
    return issues


def _run_super_worker(args):
    game_ids, seed, use_brain, speed_mult = args
    rng = np.random.default_rng(seed)
    brain = Brain.load() if use_brain else None
    ult_set = set(ULT_SKILLS)

    # game_id -> 상태 추적
    stats = {
        gid: {
            "attempts": 0,
            "cast_ok": 0,
            "cancelled": 0,
            "hits": 0,
            "reward": 0.0,
            "used_ult": False,
            "pending": set(),  # (side, skill) 발동 대기 중
        }
        for gid in game_ids
    }

    n = len(game_ids)
    sim = Sim(n, seed=seed, events=True)
    sim.delay[:] = rng.integers(1, 4, n)
    style = rng.integers(0, 3, n)
    prev_hp = sim.hp.copy()
    prev_act = sim.act.copy()
    prev_fired = sim.fired.copy()

    # 10배속 가속: 한 번의 외부 루프에서 DECIDE_EVERY * speed_mult 틱 진행
    burst = max(1, DECIDE_EVERY * speed_mult)
    max_loops = int((MAX_TIME / TICK) / DECIDE_EVERY) + 20

    for _ in range(max_loops):
        if sim.done.all():
            break
        sim.remember()
        obs, mask = sim.observe(), sim.available()
        mv = np.zeros((n, 2), np.int64)
        sk = np.zeros((n, 2), np.int64)

        bm, bs = bot_policy(sim, 0, style, rng)
        mv[:, 0], sk[:, 0] = bm, bs
        if brain is not None:
            am, ask = brain.act(obs[:, 1], mask[:, 1], rng)
            mv[:, 1], sk[:, 1] = am, ask
        else:
            am, ask = bot_policy(sim, 1, style, rng)
            mv[:, 1], sk[:, 1] = am, ask

        world = sim.to_world(mv)
        for _ in range(burst):
            if sim.done.all():
                break
            sim.step(world, sk)

            # 보상 누적 (side 1 기준, 없으면 side 0 대비 상대 이득)
            hp_delta = (prev_hp - sim.hp) / MAX_HP
            step_r = (hp_delta[:, 0] - hp_delta[:, 1] * 0.9) * 2.0
            for i, gid in enumerate(game_ids):
                if not sim.done[i]:
                    stats[gid]["reward"] += float(step_r[i])

            # 시전/발동/캔슬 추적 (궁 스킬 지정 시)
            if ult_set:
                for i, gid in enumerate(game_ids):
                    st = stats[gid]
                    for side in (0, 1):
                        a_prev, a_now = int(prev_act[i, side]), int(sim.act[i, side])
                        f_now = bool(sim.fired[i, side])
                        if a_prev in ult_set and a_now != a_prev and not prev_fired[i, side]:
                            st["cancelled"] += 1
                            st["pending"].discard((side, a_prev))
                        if a_now in ult_set and not f_now and (side, a_now) not in st["pending"]:
                            st["attempts"] += 1
                            st["used_ult"] = True
                            st["pending"].add((side, a_now))
                        if a_now in ult_set and f_now and (side, a_now) in st["pending"]:
                            st["cast_ok"] += 1
                            st["pending"].discard((side, a_now))

            # 이벤트 기반 명중/종료 보상 반영
            if sim.events:
                for ev in sim.events:
                    kind_ev = ev[0]
                    if kind_ev == "hit" and int(ev[5]) in ult_set:
                        # 단일 env 이벤트 구조 호환용 가드
                        stats[game_ids[0]]["hits"] += 1
                sim.events.clear()

            if sim.done.any():
                for i, gid in enumerate(game_ids):
                    if sim.done[i] and stats[gid]["reward"] == 0.0 and sim.time[i] > 0:
                        w = int(sim.winner[i])
                        stats[gid]["reward"] += 1.0 if w == 1 else (-1.0 if w == 0 else 0.0)

            prev_hp = sim.hp.copy()
            prev_act = sim.act.copy()
            prev_fired = sim.fired.copy()

    return list(stats.values())


def super_test(games=200, speed_mult=10, workers=None):
    issues = _verify_ult_rules()
    print("[룰 확인]")
    if issues:
        for msg in issues:
            print("  -", msg)
    else:
        print(f"  - 궁 스킬 확인 완료: {ULT_SKILLS}")

    use_brain = os.path.exists(MODEL_FILE) or os.path.exists(LEGACY_MODEL_FILE)
    workers = workers or min(os.cpu_count() or 1, 8)
    chunks = [list(range(i, min(i + max(1, math.ceil(games / workers)), games)))
              for i in range(0, games, max(1, math.ceil(games / workers)))]
    tasks = [(ch, 1000 + idx, use_brain, speed_mult) for idx, ch in enumerate(chunks) if ch]

    t0 = time.perf_counter()
    all_rows = []
    # PyTorch CUDA/fork 안전성을 위해 spawn 컨텍스트 사용
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=len(tasks)) as pool:
        for part in pool.map(_run_super_worker, tasks):
            all_rows.extend(part)
    elapsed = time.perf_counter() - t0

    total_games = len(all_rows)
    attempts = sum(r["attempts"] for r in all_rows)
    cast_ok = sum(r["cast_ok"] for r in all_rows)
    cancelled = sum(r["cancelled"] for r in all_rows)
    hits = sum(r["hits"] for r in all_rows)
    used_games = sum(1 for r in all_rows if r["used_ult"])

    ult_try_rate = used_games / max(total_games, 1)
    cast_rate = cast_ok / max(attempts, 1)
    cancel_rate = cancelled / max(attempts, 1)
    hit_rate = hits / max(cast_ok, 1)

    with_ult = [r["reward"] for r in all_rows if r["used_ult"]]
    without_ult = [r["reward"] for r in all_rows if not r["used_ult"]]
    mean_with = float(np.mean(with_ult)) if with_ult else 0.0
    mean_without = float(np.mean(without_ult)) if without_ult else 0.0
    exp_reward = mean_with - mean_without

    print(f"\n[Super_test 완료: {total_games}판 / 병렬 {len(tasks)}워커 / {speed_mult}배속 / {elapsed:.2f}s]")
    print("지표\t\t값\t\t비고")
    print(f"궁 시도율\t\t{ult_try_rate:.1%}\t\t{used_games}/{total_games}판")
    print(f"시전 성공률\t{cast_rate:.1%}\t\t{cast_ok}/{attempts}회")
    print(f"캔슬률\t\t{cancel_rate:.1%}\t\t{cancelled}/{attempts}회")
    print(f"명중률\t\t{hit_rate:.1%}\t\t{hits}/{cast_ok}발")
    print(f"궁 기대 보상\t{exp_reward:+.4f}\t\t(사용 {mean_with:+.4f} - 미사용 {mean_without:+.4f})")


class Game:
    def __init__(self, level="normal", demo=False, binds=None):
        import pygame
        from pygame import gfxdraw
        self.pg, self.gfx = pygame, gfxdraw
        self.binds = binds or DEFAULT_BINDINGS
        self.lookup = build_lookup(self.binds)
        pygame.init()
        try:
            self.screen = pygame.display.set_mode((W, H), pygame.SCALED | pygame.RESIZABLE)
        except pygame.error:
            self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Circle Battle")
        pygame.key.stop_text_input()
        self.clock = pygame.time.Clock()
        path = None
        for name in ("malgungothic", "applesdgothicneo", "applegothic", "nanumgothic", "notosanscjkkr", "notosanscjk"):
            path = pygame.font.match_font(name)
            if path:
                break
        self.fonts = {s: pygame.font.Font(path, s) for s in (13, 16, 20, 30, 56)}
        self.text_cache = {}
        self.arena_bg = self._make_arena_bg()
        self.layer = pygame.Surface((int(AW), int(AH)), pygame.SRCALPHA)
        self.level, self.demo = level, demo
        self.speed, self.paused, self.help = 1.0, False, False
        self.rng = np.random.default_rng()
        self.brain, self.brain_time = None, 0
        self.trainer_proc = None
        self.notice = ""
        self.running = True
        self.frame = 0
        self.restart()

    def _make_arena_bg(self):
        surf = self.pg.Surface((int(AW), int(AH)))
        self.pg.draw.rect(surf, FLOOR, (0, 0, int(AW), int(AH)), border_radius=14)
        for gx in range(100, int(AW), 100):
            self.pg.draw.line(surf, GRID, (gx, 2), (gx, int(AH) - 3))
        for gy in range(90, int(AH), 90):
            self.pg.draw.line(surf, GRID, (2, gy), (int(AW) - 3, gy))
        return surf

    def load_brain(self):
        target = MODEL_FILE if os.path.exists(MODEL_FILE) else LEGACY_MODEL_FILE
        if os.path.exists(target) and os.path.getmtime(target) != self.brain_time:
            self.brain = Brain.load(target)
            self.brain_time = os.path.getmtime(target)

    def restart(self):
        self.load_brain()
        self.sim = Sim(1, events=True)
        self.sim.delay[:] = LEVELS[self.level]["delay"]
        self.sim.hp[0, 1] = MAX_HP * LEVELS[self.level]["hp"]
        self.prev = self.sim.pos.copy()
        self.acc, self.tick = 0.0, 0
        self.held, self.mouse_held = set(), set()
        self.buffer, self.buffer_t = NONE, 0.0
        self.ai_move, self.ai_skill = np.zeros(2, np.int64), np.zeros(2, np.int64)
        self.records, self.sample, self.started = [], None, NONE
        self.rings, self.dots, self.texts, self.ghosts = [], [], [], []
        self.flash = [0.0, 0.0]
        self.shake = 0.0
        self.lag_hp = [MAX_HP, float(self.sim.hp[0, 1])]
        self.finished = False
        self.clean = not self.demo

    def press(self, skill):
        self.buffer, self.buffer_t = skill, 0.22

    def is_down(self, action):
        return any(code in (self.held if device == "key" else self.mouse_held)
                   for device, code, _ in self.binds[action])

    def label(self, action, every=True):
        names = [name for _, _, name in self.binds[action]]
        return "/".join(names) if every else names[0]

    def handle(self, ev):
        pg = self.pg
        if ev.type == pg.QUIT:
            self.running = False
        elif ev.type in (pg.KEYDOWN, pg.MOUSEBUTTONDOWN):
            device, code = ("key", ev.scancode) if ev.type == pg.KEYDOWN else ("mouse", ev.button)
            (self.held if device == "key" else self.mouse_held).add(code)
            action = self.lookup.get((device, code))
            if isinstance(action, int):
                if action != GUARD:
                    self.press(action)
            elif action:
                self.command(action)
        elif ev.type == pg.KEYUP:
            self.held.discard(ev.scancode)
            if sys.platform == "darwin" and ev.scancode == SCANCODE_CAPSLOCK:
                action = self.lookup.get(("key", ev.scancode))
                if isinstance(action, int) and self.sim.cd[0, 0, action] <= 0:
                    self.press(action)
        elif ev.type == pg.MOUSEBUTTONUP:
            self.mouse_held.discard(ev.button)
        elif ev.type == pg.WINDOWFOCUSLOST:
            self.held.clear()
            self.mouse_held.clear()
            self.buffer, self.buffer_t = NONE, 0.0

    def command(self, name):
        if name == "quit":
            self.running = False
        elif name == "restart":
            self.restart()
        elif name == "pause":
            self.paused = not self.paused
        elif name == "help":
            self.help = not self.help
        elif name == "speed":
            self.speed = {1.0: 0.5, 0.5: 2.0, 2.0: 1.0}[self.speed]
        elif name == "auto":
            self.demo = not self.demo
            self.clean = False
        elif name == "level":
            names = list(LEVELS)
            self.level = names[(names.index(self.level) + 1) % len(names)]
            self.restart()
        elif name == "fullscreen":
            self.pg.display.toggle_fullscreen()

    def sim_tick(self):
        sim = self.sim
        self.prev = sim.pos.copy()
        if self.tick % DECIDE_EVERY == 0:
            if self.sample is not None:
                o, m, mv = self.sample
                sk = self.started or (GUARD if sim.act[0, 0] == GUARD else NONE)
                if m[sk]:
                    self.records.append((o, m, mv, sk))
                self.sample, self.started = None, NONE
            sim.remember()
            obs, mask = sim.observe()[0], sim.available()[0]
            style = np.array([0])
            if self.brain:
                t = LEVELS[self.level]["temperature"]
                mv, sk = self.brain.act(obs, mask, self.rng, temperature=t)
                if self.rng.random() < LEVELS[self.level]["lapse"]:
                    mv[1], sk[1] = self.ai_move[1], NONE
            else:
                mv, sk = np.zeros(2, np.int64), np.zeros(2, np.int64)
                for s in (0, 1):
                    a, b = bot_policy(sim, s, style, self.rng)
                    mv[s], sk[s] = a[0], b[0]
            self.ai_move, self.ai_skill = mv, sk
            if self.demo and not self.brain:
                a, b = bot_policy(sim, 0, style, self.rng)
                self.ai_move[0], self.ai_skill[0] = a[0], b[0]

        world = sim.to_world(self.ai_move[None])
        skill = self.ai_skill[None].copy()
        aim = np.zeros((1, 2, 2), np.float32)
        if not self.demo:
            down = self.is_down
            d = np.array([down("right") - down("left"), down("down") - down("up")], np.float32)
            world[0, 0] = unit(d) if d.any() else 0
            skill[0, 0] = GUARD if down(GUARD) else NONE
            if self.buffer_t > 0:
                if sim.available()[0, 0, self.buffer]:
                    skill[0, 0] = self.buffer
                    self.buffer_t = 0
                self.buffer_t -= TICK
            # 마우스 방향은 회피에만 사용한다. 일반 공격은 Sim.step에서 자동으로 적을 조준한다.
            mx, my = self.pg.mouse.get_pos()
            v = np.array([mx - OX, my - OY], np.float32) - sim.pos[0, 0]
            if skill[0, 0] == DODGE and np.linalg.norm(v) > 4:
                aim[0, 0] = unit(v)
            if self.tick % DECIDE_EVERY == 0:
                self.sample = (sim.observe()[0, 0], sim.available()[0, 0], sim.to_local_index(0, world[0, 0]))
        sim.step(world, skill, aim)
        self.tick += 1
        for e in sim.events:
            self.react(e)
        sim.events.clear()
        if sim.act[0, 0] == DODGE and sim.t[0, 0] < IFRAME:
            self.ghosts.append([*sim.pos[0, 0], 0.22, 0])
        if sim.act[0, 1] == DODGE and sim.t[0, 1] < IFRAME:
            self.ghosts.append([*sim.pos[0, 1], 0.22, 1])

    def spark(self, pos, color, count, speed=190):
        for _ in range(count):
            a = self.rng.uniform(0, math.tau)
            s = self.rng.uniform(0.4, 1.0) * speed
            self.dots.append([pos[0] + math.cos(a) * RADIUS, pos[1] + math.sin(a) * RADIUS,
                              math.cos(a) * s, math.sin(a) * s, 0.25, color])

    def say(self, pos, text, color, size=20):
        stack = sum(1 for t in self.texts if t[2] > 0.45 and abs(t[0] - pos[0]) < 60)
        self.texts.append([pos[0] + self.rng.uniform(-10, 10), pos[1] - 38 - 22 * stack, 0.7, text, color, size])

    def react(self, e):
        name, a = e[0], e[1]
        sim = self.sim
        if name == "start":
            if a == 0:
                self.started = e[2]
        elif name == "hit":
            _, a, dmg, crit, guard, kind = e
            v = 1 - a
            p = sim.pos[0, v].copy()
            color = (150, 196, 255) if guard else POISON_C if kind == POISON else WHITE
            self.flash[v] = 0.05 if guard else 0.1
            self.rings.append([p[0], p[1], 0.22, 0.22, RADIUS, RADIUS + (16 if guard else 30), color])
            self.spark(p, color, 3 if kind == FRAG else 7)
            self.say(p, f"{dmg:.0f}" + ("!" if crit else ""), GOLD if crit else DIM if guard else WHITE,
                     30 if crit or kind == HEAVY else 20)
            if kind == HEAVY or crit:
                self.shake = max(self.shake, 7.0)
                if guard:
                    self.say(p - (0, 24), "가드 브레이크", GOLD, 16)
        elif name == "heal":
            p = sim.pos[0, a].copy()
            self.rings.append([p[0], p[1], 0.45, 0.45, RADIUS + 36, RADIUS, HEAL_C])
            self.say(p, "+회복", HEAL_C)
        elif name == "fooled":
            self.say(sim.pos[0, a], "속았다!", GOLD, 20)

    def update(self, real):
        if self.paused or self.help:
            return
        real = min(real, 0.1)
        dt = real * self.speed
        if not self.sim.done[0]:
            self.acc += dt
            while self.acc >= TICK and not self.sim.done[0]:
                self.acc -= TICK
                self.sim_tick()
        elif not self.finished:
            self.finish()
        for group, life in ((self.rings, 2), (self.dots, 4), (self.texts, 2), (self.ghosts, 2)):
            for item in group:
                item[life] -= dt
            group[:] = [i for i in group if i[life] > 0]
        for d in self.dots:
            d[0] += d[2] * dt
            d[1] += d[3] * dt
            d[2] *= 0.88
            d[3] *= 0.88
        for t in self.texts:
            t[1] -= 34 * dt
        self.flash = [max(0, f - dt) for f in self.flash]
        self.shake *= math.exp(-14 * real)
        for s in (0, 1):
            self.lag_hp[s] += (float(self.sim.hp[0, s]) - self.lag_hp[s]) * min(1, dt * 4)
        if self.trainer_proc and self.trainer_proc.poll() is not None:
            out = (self.trainer_proc.stdout.read() or "").strip().splitlines()
            self.notice = out[-1] if out else "AI 학습 종료"
            self.trainer_proc = None

    def finish(self):
        self.finished = True
        p = self.sim.pos[0, 1 - max(0, self.sim.winner[0])]
        self.spark(p, COLORS[1 - max(0, self.sim.winner[0])], 28, 320)
        if not self.clean or not self.brain:
            return
        try:
            total = append_player_log(self.records)
            if total >= 300 and self.trainer_proc is None:
                self.trainer_proc = subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--adapt"], stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                    env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                self.notice = "AI가 당신의 패턴을 학습 중..."
        except OSError as error:
            self.notice = f"기록 저장 실패: {error}"

    def text(self, s, pos, size=16, color=WHITE, anchor="center", alpha=255):
        key = (s, size, color)
        img = self.text_cache.get(key)
        if img is None:
            img = self.fonts[size].render(s, True, color)
            if len(self.text_cache) > 512:
                self.text_cache.clear()
            self.text_cache[key] = img
        if alpha < 255:
            img = img.copy()
            img.set_alpha(alpha)
        self.screen.blit(img, img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))}))

    def circle(self, surf, color, x, y, r, width=0, aa=True):
        x, y, r = int(x), int(y), max(1, int(r))
        if width == 0:
            self.gfx.filled_circle(surf, x, y, r, color)
            if aa:
                self.gfx.aacircle(surf, x, y, r, color)
        else:
            self.pg.draw.circle(surf, color, (x, y), r, width)
            if aa:
                self.gfx.aacircle(surf, x, y, r, color)

    def sector(self, x, y, radius, direction, arc, color):
        base = math.atan2(direction[1], direction[0])
        half = math.radians(arc) / 2
        pts = [(x, y)] + [(x + math.cos(base - half + half * i / 8) * radius,
                           y + math.sin(base - half + half * i / 8) * radius) for i in range(17)]
        self.pg.draw.polygon(self.layer, color, pts)

    def draw_fighter(self, s, p, ox, oy):
        sim, pg = self.sim, self.pg
        local_x, local_y = float(p[0]), float(p[1])
        x, y = local_x + ox, local_y + oy
        act, t = int(sim.act[0, s]), float(sim.t[0, s])
        face = (float(sim.face[0, s, 0]), float(sim.face[0, s, 1]))
        base = COLORS[s]
        if sim.hp[0, s] <= 0:
            self.circle(self.screen, (70, 74, 86), x, y, RADIUS, 2)
            return
        if act in (ATTACK, HEAVY, FEINT, BLEED) and not sim.fired[0, s]:
            shown = HEAVY if act == FEINT else act
            u = min(1.0, t / float(WINDUP[act]))
            tint = BLEED_C if shown == BLEED else GOLD if shown == HEAVY else base
            reach = float(REACH[shown]) - RADIUS * 0.5
            self.sector(local_x, local_y, reach, face, float(ARC[shown]), (*tint, 28))
            self.sector(local_x, local_y, RADIUS + (reach - RADIUS) * u, face, float(ARC[shown]), (*tint, 70))
        elif act in (ATTACK, HEAVY, BLEED) and t - WINDUP[act] < 0.12:
            base_a = math.atan2(face[1], face[0])
            half = math.radians(float(ARC[act])) / 2
            r = float(REACH[act]) - RADIUS * 0.5
            pts = [(x + math.cos(base_a - half + half * i / 6) * r, y + math.sin(base_a - half + half * i / 6) * r)
                   for i in range(13)]
            tint = BLEED_C if act == BLEED else WHITE
            pg.draw.lines(self.screen, tint, False, pts, 7 if act == HEAVY else 3)
        elif act in (POISON, FRAG) and not sim.fired[0, s]:
            u = min(1.0, t / float(WINDUP[act]))
            tint = POISON_C if act == POISON else GOLD
            end = (local_x + face[0] * (50 + 120 * u), local_y + face[1] * (50 + 120 * u))
            pg.draw.line(self.layer, (*tint, 110), (local_x, local_y), end, 3)
        elif act == HEAL:
            u = min(1.0, t / float(WINDUP[HEAL]))
            pg.draw.arc(self.screen, HEAL_C, (x - 38, y - 38, 76, 76), math.pi / 2,
                        math.pi / 2 + math.tau * u, 4)

        body = WHITE if self.flash[s] > 0 else base
        if sim.stagger[0, s] > 0 and self.flash[s] <= 0:
            body = tuple(int(c * 0.55) for c in base)
        self.circle(self.screen, body, x, y, RADIUS)
        self.circle(self.screen, BG, x, y, RADIUS - 7, aa=False)
        self.circle(self.screen, body, x + face[0] * 12, y + face[1] * 12, 6, aa=False)
        if act == GUARD:
            a = math.atan2(face[1], face[0])
            pts = [(x + math.cos(a - 1.3 + 2.6 * i / 12) * (RADIUS + 9),
                    y + math.sin(a - 1.3 + 2.6 * i / 12) * (RADIUS + 9)) for i in range(13)]
            pg.draw.lines(self.screen, (170, 208, 255), False, pts, 5)
        if sim.offbal[0, s] > 0:
            self.circle(self.screen, GOLD, x, y, RADIUS + 5, 1, aa=False)
        now = self.pg.time.get_ticks() / 1000
        for count, color, spin, rad in ((int(sim.poison[0, s]), POISON_C, 1.6, 36),
                                        (int(sim.bleed[0, s]), BLEED_C, -2.1, 44)):
            for i in range(count):
                a = now * spin + i * math.tau / count
                self.circle(self.screen, color, x + math.cos(a) * rad, y + math.sin(a) * rad, 4, aa=False)

    def draw(self):
        pg, scr, sim = self.pg, self.screen, self.sim
        self.frame += 1
        scr.fill(BG)
        k = self.shake
        jx = math.sin(self.frame * 1.7) * k if k > 0.3 else 0.0
        jy = math.cos(self.frame * 2.3) * k if k > 0.3 else 0.0
        ox, oy = OX + jx, OY + jy
        scr.blit(self.arena_bg, (int(ox), int(oy)))

        has_alpha = bool(self.ghosts or self.rings or self.dots or
                         ((sim.act[0] != NONE) & ~sim.fired[0]).any())
        if has_alpha:
            self.layer.fill((0, 0, 0, 0))

        alpha = min(1.0, self.acc / TICK)
        pos = self.prev[0] + (sim.pos[0] - self.prev[0]) * alpha
        for x, y, life, s in self.ghosts:
            self.circle(self.layer, (*COLORS[s], int(life * 320)), x, y, RADIUS - 3, 2, aa=False)
        for s in (0, 1):
            self.draw_fighter(s, pos[s], ox, oy)
            for i in range(SLOTS):
                if sim.plife[0, s, i] > 0:
                    p = (sim.ppos[0, s, i] - sim.pvel[0, s, i] * TICK * (1 - alpha) + (ox, oy)).tolist()
                    tail = (p - sim.pvel[0, s, i] * 0.035).tolist()
                    color = POISON_C if i == FRAGMENTS else GOLD
                    pg.draw.line(scr, color, tail, p, 3)
                    self.circle(scr, color, p[0], p[1], 8 if i == FRAGMENTS else 4, aa=False)
        for x, y, life, total, r0, r1, color in self.rings:
            u = 1 - life / total
            self.circle(self.layer, (*color, int(220 * (1 - u))), x, y, r0 + (r1 - r0) * u, 2, aa=False)
        for x, y, _, _, life, color in self.dots:
            pg.draw.circle(self.layer, (*color, int(min(1, life / 0.2) * 255)),
                           (int(x), int(y)), int(1.5 + life * 9))
        if has_alpha:
            scr.blit(self.layer, (int(ox), int(oy)))
        for x, y, life, s, color, size in self.texts:
            self.text(s, (x + ox, y + oy), size, color, alpha=int(255 * min(1, life / 0.3)))
        self.draw_hud()
        pg.display.flip()

    def draw_hud(self):
        pg, scr, sim = self.pg, self.screen, self.sim
        for s, name in enumerate(("PLAYER", "ENEMY")):
            x = OX if s == 0 else OX + AW - 420
            top = MAX_HP * (LEVELS[self.level]["hp"] if s else 1)
            pg.draw.rect(scr, (38, 42, 56), (x, 24, 420, 18), border_radius=4)
            for value, color in ((self.lag_hp[s], (240, 228, 205)), (float(sim.hp[0, s]), COLORS[s])):
                width = int(420 * max(0, value) / top)
                if width:
                    pg.draw.rect(scr, color, (x if s == 0 else x + 420 - width, 24, width, 18), border_radius=4)
            pg.draw.rect(scr, (38, 42, 56), (x, 46, 420, 5))
            fw = int(4.2 * float(sim.focus[0, s]))
            pg.draw.rect(scr, (180, 150, 255), (x if s == 0 else x + 420 - fw, 46, fw, 5))
            info = f"{name}  {math.ceil(float(sim.hp[0, s]))}   회복 {int(sim.heals[0, s])}"
            self.text(info, (x if s == 0 else x + 420, 65), 16, DIM, "midleft" if s == 0 else "midright")
        self.text(f"{sim.time[0]:.0f}", (W // 2, 33), 30, GOLD if sim.time[0] > SUDDEN_DEATH else WHITE)
        ai = f"신경망 {self.brain.iterations}회 학습 ({DEVICE.type})" if self.brain else "모델 없음: 스크립트 봇"
        flags = f"{LEVELS[self.level]['name']} · {ai} · x{self.speed:g}" + (" · 자동" if self.demo else "")
        self.text(flags, (W // 2, 65), 13, DIM)

        for i, skill in enumerate(BAR):
            rect = pg.Rect(OX + i * 112, 644, 104, 54)
            cd = float(sim.cd[0, 0, skill])
            usable = cd <= 0 and sim.focus[0, 0] >= COST[skill] and (skill != HEAL or sim.heals[0, 0] > 0)
            pg.draw.rect(scr, (32, 37, 52) if usable else (20, 22, 30), rect, border_radius=8)
            if cd > 0:
                fill = int(rect.h * min(1, cd / float(COOLDOWN[skill])))
                pg.draw.rect(scr, (50, 54, 70), (rect.x, rect.bottom - fill, rect.w, fill), border_radius=8)
            active = sim.act[0, 0] == skill
            pg.draw.rect(scr, COLORS[0] if active else (60, 68, 92), rect, 2, border_radius=8)
            self.text(SKILL_KO[skill], (rect.centerx, rect.y + 18), 16, WHITE if usable else DIM)
            cost = f" · {int(COST[skill])}" if COST[skill] else ""
            self.text(self.label(skill, every=False) + cost, (rect.centerx, rect.y + 40), 13, DIM)
        self.text(f"{self.label('help')} 도움말", (OX + AW, 710), 13, DIM, "midright")
        if self.notice:
            self.text(self.notice, (OX, 710), 13, GOLD, "midleft")

        if sim.done[0]:
            w = int(sim.winner[0])
            title = "승리" if w == 0 else "패배" if w == 1 else "무승부"
            self.text(title, (W // 2, 310), 56, COLORS[w] if w >= 0 else WHITE)
            self.text(f"{self.label('restart')} 다시 시작", (W // 2, 370), 20)
        elif self.paused:
            self.text("일시정지", (W // 2, 340), 56)
        if self.help:
            box = pg.Rect(300, 140, 680, 430)
            pg.draw.rect(scr, (18, 21, 30), box, border_radius=14)
            pg.draw.rect(scr, (70, 80, 110), box, 2, border_radius=14)
            k = self.label
            move = "".join(k(d) for d in ("up", "left", "down", "right"))
            lines = [
                f"{move} 이동, 마우스 조준",
                f"{k(ATTACK)} 공격,  {k(GUARD)} 방어(누르고 있기)",
                f"{k(DODGE)} 회피(짧은 무적),  {k(HEAVY)} 강공격,  {k(BLEED)} 출혈 베기",
                f"{k(FEINT)} 페인트,  {k(POISON)} 독병,  {k(FRAG)} 파편탄,  {k(HEAL)} 회복(맞으면 끊김)",
                "", "강공격은 방어를 깬다", "빠른 공격은 강공격 준비 초반(절반 전)만 끊는다",
                "페인트에 속아 방어/회피하면 균형 상실", "",
                f"{k('pause')} 일시정지  {k('restart')} 재시작  {k('speed')} 배속  {k('auto')} 자동",
                f"{k('level')} 난이도  {k('fullscreen')} 전체화면  {k('quit')} 종료",
            ]
            for i, line in enumerate(lines):
                self.text(line, (W // 2, 172 + i * 37), 20)

    def run(self):
        try:
            while self.running:
                real = self.clock.tick(60) / 1000
                for ev in self.pg.event.get():
                    self.handle(ev)
                self.update(real)
                self.draw()
        except KeyboardInterrupt:
            pass
        finally:
            if self.trainer_proc:
                self.trainer_proc.terminate()
            self.pg.quit()


# ============================================================================
# [main]
# ============================================================================
def selftest():
    def check(cond, label):
        if not cond:
            raise AssertionError(label)
        print("  OK ", label)

    def duel(dist=80):
        s = Sim(1, 0)
        s.pos[0] = [[400, 270], [400 + dist, 270]]
        s.face[0] = [[1, 0], [-1, 0]]
        return s

    def run(s, a, b, ticks):
        sk = np.array([[a, b]])
        for _ in range(ticks):
            s.step(np.zeros((1, 2, 2), np.float32), sk)
            sk = np.where(sk == GUARD, GUARD, NONE)

    s = duel(); run(s, ATTACK, NONE, 10)
    plain = MAX_HP - s.hp[0, 1]
    check(plain > 0, "공격 적중")
    s = duel(); run(s, ATTACK, GUARD, 10)
    check(0 < MAX_HP - s.hp[0, 1] < plain * 0.6, "방어 시 피해 감소")
    s = duel(); run(s, HEAVY, GUARD, 22)
    check(s.stagger[0, 1] > 0 and s.act[0, 1] == NONE, "강공격 가드 브레이크")
    s = duel(); run(s, ATTACK, HEAVY, 25)
    check(s.hp[0, 0] == MAX_HP, "빠른 공격이 강공격을 끊음")
    s = duel(); run(s, FEINT, GUARD, 13)
    check(s.offbal[0, 1] > 0 and s.hp[0, 1] == MAX_HP, "페인트로 균형 상실")
    s = duel(); run(s, BLEED, NONE, 12)
    check(s.bleed[0, 1] == 1, "출혈")
    s = duel(250); run(s, POISON, NONE, 40)
    check(s.poison[0, 1] == 2, "독병")
    s = duel(180); run(s, FRAG, NONE, 40)
    check(s.hp[0, 1] < MAX_HP and not (s.plife > 0).any(), "파편 적중 및 제거")
    s = duel(); s.hp[0, 0] = 500; run(s, HEAL, NONE, 32)
    check(s.hp[0, 0] > 700 and s.heals[0, 0] == 2, "회복")
    s = duel(); s.hp[0, 1] = 1; run(s, ATTACK, NONE, 10)
    check(bool(s.done[0]) and s.winner[0] == 0, "승패 판정")
    a, b = duel(), duel(); a.act[0, 0], b.act[0, 0] = FEINT, HEAVY
    check(np.array_equal(a.visible(), b.visible()), "AI는 페인트와 강공격을 구별할 수 없음")
    s = Sim(64, 1)
    rng = np.random.default_rng(1)
    brain = Brain()
    while not s.done.all():
        s.remember()
        o, m = s.observe(), s.available()
        mv, sk = brain.act(o.reshape(128, -1), m.reshape(128, -1), rng)
        for _ in range(3):
            s.step(s.to_world(mv.reshape(64, 2)), sk.reshape(64, 2))
    check(np.isfinite(s.observe()).all(), "무작위 64판 완주, 관측값 정상")
    keys = build_lookup(DEFAULT_BINDINGS)
    check(keys["key", 225] == POISON and keys["key", SCANCODE_CAPSLOCK] == FRAG
          and keys["key", 44] == DODGE, "기본 키: LSHIFT 독병, CAPS 파편탄, SPACE 회피")
    check(("key", 30) not in keys and ("key", 31) not in keys, "숫자키 1, 2 매핑 없음")
    check(set(BAR) <= set(DEFAULT_BINDINGS), "HUD의 모든 스킬에 키가 있음")
    print("모든 검사 통과")


def main():
    ap = argparse.ArgumentParser(description="Realtime circle battle")
    ap.add_argument("--level", choices=LEVELS, default="normal")
    ap.add_argument("--demo", action="store_true", help="자동 전투")
    ap.add_argument("--train", type=int, metavar="N", help="PPO N회 반복 학습 (기존 모델에서 이어서)")
    ap.add_argument("--fresh", action="store_true", help="--train 시 처음부터")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--adapt", action="store_true", help="플레이 기록으로 AI 조정")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--Super_test", action="store_true", help="룰 확인 후 200판 병렬 10배속 지표 테스트")
    ap.add_argument("--super-games", type=int, default=200)
    ap.add_argument("--super-workers", type=int, default=None)
    
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if args.selftest:
        selftest()
    elif args.train:
        brain = None if args.fresh else Brain.load()
        brain = brain or Brain()
        Trainer(brain, seed=brain.iterations).train(args.train, save_path=MODEL_FILE)
        brain.save(compress=True)
        print("저장:", MODEL_FILE)
    elif args.eval:
        brain = Brain.load()
        if not brain:
            sys.exit("ai_model.pt 가 없습니다. --train 300 을 먼저 실행하세요.")
        for name in ("random", "bot"):
            print(f"{name:>6} 상대 승률: {evaluate(brain, name):.1%}  체력 우위 {evaluate(brain, name, margin=True):+.0%}")
        print(f"학습 전 신경망 상대 승률: {evaluate(brain, Brain(99)):.1%}")
    elif args.adapt:
        adapt()
    elif args.Super_test:
        super_test(games=args.super_games, speed_mult=10, workers=args.super_workers)
    else:
        import pygame
        Game(args.level, args.demo).run()



if __name__ == "__main__":
    main()