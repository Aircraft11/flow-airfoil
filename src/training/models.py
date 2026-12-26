"""Neural network components and the conditional flow-matching objective."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def mlp(sizes: list[int], dropout: float = 0.0, norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 2):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if norm:
            layers.append(nn.LayerNorm(sizes[i + 1]))
        layers.append(nn.SiLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class GatedResidualBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, 2 * hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(self.norm(x)).chunk(2, dim=-1)
        h = F.silu(gate) * value
        h = self.fc2(self.drop(h))
        return x + h / math.sqrt(2.0)


class UngatedResidualBlock(nn.Module):
    """Residual block that removes only multiplicative feature gating."""

    def __init__(self, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        h = self.fc2(self.drop(h))
        return x + h / math.sqrt(2.0)


class ResidualMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int,
        depth: int,
        dropout: float = 0.0,
        gated: bool = True,
    ):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        block_type = GatedResidualBlock if gated else UngatedResidualBlock
        self.blocks = nn.ModuleList([block_type(hidden, dropout) for _ in range(max(1, depth))])
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = block(h)
        return self.out(self.out_norm(h))


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = max(2, int(dim))
        half = max(1, self.dim // 2)
        freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        freqs = self.freqs.to(device=t.device, dtype=t.dtype)
        angles = math.pi * t * freqs[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = torch.cat([emb, t], dim=-1)
        return emb[:, : self.dim]


class ConditionEncoder(nn.Module):
    """Residual condition adapter initialized as the identity when dimensions match."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int,
        depth: int = 2,
        dropout: float = 0.0,
        fourier_features: bool = False,
        zero_init: bool = True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.fourier_features = bool(fourier_features)
        feature_dim = self.in_dim * (3 if self.fourier_features else 1)
        self.base = nn.Identity() if self.in_dim == self.out_dim else nn.Linear(self.in_dim, self.out_dim)
        self.adapter = ResidualMLP(feature_dim, self.out_dim, hidden, depth=max(1, depth), dropout=dropout)
        if zero_init:
            nn.init.zeros_(self.adapter.out.weight)
            nn.init.zeros_(self.adapter.out.bias)

    def _features(self, cond: torch.Tensor) -> torch.Tensor:
        if not self.fourier_features:
            return cond
        return torch.cat([cond, torch.sin(math.pi * cond), torch.cos(math.pi * cond)], dim=-1)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.base(cond) + self.adapter(self._features(cond))


class GatedMoEHead(nn.Module):
    """Small dense MoE head for flow-regime specialization without LLM-scale overhead."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int, n_experts: int, dropout: float, residual: bool = False):
        super().__init__()
        self.gate = nn.Linear(in_dim, n_experts)
        self.experts = nn.ModuleList(
            [
                ResidualMLP(in_dim, out_dim, hidden, depth=2, dropout=dropout)
                if residual
                else mlp([in_dim, hidden, hidden, out_dim], dropout=dropout)
                for _ in range(n_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.gate(x)
        weights = torch.softmax(logits, dim=-1)
        ys = torch.stack([expert(x) for expert in self.experts], dim=-1)
        y = torch.einsum("bke,be->bk", ys, weights)
        load = weights.mean(dim=0)
        load_balance = (load * torch.log(load * len(load) + 1e-8)).sum()
        return y, load_balance


class ScalarTokenTransformerAeroPredictor(nn.Module):
    """Tokenizes PARSEC parameters and operating variables before aerodynamic regression."""

    def __init__(
        self,
        shape_dim: int,
        op_dim: int,
        out_dim: int,
        hidden: int,
        depth: int,
        dropout: float,
        separate_heads: bool = False,
    ):
        super().__init__()
        self.shape_dim = int(shape_dim)
        self.op_dim = int(op_dim)
        self.out_dim = int(out_dim)
        self.n_tokens = self.shape_dim + self.op_dim
        self.value = nn.Linear(1, hidden)
        self.type_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1, hidden))
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        heads = 8
        while heads > 1 and hidden % heads != 0:
            heads //= 2
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=4 * hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=max(1, int(depth)))
        self.norm = nn.LayerNorm(hidden)
        head_hidden = max(64, hidden // 2)
        if separate_heads:
            self.heads = nn.ModuleList([mlp([hidden, head_hidden, 1], dropout=dropout) for _ in range(out_dim)])
            self.head = None
        else:
            self.head = mlp([hidden, head_hidden, out_dim], dropout=dropout)
            self.heads = None

    def forward(self, shape: torch.Tensor, aero_context: torch.Tensor) -> torch.Tensor:
        scalars = torch.cat([shape, aero_context[:, : self.op_dim]], dim=-1).unsqueeze(-1)
        tokens = self.value(scalars)
        cls = self.cls.expand(shape.shape[0], -1, -1)
        h = torch.cat([cls, tokens], dim=1) + self.type_embed
        pooled = self.norm(self.encoder(h)[:, 0])
        if self.heads is not None:
            return torch.cat([head(pooled) for head in self.heads], dim=-1)
        if self.head is None:
            raise RuntimeError("ScalarTokenTransformerAeroPredictor has no output head")
        return self.head(pooled)


class ForwardAeroPredictor(nn.Module):
    def __init__(
        self,
        shape_dim: int,
        op_dim: int = 2,
        out_dim: int = 3,
        hidden: int = 512,
        depth: int = 5,
        dropout: float = 0.05,
        moe_experts: int = 0,
        residual: bool = False,
        head_mode: str = "shared",
    ):
        super().__init__()
        in_dim = shape_dim + op_dim
        self.moe = moe_experts > 1
        self.head_mode = str(head_mode).strip().lower()
        self.separate_heads = self.head_mode in {"separate", "component", "componentwise", "per_target"}
        self.transformer_head = self.head_mode in {
            "transformer",
            "token_transformer",
            "transformer_separate",
            "token_transformer_separate",
        }
        if self.moe and (self.separate_heads or self.transformer_head):
            raise ValueError("MoE aerodynamic heads cannot be combined with separate or transformer heads")
        if self.moe:
            self.net = GatedMoEHead(in_dim, out_dim, hidden, moe_experts, dropout, residual=residual)
        elif self.transformer_head:
            self.net = ScalarTokenTransformerAeroPredictor(
                shape_dim=shape_dim,
                op_dim=op_dim,
                out_dim=out_dim,
                hidden=hidden,
                depth=depth,
                dropout=dropout,
                separate_heads=self.head_mode.endswith("separate"),
            )
        elif self.separate_heads:
            if residual:
                self.feature = ResidualMLP(in_dim, hidden, hidden, depth=depth, dropout=dropout)
            else:
                self.feature = mlp([in_dim] + [hidden] * depth + [hidden], dropout=dropout)
            head_hidden = max(64, hidden // 2)
            self.heads = nn.ModuleList([mlp([hidden, head_hidden, 1], dropout=dropout) for _ in range(out_dim)])
        elif residual:
            self.net = ResidualMLP(in_dim, out_dim, hidden, depth=depth, dropout=dropout)
        else:
            self.net = mlp([in_dim] + [hidden] * depth + [out_dim], dropout=dropout)

    def forward(self, shape: torch.Tensor, aero_context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([shape, aero_context[:, :2]], dim=-1)
        if self.moe:
            return self.net(x)
        if self.transformer_head:
            return self.net(shape, aero_context), x.new_tensor(0.0)
        if self.separate_heads:
            h = self.feature(x)
            return torch.cat([head(h) for head in self.heads], dim=-1), x.new_tensor(0.0)
        return self.net(x), x.new_tensor(0.0)


class ConditionalCoupling(nn.Module):
    def __init__(
        self,
        dim: int,
        cond_dim: int,
        hidden: int,
        mask: torch.Tensor,
        dropout: float,
        depth: int = 3,
        residual: bool = False,
        zero_init: bool = False,
        adaptive: bool = False,
        adaptive_strength: float = 0.25,
    ):
        super().__init__()
        self.register_buffer("mask", mask)
        self.adaptive = bool(adaptive)
        self.adaptive_strength = max(0.0, float(adaptive_strength))
        self.net = (
            ResidualMLP(dim + cond_dim, 2 * dim, hidden, depth=depth, dropout=dropout)
            if residual
            else mlp([dim + cond_dim] + [hidden] * depth + [2 * dim], dropout=dropout)
        )
        if self.adaptive:
            self.cond_affine = mlp([cond_dim, hidden, 4 * dim], dropout=0.0)
            final_adaptive = next((m for m in reversed(list(self.cond_affine.modules())) if isinstance(m, nn.Linear)), None)
            if final_adaptive is not None:
                nn.init.zeros_(final_adaptive.weight)
                nn.init.zeros_(final_adaptive.bias)
        if zero_init:
            final_linear = next((m for m in reversed(list(self.net.modules())) if isinstance(m, nn.Linear)), None)
            if final_linear is not None:
                nn.init.zeros_(final_linear.weight)
                nn.init.zeros_(final_linear.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, reverse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        x_masked = x * self.mask
        h = torch.cat([x_masked, cond], dim=-1)
        shift, log_scale = self.net(h).chunk(2, dim=-1)
        if self.adaptive:
            shift_gain, shift_bias, scale_gain, scale_bias = self.cond_affine(cond).chunk(4, dim=-1)
            strength = self.adaptive_strength
            shift = shift * (1.0 + strength * torch.tanh(shift_gain)) + strength * torch.tanh(shift_bias)
            log_scale = log_scale * (1.0 + strength * torch.tanh(scale_gain)) + strength * torch.tanh(scale_bias)
        log_scale = 1.8 * torch.tanh(log_scale / 1.8)
        shift = shift * (1.0 - self.mask)
        log_scale = log_scale * (1.0 - self.mask)
        if reverse:
            y = x_masked + (1.0 - self.mask) * ((x - shift) * torch.exp(-log_scale))
            log_det = -log_scale.sum(dim=-1)
        else:
            y = x_masked + (1.0 - self.mask) * (x * torch.exp(log_scale) + shift)
            log_det = log_scale.sum(dim=-1)
        return y, log_det


class ConditionalRealNVP(nn.Module):
    def __init__(
        self,
        dim: int,
        cond_dim: int,
        hidden: int = 512,
        n_layers: int = 10,
        dropout: float = 0.02,
        coupling_depth: int = 3,
        residual: bool = False,
        zero_init: bool = False,
        adaptive_coupling: bool = False,
        adaptive_coupling_strength: float = 0.25,
    ):
        super().__init__()
        layers = []
        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2 :: 2] = 1.0
            layers.append(
                ConditionalCoupling(
                    dim,
                    cond_dim,
                    hidden,
                    mask,
                    dropout,
                    coupling_depth,
                    residual,
                    zero_init,
                    adaptive=adaptive_coupling,
                    adaptive_strength=adaptive_coupling_strength,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_det = x.new_zeros(x.shape[0])
        z = x
        for layer in self.layers:
            z, ld = layer(z, cond, reverse=False)
            log_det = log_det + ld
        return z, log_det

    def inverse(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = z
        for layer in reversed(self.layers):
            x, _ = layer(x, cond, reverse=True)
        return x

    def nll(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z, log_det = self.forward(x, cond)
        log_prob = -0.5 * (z.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1)
        return -(log_prob + log_det)


class ConditionalFlowMatchingGenerator(nn.Module):
    def __init__(
        self,
        dim: int,
        cond_dim: int,
        hidden: int = 512,
        depth: int = 4,
        dropout: float = 0.02,
        residual: bool = True,
        gated_residual_blocks: bool = True,
        time_embed_dim: int = 64,
        solver: str = "heun",
        sigma_min: float = 0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.cond_dim = int(cond_dim)
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        in_dim = self.dim + self.cond_dim + int(time_embed_dim)
        self.vector_net = (
            ResidualMLP(
                in_dim,
                self.dim,
                hidden,
                depth=max(1, depth),
                dropout=dropout,
                gated=gated_residual_blocks,
            )
            if residual
            else mlp([in_dim] + [hidden] * max(1, depth) + [self.dim], dropout=dropout)
        )
        self.solver = str(solver).strip().lower()
        self.sigma_min = min(max(float(sigma_min), 0.0), 0.999)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        time_features = self.time_embed(t)
        return self.vector_net(torch.cat([x_t, cond, time_features], dim=-1))

    def flow_matching_loss(self, x_1: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        batch = x_1.shape[0]
        x_0 = torch.randn_like(x_1)
        t = torch.rand(batch, 1, device=x_1.device, dtype=x_1.dtype)
        sigma = self.sigma_min
        x_t = (1.0 - (1.0 - sigma) * t) * x_0 + t * x_1
        target_velocity = x_1 - (1.0 - sigma) * x_0
        pred_velocity = self.velocity(x_t, t, cond)
        return F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1)

    def sample(self, z: torch.Tensor, cond: torch.Tensor, steps: int = 16, solver: Optional[str] = None) -> torch.Tensor:
        steps = max(1, int(steps))
        method = str(solver or self.solver).strip().lower()
        x = z
        dt = 1.0 / float(steps)
        for i in range(steps):
            t0 = z.new_full((z.shape[0], 1), i / float(steps))
            v0 = self.velocity(x, t0, cond)
            if method == "heun":
                x_euler = x + dt * v0
                t1 = z.new_full((z.shape[0], 1), min(1.0, (i + 1) / float(steps)))
                v1 = self.velocity(x_euler, t1, cond)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0
        return x


class JointAeroFlowDiffusion(nn.Module):
    """Conditional ODE connecting [aerodynamic coefficients, latent] to shape.

    In the released model, the source contains three normalized
    aerodynamic coefficients and 17 latent components. The destination contains
    20 normalized CST coefficients.
    """

    def __init__(
        self,
        shape_dim: int,
        cond_dim: int,
        target_dim: int = 3,
        hidden: int = 512,
        depth: int = 4,
        dropout: float = 0.02,
        residual: bool = True,
        gated_residual_blocks: bool = True,
        time_embed_dim: int = 64,
        solver: str = "heun",
        sigma_min: float = 0.0,
        reverse_train_steps: int = 2,
        latent_prior_clip: float = 0.0,
        adaptive_coupling: bool = False,
        adaptive_coupling_strength: float = 0.25,
    ):
        super().__init__()
        if int(shape_dim) <= int(target_dim):
            raise ValueError("shape_dim must be larger than target_dim for joint aero flow diffusion")
        self.shape_dim = int(shape_dim)
        self.target_dim = int(target_dim)
        self.latent_dim = self.shape_dim - self.target_dim
        self.cond_dim = int(cond_dim)
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        in_dim = self.shape_dim + self.cond_dim + int(time_embed_dim)
        self.vector_net = (
            ResidualMLP(
                in_dim,
                self.shape_dim,
                hidden,
                depth=max(1, depth),
                dropout=dropout,
                gated=gated_residual_blocks,
            )
            if residual
            else mlp([in_dim] + [hidden] * max(1, depth) + [self.shape_dim], dropout=dropout)
        )
        self.adaptive_coupling = bool(adaptive_coupling)
        self.adaptive_coupling_strength = max(0.0, float(adaptive_coupling_strength))
        self.cond_affine = None
        if self.adaptive_coupling:
            self.cond_affine = mlp([self.cond_dim, max(64, hidden // 2), 2 * self.shape_dim], dropout=0.0)
            final_adaptive = next(
                (module for module in reversed(list(self.cond_affine.modules())) if isinstance(module, nn.Linear)),
                None,
            )
            if final_adaptive is not None:
                nn.init.zeros_(final_adaptive.weight)
                nn.init.zeros_(final_adaptive.bias)
        self.solver = str(solver).strip().lower()
        self.sigma_min = min(max(float(sigma_min), 0.0), 0.999)
        self.reverse_train_steps = max(1, int(reverse_train_steps))
        self.latent_prior_clip = max(0.0, float(latent_prior_clip))

    def source_from_aero(self, aero: torch.Tensor, temperature: float = 1.0, latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        target = aero[:, 2 : 2 + self.target_dim]
        if latent is None:
            latent = torch.randn(aero.shape[0], self.latent_dim, device=aero.device, dtype=aero.dtype) * float(temperature)
            if self.latent_prior_clip > 0:
                latent = latent.clamp(-self.latent_prior_clip, self.latent_prior_clip)
        elif latent.shape[-1] != self.latent_dim:
            raise ValueError(f"latent dimension must be {self.latent_dim}, got {latent.shape[-1]}")
        return torch.cat([target, latent], dim=-1)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        time_features = self.time_embed(t)
        velocity = self.vector_net(torch.cat([x_t, cond, time_features], dim=-1))
        if self.cond_affine is not None:
            gain, bias = self.cond_affine(cond).chunk(2, dim=-1)
            strength = self.adaptive_coupling_strength
            velocity = velocity * (1.0 + strength * torch.tanh(gain)) + strength * torch.tanh(bias)
        return velocity

    def flow_matching_loss(
        self,
        x_1: torch.Tensor,
        aero: torch.Tensor,
        cond: torch.Tensor,
        source_latent: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_0 = self.source_from_aero(aero, latent=source_latent)
        batch = x_1.shape[0]
        t = torch.rand(batch, 1, device=x_1.device, dtype=x_1.dtype)
        sigma = self.sigma_min
        # With sigma_min=0, the training path is linear from x_0 to x_1.
        x_t = (1.0 - (1.0 - sigma) * t) * x_0 + t * x_1
        target_velocity = x_1 - (1.0 - sigma) * x_0
        pred_velocity = self.velocity(x_t, t, cond)
        return F.mse_loss(pred_velocity, target_velocity, reduction="none").mean(dim=-1)

    def integrate(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        steps: int = 16,
        reverse: bool = False,
        solver: Optional[str] = None,
    ) -> torch.Tensor:
        """Integrate source to shape, or shape to source when reverse is true."""
        steps = max(1, int(steps))
        method = str(solver or self.solver).strip().lower()
        direction = -1.0 if reverse else 1.0
        dt = direction / float(steps)
        state = x
        for i in range(steps):
            if reverse:
                t0_value = 1.0 - i / float(steps)
                t1_value = max(0.0, 1.0 - (i + 1) / float(steps))
            else:
                t0_value = i / float(steps)
                t1_value = min(1.0, (i + 1) / float(steps))
            t0 = x.new_full((x.shape[0], 1), t0_value)
            v0 = self.velocity(state, t0, cond)
            if method == "heun":
                # Use an Euler prediction to estimate the slope at the next time.
                euler = state + dt * v0
                t1 = x.new_full((x.shape[0], 1), t1_value)
                v1 = self.velocity(euler, t1, cond)
                state = state + 0.5 * dt * (v0 + v1)
            else:
                state = state + dt * v0
        return state

    def sample(self, aero: torch.Tensor, cond: torch.Tensor, temperature: float = 1.0, steps: int = 16, solver: Optional[str] = None) -> torch.Tensor:
        source = self.source_from_aero(aero, temperature=temperature)
        return self.integrate(source, cond, steps=steps, reverse=False, solver=solver)

    def encode(self, shape: torch.Tensor, cond: torch.Tensor, steps: int = 16, solver: Optional[str] = None) -> tuple[torch.Tensor, torch.Tensor]:
        source_hat = self.integrate(shape, cond, steps=steps, reverse=True, solver=solver)
        return source_hat[:, : self.target_dim], source_hat[:, self.target_dim :]


@dataclass
class ModelOutput:
    loss: torch.Tensor
    forward_loss: torch.Tensor
    flow_nll: torch.Tensor
    cycle_loss: torch.Tensor
    anchor_cycle_loss: torch.Tensor
    swap_cycle_loss: torch.Tensor
    condition_response_loss: torch.Tensor
    internal_consistency_loss: torch.Tensor
    geometry_loss: torch.Tensor
    distribution_loss: torch.Tensor
    direct_shape_loss: torch.Tensor
    direct_coord_loss: torch.Tensor
    aero_teacher_loss: torch.Tensor
    moe_loss: torch.Tensor
    pred_aero: torch.Tensor


class BidirectionalAirfoilFlow(nn.Module):
    """Assemble the flow, aerodynamic prediction, and consistency objectives."""

    def __init__(
        self,
        shape_dim: int,
        aero_dim: int = 6,
        hidden: int = 512,
        flow_layers: int = 10,
        predictor_depth: int = 5,
        aero_head_mode: str = "shared",
        dropout: float = 0.05,
        moe_experts: int = 0,
        flow_weight: float = 0.2,
        cycle_weight: float = 0.05,
        moe_weight: float = 0.01,
        aero_loss_weights: Optional[Sequence[float]] = None,
        residual_mlp: bool = False,
        gated_residual_blocks: bool = True,
        coupling_depth: int = 3,
        zero_init_flow: bool = False,
        predictor_hidden: Optional[int] = None,
        forward_loss_weight: float = 1.0,
        forward_mse_weight: float = 0.0,
        condition_dropout: float = 0.0,
        shape_noise_std: float = 0.0,
        cycle_samples: int = 1,
        cycle_temperature: float = 0.7,
        cycle_softmin_beta: float = 0.0,
        cycle_cvar_weight: float = 0.0,
        cycle_cvar_quantile: float = 0.9,
        tail_risk_weight: float = 0.0,
        tail_risk_center: float = 1.5,
        tail_risk_sharpness: float = 0.35,
        physical_cd_weight: float = 0.0,
        aero_logcd_mean: float = 0.0,
        aero_logcd_std: float = 1.0,
        anchor_cycle_weight: float = 0.0,
        swap_cycle_weight: float = 0.0,
        swap_latent_detach: bool = True,
        condition_response_weight: float = 0.0,
        condition_response_delta_std: float = 0.08,
        condition_response_temperature: float = 0.35,
        internal_consistency_weight: float = 0.0,
        internal_consistency_samples: int = 1,
        internal_consistency_temperature: float = 0.35,
        internal_consistency_anchor_weight: float = 0.0,
        internal_consistency_r2_weight: float = 0.0,
        internal_consistency_r2_weights: Optional[list[float]] = None,
        forward_r2_weight: float = 0.0,
        forward_r2_weights: Optional[list[float]] = None,
        condition_embed_dim: int = 0,
        condition_encoder_depth: int = 2,
        condition_fourier_features: bool = False,
        adaptive_coupling: bool = False,
        adaptive_coupling_strength: float = 0.25,
        generator_type: str = "realnvp",
        flow_matching_steps_train: int = 4,
        flow_matching_steps_eval: int = 16,
        flow_matching_time_embed_dim: int = 64,
        flow_matching_depth: int = 4,
        flow_matching_solver: str = "heun",
        flow_matching_sigma_min: float = 0.0,
        joint_forward_residual_weight: float = 0.0,
        joint_forward_flow_weight: float = 1.0,
        generated_geometry_weight: float = 0.0,
        generated_distribution_weight: float = 0.0,
        generated_geometry_cvar_weight: float = 0.0,
        generated_geometry_cvar_quantile: float = 0.85,
        generated_geometry_temperature: float = 0.35,
        generated_geometry_samples: int = 1,
        generated_surface_envelope_weight: float = 0.0,
        generated_distribution_quantile_weight: float = 0.0,
        generated_feature_range_weight: float = 0.0,
        generated_surface_feature_match_weight: float = 0.0,
        dataset_feature_geometry_weight: float = 0.0,
        shape_feature_bound_padding: float = 0.0,
        generated_distribution_feature_weights: Optional[Sequence[float]] = None,
        bounded_flow_space: bool = False,
        use_dataset_flow_bounds: bool = True,
        fix_parsec_te_labels: bool = False,
        latent_prior_clip: float = 0.0,
        joint_source_latent_mode: str = "random",
        latent_compact_weight: float = 0.0,
        latent_mmd_weight: float = 0.0,
        shape_direct_weight: float = 0.0,
        shape_direct_mse_weight: float = 0.0,
        shape_direct_geometry_weight: float = 0.0,
        shape_direct_coord_weight: float = 0.0,
        shape_direct_keypoint_weight: float = 0.0,
        shape_decoder_hidden: Optional[int] = None,
        shape_decoder_depth: int = 5,
        shape_decoder_bounded: bool = False,
        shape_generation_blend: float = 0.0,
        coord_direct_weight: float = 0.0,
        coord_direct_keypoint_weight: float = 0.0,
        coord_direct_geometry_weight: float = 0.0,
        coord_decoder_hidden: Optional[int] = None,
        coord_decoder_depth: int = 5,
        coord_decoder_bounded: bool = True,
        shape_raw_mean: Optional[Sequence[float]] = None,
        shape_raw_std: Optional[Sequence[float]] = None,
        shape_feature_lower: Optional[Sequence[float]] = None,
        shape_feature_upper: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.shape_dim = shape_dim
        self.aero_dim = aero_dim
        normalized_generator = str(generator_type).strip().lower()
        if normalized_generator in {"realnvp", "conditional_realnvp", "flow"}:
            normalized_generator = "realnvp"
        elif normalized_generator in {"flow_matching", "conditional_flow_matching", "cfm", "rectified_flow"}:
            normalized_generator = "flow_matching"
        elif normalized_generator in {
            "joint_flow_diffusion",
            "joint_flow_matching",
            "joint_cfm",
            "performance_flow_diffusion",
            "aero_inn_flow",
        }:
            normalized_generator = "joint_flow_diffusion"
        elif normalized_generator in {
            "joint_realnvp",
            "glaws_inn",
            "inn",
            "aero_inn_realnvp",
            "performance_realnvp",
        }:
            normalized_generator = "joint_realnvp"
        else:
            raise ValueError(
                "generator_type must be 'realnvp', 'flow_matching', 'joint_flow_diffusion', or 'joint_realnvp'"
            )
        self.generator_type = normalized_generator
        self.flow_matching_steps_train = max(1, int(flow_matching_steps_train))
        self.flow_matching_steps_eval = max(1, int(flow_matching_steps_eval))
        self.flow_matching_solver = str(flow_matching_solver).strip().lower()
        self.flow_cond_dim = int(condition_embed_dim) if int(condition_embed_dim) > 0 else aero_dim
        self.condition_encoder = (
            ConditionEncoder(
                aero_dim,
                self.flow_cond_dim,
                hidden=max(64, hidden // 2),
                depth=condition_encoder_depth,
                dropout=dropout,
                fourier_features=condition_fourier_features,
                zero_init=True,
            )
            if int(condition_embed_dim) > 0
            else nn.Identity()
        )
        self.joint_forward_residual_weight = max(0.0, float(joint_forward_residual_weight))
        use_residual_predictor = not (
            normalized_generator in {"joint_flow_diffusion", "joint_realnvp"}
            and self.joint_forward_residual_weight <= 0
        )
        self.forward_predictor = (
            ForwardAeroPredictor(
                shape_dim=shape_dim,
                hidden=int(predictor_hidden) if predictor_hidden is not None else hidden,
                depth=predictor_depth,
                dropout=dropout,
                moe_experts=moe_experts,
                residual=residual_mlp,
                head_mode=aero_head_mode,
            )
            if use_residual_predictor
            else None
        )
        # Deprecated direct decoders are intentionally not instantiated. Generation and
        # inverse prediction must pass through the flow / flow-matching bridge only.
        _ = (
            shape_decoder_hidden,
            shape_decoder_depth,
            shape_decoder_bounded,
            shape_generation_blend,
            coord_decoder_hidden,
            coord_decoder_depth,
            coord_decoder_bounded,
        )
        self.joint_forward_flow_weight = max(0.0, float(joint_forward_flow_weight))
        if self.generator_type in {"realnvp", "joint_realnvp"}:
            self.flow = ConditionalRealNVP(
                shape_dim,
                self.flow_cond_dim,
                hidden=hidden,
                n_layers=flow_layers,
                dropout=dropout,
                coupling_depth=coupling_depth,
                residual=residual_mlp,
                zero_init=zero_init_flow,
                adaptive_coupling=adaptive_coupling,
                adaptive_coupling_strength=adaptive_coupling_strength,
            )
        elif self.generator_type == "flow_matching":
            self.flow = ConditionalFlowMatchingGenerator(
                shape_dim,
                self.flow_cond_dim,
                hidden=hidden,
                depth=flow_matching_depth,
                dropout=dropout,
                residual=residual_mlp,
                gated_residual_blocks=gated_residual_blocks,
                time_embed_dim=flow_matching_time_embed_dim,
                solver=flow_matching_solver,
                sigma_min=flow_matching_sigma_min,
            )
        else:
            self.flow = JointAeroFlowDiffusion(
                shape_dim,
                self.flow_cond_dim,
                target_dim=3,
                hidden=hidden,
                depth=flow_matching_depth,
                dropout=dropout,
                residual=residual_mlp,
                gated_residual_blocks=gated_residual_blocks,
                time_embed_dim=flow_matching_time_embed_dim,
                solver=flow_matching_solver,
                sigma_min=flow_matching_sigma_min,
                reverse_train_steps=flow_matching_steps_train,
                adaptive_coupling=adaptive_coupling,
                adaptive_coupling_strength=adaptive_coupling_strength,
            )
        self.flow_weight = flow_weight
        self.cycle_weight = cycle_weight
        self.moe_weight = moe_weight
        self.forward_loss_weight = max(0.0, float(forward_loss_weight))
        self.forward_mse_weight = max(0.0, float(forward_mse_weight))
        self.condition_dropout = min(max(float(condition_dropout), 0.0), 0.95)
        self.shape_noise_std = max(0.0, float(shape_noise_std))
        self.cycle_samples = max(1, int(cycle_samples))
        self.cycle_temperature = max(0.0, float(cycle_temperature))
        self.cycle_softmin_beta = max(0.0, float(cycle_softmin_beta))
        self.cycle_cvar_weight = max(0.0, float(cycle_cvar_weight))
        self.cycle_cvar_quantile = min(max(float(cycle_cvar_quantile), 0.0), 0.999)
        self.tail_risk_weight = max(0.0, float(tail_risk_weight))
        self.tail_risk_center = float(tail_risk_center)
        self.tail_risk_sharpness = max(float(tail_risk_sharpness), 1e-4)
        self.physical_cd_weight = max(0.0, float(physical_cd_weight))
        self.register_buffer("aero_logcd_mean", torch.tensor(float(aero_logcd_mean), dtype=torch.float32), persistent=False)
        self.register_buffer("aero_logcd_std", torch.tensor(max(float(aero_logcd_std), 1e-8), dtype=torch.float32), persistent=False)
        self.anchor_cycle_weight = max(0.0, float(anchor_cycle_weight))
        self.swap_cycle_weight = max(0.0, float(swap_cycle_weight))
        self.swap_latent_detach = bool(swap_latent_detach)
        self.condition_response_weight = max(0.0, float(condition_response_weight))
        self.condition_response_delta_std = max(0.0, float(condition_response_delta_std))
        self.condition_response_temperature = max(0.0, float(condition_response_temperature))
        self.internal_consistency_weight = max(0.0, float(internal_consistency_weight))
        self.internal_consistency_samples = max(1, int(internal_consistency_samples))
        self.internal_consistency_temperature = max(0.0, float(internal_consistency_temperature))
        self.internal_consistency_anchor_weight = max(0.0, float(internal_consistency_anchor_weight))
        self.internal_consistency_r2_weight = max(0.0, float(internal_consistency_r2_weight))
        r2_weights = internal_consistency_r2_weights if internal_consistency_r2_weights is not None else aero_loss_weights
        self.register_buffer(
            "internal_consistency_r2_weights",
            torch.as_tensor(r2_weights if r2_weights is not None else [1.0, 1.0, 1.0], dtype=torch.float32),
            persistent=False,
        )
        self.forward_r2_weight = max(0.0, float(forward_r2_weight))
        forward_gap_weights = forward_r2_weights if forward_r2_weights is not None else aero_loss_weights
        self.register_buffer(
            "forward_r2_weights",
            torch.as_tensor(forward_gap_weights if forward_gap_weights is not None else [1.0, 1.0, 1.0], dtype=torch.float32),
            persistent=False,
        )
        object.__setattr__(self, "_aero_teacher", None)
        self.aero_teacher_weight = 0.0
        self.aero_teacher_temperature = 0.30
        self.aero_teacher_samples = 1
        self.aero_teacher_r2_weight = 0.0
        self.aero_teacher_physical_cd_weight = 0.0
        self.aero_teacher_disagreement_weight = 0.0
        self.register_buffer("aero_teacher_weights", torch.ones(3, dtype=torch.float32), persistent=False)
        self.generated_geometry_weight = max(0.0, float(generated_geometry_weight))
        self.generated_distribution_weight = max(0.0, float(generated_distribution_weight))
        self.generated_geometry_cvar_weight = max(0.0, float(generated_geometry_cvar_weight))
        self.generated_geometry_cvar_quantile = min(max(float(generated_geometry_cvar_quantile), 0.0), 0.99)
        self.generated_geometry_temperature = max(0.0, float(generated_geometry_temperature))
        self.generated_geometry_samples = max(1, int(generated_geometry_samples))
        self.generated_surface_envelope_weight = max(0.0, float(generated_surface_envelope_weight))
        self.generated_distribution_quantile_weight = max(0.0, float(generated_distribution_quantile_weight))
        self.generated_feature_range_weight = max(0.0, float(generated_feature_range_weight))
        self.generated_surface_feature_match_weight = max(0.0, float(generated_surface_feature_match_weight))
        self.dataset_feature_geometry_weight = max(0.0, float(dataset_feature_geometry_weight))
        self.shape_feature_bound_padding = max(0.0, float(shape_feature_bound_padding))
        self.bounded_flow_space = bool(bounded_flow_space)
        self.use_dataset_flow_bounds = bool(use_dataset_flow_bounds)
        self.fix_parsec_te_labels = bool(fix_parsec_te_labels)
        self.latent_prior_clip = max(0.0, float(latent_prior_clip))
        self.joint_source_latent_mode = str(joint_source_latent_mode or "random").strip().lower()
        if self.joint_source_latent_mode not in {"random", "shape"}:
            raise ValueError("joint_source_latent_mode must be 'random' or 'shape'")
        self.latent_compact_weight = max(0.0, float(latent_compact_weight))
        self.latent_mmd_weight = max(0.0, float(latent_mmd_weight))
        self.shape_direct_weight = max(0.0, float(shape_direct_weight))
        self.shape_direct_mse_weight = max(0.0, float(shape_direct_mse_weight))
        self.shape_direct_geometry_weight = max(0.0, float(shape_direct_geometry_weight))
        self.shape_direct_coord_weight = 0.0
        self.shape_direct_keypoint_weight = 0.0
        self.shape_generation_blend = 0.0
        self.coord_direct_weight = 0.0
        self.coord_direct_keypoint_weight = 0.0
        self.coord_direct_geometry_weight = 0.0
        _ = (
            shape_direct_coord_weight,
            shape_direct_keypoint_weight,
            coord_direct_weight,
            coord_direct_keypoint_weight,
            coord_direct_geometry_weight,
        )
        if shape_raw_mean is None:
            shape_raw_mean_tensor = torch.zeros(shape_dim, dtype=torch.float32)
        else:
            shape_raw_mean_tensor = torch.as_tensor(list(shape_raw_mean), dtype=torch.float32)
        if shape_raw_std is None:
            shape_raw_std_tensor = torch.ones(shape_dim, dtype=torch.float32)
        else:
            shape_raw_std_tensor = torch.as_tensor(list(shape_raw_std), dtype=torch.float32).clamp_min(1e-8)
        if shape_raw_mean_tensor.numel() != shape_dim or shape_raw_std_tensor.numel() != shape_dim:
            raise ValueError("shape_raw_mean and shape_raw_std must match shape_dim")
        self.register_buffer("shape_raw_mean", shape_raw_mean_tensor, persistent=False)
        self.register_buffer("shape_raw_std", shape_raw_std_tensor, persistent=False)
        if generated_distribution_feature_weights is None:
            feature_weights = torch.ones(shape_dim, dtype=torch.float32)
        else:
            feature_weights = torch.as_tensor(list(generated_distribution_feature_weights), dtype=torch.float32)
            if feature_weights.numel() != shape_dim:
                raise ValueError("generated_distribution_feature_weights must match shape_dim")
            feature_weights = feature_weights.clamp_min(1e-6)
        feature_weights = feature_weights / feature_weights.mean().clamp_min(1e-8)
        self.register_buffer("generated_distribution_feature_weights", feature_weights, persistent=False)
        if shape_feature_lower is None:
            lower_tensor = torch.full((shape_dim,), -float("inf"), dtype=torch.float32)
        else:
            lower_tensor = torch.as_tensor(list(shape_feature_lower), dtype=torch.float32)
        if shape_feature_upper is None:
            upper_tensor = torch.full((shape_dim,), float("inf"), dtype=torch.float32)
        else:
            upper_tensor = torch.as_tensor(list(shape_feature_upper), dtype=torch.float32)
        if lower_tensor.numel() != shape_dim or upper_tensor.numel() != shape_dim:
            raise ValueError("shape_feature_lower and shape_feature_upper must match shape_dim")
        self.register_buffer("shape_feature_lower", lower_tensor, persistent=False)
        self.register_buffer("shape_feature_upper", upper_tensor, persistent=False)
        finite_feature_bounds = bool(torch.isfinite(lower_tensor).all() and torch.isfinite(upper_tensor).all())
        if finite_feature_bounds:
            span = (upper_tensor - lower_tensor).clamp_min(1e-8)
            padded_lower = lower_tensor - self.shape_feature_bound_padding * span
            padded_upper = upper_tensor + self.shape_feature_bound_padding * span
            data_raw_lower = padded_lower * shape_raw_std_tensor + shape_raw_mean_tensor
            data_raw_upper = padded_upper * shape_raw_std_tensor + shape_raw_mean_tensor
        else:
            data_raw_lower = None
            data_raw_upper = None
        if shape_dim == 11:
            if data_raw_lower is not None and data_raw_upper is not None:
                parsec_lower = data_raw_lower.to(dtype=torch.float32)
                parsec_upper = data_raw_upper.to(dtype=torch.float32)
            else:
                parsec_lower = torch.tensor(
                    [3.0e-4, 0.12, 0.020, -4.5, 0.005, -0.20, -4.5, -1.0e-4, -1.0e-4, -1.25, -0.85],
                    dtype=torch.float32,
                )
                parsec_upper = torch.tensor(
                    [0.13, 0.65, 0.26, -0.04, 1.00, 0.012, 40.0, 1.0e-4, 1.0e-4, 0.18, 1.20],
                    dtype=torch.float32,
                )
        else:
            parsec_lower = torch.full((shape_dim,), -10.0, dtype=torch.float32)
            parsec_upper = torch.full((shape_dim,), 10.0, dtype=torch.float32)
        self.register_buffer("shape_raw_lower", parsec_lower, persistent=False)
        self.register_buffer("shape_raw_upper", parsec_upper, persistent=False)
        if shape_dim == 11:
            if self.use_dataset_flow_bounds and data_raw_lower is not None and data_raw_upper is not None:
                flow_lower = data_raw_lower.to(dtype=torch.float32)
                flow_upper = data_raw_upper.to(dtype=torch.float32)
            else:
                flow_lower = torch.tensor(
                    [0.0010, 0.08, 0.015, -6.0, 0.08, -0.18, -6.0, -0.030, -0.006, -0.45, -0.45],
                    dtype=torch.float32,
                )
                flow_upper = torch.tensor(
                    [0.0450, 0.75, 0.18, -0.02, 0.75, -0.002, 42.0, 0.030, 0.006, 0.45, 0.45],
                    dtype=torch.float32,
                )
        else:
            flow_lower = parsec_lower
            flow_upper = parsec_upper
        self.register_buffer("flow_raw_lower", flow_lower, persistent=False)
        self.register_buffer("flow_raw_upper", flow_upper, persistent=False)
        x_grid = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, 101)))
        self.register_buffer("parsec_x_grid", x_grid, persistent=False)
        if self.generator_type == "flow_matching" and self.swap_cycle_weight > 0:
            raise ValueError("swap_cycle_weight is not supported with generator_type='flow_matching'")
        if aero_loss_weights is None:
            weights = torch.ones(3, dtype=torch.float32)
        else:
            if len(aero_loss_weights) != 3:
                raise ValueError("aero_loss_weights must contain exactly [CL, CD, CM] weights")
            weights = torch.tensor(list(aero_loss_weights), dtype=torch.float32)
            if torch.any(weights <= 0):
                raise ValueError("aero_loss_weights must be positive")
            weights = weights / weights.mean().clamp_min(1e-8)
        self.register_buffer("aero_loss_weights", weights, persistent=False)

    def aero_regression_loss(self, pred: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        raw = F.smooth_l1_loss(pred, target, reduction="none")
        if self.forward_mse_weight > 0:
            raw = raw + self.forward_mse_weight * F.mse_loss(pred, target, reduction="none")
        if self.physical_cd_weight > 0:
            logcd_mean = self.aero_logcd_mean.to(device=pred.device, dtype=pred.dtype)
            logcd_std = self.aero_logcd_std.to(device=pred.device, dtype=pred.dtype)
            pred_cd = torch.exp(pred[:, 1:2] * logcd_std + logcd_mean)
            target_cd = torch.exp(target[:, 1:2] * logcd_std + logcd_mean)
            cd_raw = F.smooth_l1_loss(pred_cd, target_cd, reduction="none")
            raw[:, 1:2] = raw[:, 1:2] + self.physical_cd_weight * cd_raw
        weights = self.aero_loss_weights.to(device=raw.device, dtype=raw.dtype)
        per_sample = (raw * weights).mean(dim=-1)
        if reduction == "none":
            return per_sample
        if reduction != "mean":
            raise ValueError(f"unsupported reduction: {reduction}")
        return per_sample.mean()

    def predict_aero(self, shape: torch.Tensor, aero_context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.generator_type == "joint_flow_diffusion":
            steps = self.flow_matching_steps_train if self.training else self.flow_matching_steps_eval
            flow_shape = self.shape_to_flow_space(shape)
            pred, latent = self.flow.encode(flow_shape, self.encode_flow_condition(aero_context), steps=steps, solver=self.flow_matching_solver)
            pred = self.joint_forward_flow_weight * pred
            latent_penalty = 0.001 * latent.pow(2).mean()
            if self.joint_forward_residual_weight > 0:
                if self.forward_predictor is None:
                    raise RuntimeError("joint residual prediction was requested, but no residual predictor is instantiated")
                residual, residual_penalty = self.forward_predictor(shape, aero_context)
                pred = pred + self.joint_forward_residual_weight * residual
                latent_penalty = latent_penalty + residual_penalty + 0.001 * residual.pow(2).mean()
            return pred, latent_penalty
        if self.generator_type == "joint_realnvp":
            flow_shape = self.shape_to_flow_space(shape)
            source, _ = self.flow.forward(flow_shape, self.encode_flow_condition(aero_context))
            latent = source[:, 3:]
            pred = self.joint_forward_flow_weight * source[:, :3]
            penalty = 0.001 * latent.pow(2).mean()
            if self.joint_forward_residual_weight > 0:
                if self.forward_predictor is None:
                    raise RuntimeError("joint residual prediction was requested, but no residual predictor is instantiated")
                residual, residual_penalty = self.forward_predictor(shape, aero_context)
                pred = pred + self.joint_forward_residual_weight * residual
                penalty = penalty + residual_penalty + 0.001 * residual.pow(2).mean()
            return pred, penalty
        if self.forward_predictor is None:
            raise RuntimeError("non-joint aerodynamic prediction requires a forward predictor")
        return self.forward_predictor(shape, aero_context)

    def _decode_shape_raw(self, shape: torch.Tensor) -> torch.Tensor:
        mean = self.shape_raw_mean.to(device=shape.device, dtype=shape.dtype)
        std = self.shape_raw_std.to(device=shape.device, dtype=shape.dtype)
        return shape * std + mean

    def shape_to_flow_space(self, shape: torch.Tensor) -> torch.Tensor:
        if not self.bounded_flow_space or self.shape_dim != 11:
            return shape
        raw = self._decode_shape_raw(shape)
        lo = self.flow_raw_lower.to(device=shape.device, dtype=shape.dtype)
        hi = self.flow_raw_upper.to(device=shape.device, dtype=shape.dtype)
        unit = ((raw - lo) / (hi - lo).clamp_min(1e-8)).clamp(1e-5, 1.0 - 1e-5)
        return torch.logit(unit) / 3.0

    def flow_space_to_shape(self, flow_shape: torch.Tensor) -> torch.Tensor:
        if not self.bounded_flow_space or self.shape_dim != 11:
            return flow_shape
        lo = self.flow_raw_lower.to(device=flow_shape.device, dtype=flow_shape.dtype)
        hi = self.flow_raw_upper.to(device=flow_shape.device, dtype=flow_shape.dtype)
        mean = self.shape_raw_mean.to(device=flow_shape.device, dtype=flow_shape.dtype)
        std = self.shape_raw_std.to(device=flow_shape.device, dtype=flow_shape.dtype)
        raw = lo + (hi - lo).clamp_min(1e-8) * torch.sigmoid(3.0 * flow_shape)
        if self.fix_parsec_te_labels and self.shape_dim == 11:
            raw = raw.clone()
            raw[:, 7:9] = 0.0
        return (raw - mean) / std.clamp_min(1e-8)

    def _parsec_surfaces_torch(self, parsec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parsec = torch.nan_to_num(parsec.float(), nan=0.0, posinf=1.0, neginf=-1.0)
        x_grid = self.parsec_x_grid.to(device=parsec.device, dtype=parsec.dtype)
        x_eval = x_grid.clamp(1e-4, 1.0)
        rle, xup, yup, zxxup, xlo, ylo, zxxlo, yte, dyte, alpha_te, beta_te = parsec[:, :11].unbind(dim=-1)
        xup = xup.clamp(1e-4, 0.999)
        xlo = xlo.clamp(1e-4, 0.999)
        rle = rle.clamp_min(1e-8)
        yup = yup.clamp(-0.25, 0.25)
        ylo = ylo.clamp(-0.25, 0.25)
        zxxup = zxxup.clamp(-8.0, 8.0)
        zxxlo = zxxlo.clamp(-8.0, 8.0)
        yte = yte.clamp(-0.08, 0.08)
        dyte = dyte.clamp(-0.03, 0.03)
        # AFBench/AirfoilRAG labels store upper and lower trailing-edge angles
        # directly; they are not the classical mean angle and included wedge.
        upper_slope = torch.tan(alpha_te.clamp(-1.2, 1.2))
        lower_slope = torch.tan(beta_te.clamp(-1.2, 1.2))
        upper_te_y = yte + 0.5 * dyte
        lower_te_y = yte - 0.5 * dyte

        def coeffs(xc, yc, zxx, te_y, te_slope, sign: float) -> torch.Tensor:
            a1 = sign * torch.sqrt(2.0 * rle)
            powers = torch.tensor([1.5, 2.5, 3.5, 4.5, 5.5], device=parsec.device, dtype=parsec.dtype)
            rows = torch.stack(
                [
                    xc[:, None].pow(powers),
                    powers[None, :] * xc[:, None].pow(powers[None, :] - 1.0),
                    powers[None, :] * (powers[None, :] - 1.0) * xc[:, None].pow(powers[None, :] - 2.0),
                    torch.ones(parsec.shape[0], 5, device=parsec.device, dtype=parsec.dtype),
                    powers.expand(parsec.shape[0], -1),
                ],
                dim=1,
            )
            rhs = torch.stack(
                [
                    yc - a1 * torch.sqrt(xc),
                    -0.5 * a1 / torch.sqrt(xc),
                    zxx + 0.25 * a1 / xc.pow(1.5),
                    te_y - a1,
                    te_slope - 0.5 * a1,
                ],
                dim=-1,
            )
            sol = torch.linalg.solve(rows, rhs.unsqueeze(-1)).squeeze(-1)
            return torch.cat([a1[:, None], sol], dim=-1)

        coeff_up = coeffs(xup, yup, zxxup, upper_te_y, upper_slope, 1.0)
        coeff_lo = coeffs(xlo, ylo, zxxlo, lower_te_y, lower_slope, -1.0)
        exponents = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], device=parsec.device, dtype=parsec.dtype)
        basis = x_eval[:, None].pow(exponents[None, :])
        upper = basis @ coeff_up.transpose(0, 1)
        lower = basis @ coeff_lo.transpose(0, 1)
        upper = torch.nan_to_num(upper.transpose(0, 1), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-0.5, 0.5)
        lower = torch.nan_to_num(lower.transpose(0, 1), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-0.5, 0.5)
        return x_grid, upper, lower

    def _parsec_geometry_loss_per_sample(self, shape: torch.Tensor) -> torch.Tensor:
        if self.shape_dim != 11:
            return shape.new_zeros(shape.shape[0])
        raw = torch.nan_to_num(self._decode_shape_raw(shape), nan=0.0, posinf=1.0, neginf=-1.0)
        x_grid, upper, lower = self._parsec_surfaces_torch(raw)
        thickness = upper - lower
        max_t = thickness.amax(dim=1).clamp_min(1e-6)
        te_t = thickness[:, -1].abs()
        y_span = torch.maximum(upper.amax(dim=1), lower.amax(dim=1)) - torch.minimum(upper.amin(dim=1), lower.amin(dim=1))
        tail = thickness[:, x_grid >= 0.70]
        aft = thickness[:, x_grid >= 0.45]
        aft70 = thickness[:, x_grid >= 0.70]
        d2_up = upper[:, 2:] - 2.0 * upper[:, 1:-1] + upper[:, :-2]
        d2_lo = lower[:, 2:] - 2.0 * lower[:, 1:-1] + lower[:, :-2]
        dx = (x_grid[1] - x_grid[0]).clamp_min(1e-6)
        curvature_proxy = ((d2_up.square().mean(dim=1) + d2_lo.square().mean(dim=1)) / (dx * dx)).clamp_max(100.0)
        aft_increase = torch.relu(aft[:, 1:] - aft[:, :-1]).mean(dim=1)
        aft70_increase_sum = torch.relu(aft70[:, 1:] - aft70[:, :-1]).sum(dim=1)
        interior_thickness = thickness[:, 2:-2]
        loss = (
            35.0 * torch.relu(0.0025 - interior_thickness).square().mean(dim=1)
            + 250.0 * torch.relu(0.0008 - interior_thickness).amax(dim=1).square()
            + 20.0 * torch.relu(-interior_thickness).amax(dim=1).square()
            + 30.0 * torch.relu(te_t - 0.003).square()
            + 4.0 * torch.relu(y_span - 0.30).square()
            + 4.0 * torch.relu(0.045 - max_t).square()
            + 4.0 * torch.relu(max_t - 0.22).square()
            + 8.0 * torch.relu(tail.mean(dim=1) / max_t - 0.45).square()
            + 8.0 * torch.relu(aft_increase - 0.002).square()
            + 80.0 * torch.relu(aft70_increase_sum - 0.006).square()
            + 0.002 * curvature_proxy
        )
        param = raw[:, :11]
        rle, xup, yup, zxxup, xlo, ylo, zxxlo, yte_raw, dyte_raw, alpha_raw, beta_raw = param.unbind(dim=-1)
        range_loss = (
            10.0 * torch.relu(0.002 - rle).square()
            + 4.0 * torch.relu(rle - 0.040).square()
            + 4.0 * torch.relu(0.08 - xup).square()
            + 4.0 * torch.relu(xup - 0.75).square()
            + 4.0 * torch.relu(0.08 - xlo).square()
            + 4.0 * torch.relu(xlo - 0.75).square()
            + 8.0 * torch.relu(0.015 - yup).square()
            + 8.0 * torch.relu(yup - 0.16).square()
            + 8.0 * torch.relu(ylo + 0.16).square()
            + 8.0 * torch.relu(-0.002 - ylo).square()
            + 0.05 * torch.relu(-6.0 - zxxup).square()
            + 0.05 * torch.relu(zxxup + 0.02).square()
            + 0.08 * torch.relu(-6.0 - zxxlo).square()
            + 0.08 * torch.relu(zxxlo - 42.0).square()
            + 500.0 * torch.relu(dyte_raw.abs() - 0.006).square()
            + 30.0 * torch.relu(yte_raw.abs() - 0.030).square()
            + 2.0 * torch.relu(alpha_raw.abs() - 0.45).square()
            + 2.0 * torch.relu(beta_raw.abs() - 0.45).square()
        )
        param_loss = (
            torch.relu(0.002 - param[:, 0]).square()
            + torch.relu(param[:, 0] - 0.035).square()
            + torch.relu(0.08 - param[:, 1]).square()
            + torch.relu(param[:, 1] - 0.75).square()
            + torch.relu(0.08 - param[:, 4]).square()
            + torch.relu(param[:, 4] - 0.75).square()
            + torch.relu(0.015 - param[:, 2]).square()
            + torch.relu(param[:, 2] - 0.16).square()
            + torch.relu(param[:, 5] + 0.16).square()
            + torch.relu(-0.002 - param[:, 5]).square()
            + torch.relu(param[:, 8].abs() - 0.004).square()
            + torch.relu(param[:, 7].abs() - 0.025).square()
            + torch.relu(param[:, 9].abs() - 0.35).square()
            + torch.relu(param[:, 10].abs() - 0.35).square()
        )
        dataset_param_loss = shape.new_tensor(0.0)
        lower = self.shape_feature_lower.to(device=shape.device, dtype=shape.dtype)
        upper = self.shape_feature_upper.to(device=shape.device, dtype=shape.dtype)
        use_dataset_param_bounds = bool(self.dataset_feature_geometry_weight > 0 and torch.isfinite(lower).all() and torch.isfinite(upper).all())
        if use_dataset_param_bounds:
            range_loss = shape.new_zeros(shape.shape[0])
            param_loss = shape.new_zeros(shape.shape[0])
            if self.dataset_feature_geometry_weight > 0:
                weights = self.generated_distribution_feature_weights.to(device=shape.device, dtype=shape.dtype)
                dataset_range = (
                    torch.relu(lower[None, :] - shape).square()
                    + torch.relu(shape - upper[None, :]).square()
                ).clamp_max(25.0)
                dataset_param_loss = self.dataset_feature_geometry_weight * (dataset_range * weights[None, :]).mean(dim=1)
        surface_term = torch.nan_to_num(loss, nan=10.0, posinf=10.0, neginf=10.0).clamp_max(10.0)
        param_term = torch.nan_to_num(param_loss + range_loss + dataset_param_loss, nan=50.0, posinf=50.0, neginf=50.0).clamp_max(50.0)
        return (surface_term + param_term).to(dtype=shape.dtype)

    def parsec_geometry_loss(self, shape: torch.Tensor) -> torch.Tensor:
        return self._parsec_geometry_loss_per_sample(shape).mean()

    def _parsec_surface_envelope_loss_per_sample(self, shape: torch.Tensor) -> torch.Tensor:
        if self.shape_dim != 11:
            return shape.new_zeros(shape.shape[0])
        raw = torch.nan_to_num(self._decode_shape_raw(shape), nan=0.0, posinf=1.0, neginf=-1.0)
        x_grid, upper, lower = self._parsec_surfaces_torch(raw)
        thickness = upper - lower
        camber = 0.5 * (upper + lower)
        max_t = thickness.amax(dim=1).clamp_min(1e-6)
        weights = torch.softmax(18.0 * thickness / max_t[:, None], dim=1)
        x_tmax = (weights * x_grid[None, :]).sum(dim=1)
        lead = thickness[:, x_grid <= 0.25]
        mid = thickness[:, (x_grid >= 0.20) & (x_grid <= 0.65)]
        aft = thickness[:, x_grid >= 0.45]
        d2_camber = camber[:, 2:] - 2.0 * camber[:, 1:-1] + camber[:, :-2]
        d2_thickness = thickness[:, 2:] - 2.0 * thickness[:, 1:-1] + thickness[:, :-2]
        lead_drop = torch.relu(lead[:, :-1] - lead[:, 1:] - 0.0015).mean(dim=1)
        aft_growth = torch.relu(aft[:, 1:] - aft[:, :-1] - 0.0010).mean(dim=1)
        mid_thin = torch.relu(0.018 - mid).square().mean(dim=1)
        loss = (
            10.0 * torch.relu(0.16 - x_tmax).square()
            + 10.0 * torch.relu(x_tmax - 0.58).square()
            + 18.0 * lead_drop.square()
            + 18.0 * aft_growth.square()
            + 20.0 * mid_thin
            + 6.0 * torch.relu(-0.006 - upper).square().mean(dim=1)
            + 6.0 * torch.relu(lower - 0.006).square().mean(dim=1)
            + 8.0 * torch.relu(camber.abs().amax(dim=1) - 0.12).square()
            + 0.0015 * d2_camber.square().mean(dim=1)
            + 0.0010 * d2_thickness.square().mean(dim=1)
        )
        return torch.nan_to_num(loss, nan=10.0, posinf=10.0, neginf=10.0).clamp_max(10.0).to(dtype=shape.dtype)

    def _parsec_surface_feature_vector(self, shape: torch.Tensor) -> torch.Tensor:
        if self.shape_dim != 11:
            return shape
        raw = torch.nan_to_num(self._decode_shape_raw(shape), nan=0.0, posinf=1.0, neginf=-1.0)
        x_grid, upper, lower = self._parsec_surfaces_torch(raw)
        thickness = upper - lower
        camber = 0.5 * (upper + lower)
        max_t = thickness.amax(dim=1).clamp_min(1e-6)
        t_weights = torch.softmax(18.0 * thickness / max_t[:, None], dim=1)
        x_tmax = (t_weights * x_grid[None, :]).sum(dim=1)
        camber_weights = torch.softmax(18.0 * camber.abs(), dim=1)
        abs_camber = (camber_weights * camber.abs()).sum(dim=1)
        x_camber = (camber_weights * x_grid[None, :]).sum(dim=1)
        te_t = thickness[:, -1].abs()
        tail = thickness[:, x_grid >= 0.70]
        aft = thickness[:, x_grid >= 0.45]
        tail_ratio = tail.mean(dim=1) / max_t
        aft_growth = torch.relu(aft[:, 1:] - aft[:, :-1]).mean(dim=1)
        d2_up = upper[:, 2:] - 2.0 * upper[:, 1:-1] + upper[:, :-2]
        d2_lo = lower[:, 2:] - 2.0 * lower[:, 1:-1] + lower[:, :-2]
        smoothness = (d2_up.square().mean(dim=1) + d2_lo.square().mean(dim=1)).sqrt()
        rle, xup, yup, zxxup, xlo, ylo, zxxlo, yte, dyte, alpha_te, beta_te = raw[:, :11].unbind(dim=-1)
        return torch.stack(
            [
                rle,
                xup,
                yup,
                zxxup,
                xlo,
                ylo,
                zxxlo,
                yte,
                dyte,
                alpha_te,
                beta_te,
                max_t,
                x_tmax,
                abs_camber,
                x_camber,
                te_t,
                tail_ratio,
                aft_growth,
                smoothness,
            ],
            dim=-1,
        ).to(dtype=shape.dtype)

    def _weighted_feature_moment_loss(self, gen: torch.Tensor, real: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        weights = weights.to(device=gen.device, dtype=gen.dtype)
        weights = weights / weights.mean().clamp_min(1e-8)
        mean_loss = ((gen.mean(dim=0) - real.mean(dim=0)).square().clamp_max(25.0) * weights).mean()
        std_loss = (
            (gen.std(dim=0, unbiased=False) - real.std(dim=0, unbiased=False)).square().clamp_max(25.0) * weights
        ).mean()
        loss = 0.5 * mean_loss + 0.5 * std_loss
        if self.generated_distribution_quantile_weight > 0 and min(gen.shape[0], real.shape[0]) >= 8:
            q = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=gen.device, dtype=gen.dtype)
            gen_q = torch.quantile(gen.float(), q.float(), dim=0).to(dtype=gen.dtype)
            real_q = torch.quantile(real.float(), q.float(), dim=0).to(dtype=gen.dtype)
            q_loss = ((gen_q - real_q).square().clamp_max(25.0) * weights[None, :]).mean()
            loss = loss + self.generated_distribution_quantile_weight * q_loss
        return loss

    def generated_geometry_loss(self, aero: torch.Tensor) -> torch.Tensor:
        if self.generated_geometry_weight <= 0 or self.shape_dim != 11:
            return aero.new_tensor(0.0)
        batch = aero.shape[0]
        n_samples = self.generated_geometry_samples
        aero_rep = aero.repeat_interleave(n_samples, dim=0) if n_samples > 1 else aero
        z = torch.randn(aero_rep.shape[0], self.shape_dim, device=aero.device, dtype=aero.dtype) * self.generated_geometry_temperature
        z = self._clip_joint_latent(z)
        gen_shape = self.inverse_flow(z, aero_rep)
        per_sample = self._parsec_geometry_loss_per_sample(gen_shape)
        if self.generated_surface_envelope_weight > 0:
            per_sample = per_sample + self.generated_surface_envelope_weight * self._parsec_surface_envelope_loss_per_sample(gen_shape)
        loss = per_sample.mean()
        if self.generated_geometry_cvar_weight > 0 and per_sample.numel() > 1:
            k = max(1, int(math.ceil((1.0 - self.generated_geometry_cvar_quantile) * per_sample.numel())))
            loss = loss + self.generated_geometry_cvar_weight * per_sample.topk(k).values.mean()
        return loss

    def generated_distribution_loss(self, shape: torch.Tensor, aero: torch.Tensor) -> torch.Tensor:
        if self.generated_distribution_weight <= 0 or self.shape_dim != 11:
            return shape.new_tensor(0.0)
        batch = shape.shape[0]
        if batch <= 1:
            return shape.new_tensor(0.0)
        n_samples = self.generated_geometry_samples
        aero_rep = aero.repeat_interleave(n_samples, dim=0) if n_samples > 1 else aero
        z = torch.randn(aero_rep.shape[0], self.shape_dim, device=aero.device, dtype=aero.dtype) * self.generated_geometry_temperature
        z = self._clip_joint_latent(z)
        gen_shape = self.inverse_flow(z, aero_rep)
        target = shape.detach()
        gen = torch.nan_to_num(gen_shape.float(), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        real = torch.nan_to_num(target.float(), nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        feature_weights = self.generated_distribution_feature_weights.to(device=gen.device, dtype=gen.dtype)
        mean_loss = ((gen.mean(dim=0) - real.mean(dim=0)).square().clamp_max(25.0) * feature_weights).mean()
        std_loss = (
            (gen.std(dim=0, unbiased=False) - real.std(dim=0, unbiased=False)).square().clamp_max(25.0) * feature_weights
        ).mean()
        if gen.shape[0] > 256:
            pick = torch.linspace(0, gen.shape[0] - 1, 256, device=gen.device).round().long()
            gen_dist = gen.index_select(0, pick)
        else:
            gen_dist = gen
        if real.shape[0] > 256:
            pick = torch.linspace(0, real.shape[0] - 1, 256, device=real.device).round().long()
            real_dist = real.index_select(0, pick)
        else:
            real_dist = real
        dist = torch.nan_to_num(torch.cdist(gen_dist, real_dist, p=2), nan=50.0, posinf=50.0, neginf=50.0)
        chamfer = 0.5 * (dist.min(dim=1).values.square().mean() + dist.min(dim=0).values.square().mean())
        loss = 0.35 * mean_loss + 0.35 * std_loss + 0.30 * chamfer
        if self.generated_distribution_quantile_weight > 0:
            if min(gen.shape[0], real.shape[0]) >= 8:
                q = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], device=gen.device, dtype=gen.dtype)
                gen_q = torch.nan_to_num(torch.quantile(gen.float(), q.float(), dim=0), nan=0.0, posinf=10.0, neginf=-10.0).to(dtype=gen.dtype)
                real_q = torch.nan_to_num(torch.quantile(real.float(), q.float(), dim=0), nan=0.0, posinf=10.0, neginf=-10.0).to(dtype=gen.dtype)
                q_loss = ((gen_q - real_q).square().clamp_max(25.0) * feature_weights[None, :]).mean()
                loss = loss + self.generated_distribution_quantile_weight * q_loss
        if self.generated_feature_range_weight > 0:
            lower = self.shape_feature_lower.to(device=gen.device, dtype=gen.dtype)
            upper = self.shape_feature_upper.to(device=gen.device, dtype=gen.dtype)
            range_loss = (
                torch.relu(lower[None, :] - gen).square()
                + torch.relu(gen - upper[None, :]).square()
            ).clamp_max(25.0)
            loss = loss + self.generated_feature_range_weight * (range_loss * feature_weights[None, :]).mean()
        if self.generated_surface_feature_match_weight > 0:
            gen_surface = torch.nan_to_num(
                self._parsec_surface_feature_vector(gen_shape).float(),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            ).clamp(-10.0, 10.0)
            real_surface = torch.nan_to_num(
                self._parsec_surface_feature_vector(target).float().detach(),
                nan=0.0,
                posinf=10.0,
                neginf=-10.0,
            ).clamp(-10.0, 10.0)
            scale = real_surface.std(dim=0, unbiased=False).clamp_min(1e-3)
            gen_scaled = gen_surface / scale[None, :]
            real_scaled = real_surface / scale[None, :]
            surface_weights = torch.ones(gen_surface.shape[-1], device=gen.device, dtype=gen.dtype)
            surface_weights[:11] = feature_weights
            surface_weights[0] = surface_weights[0] * 6.0
            surface_weights[11:15] = surface_weights[11:15] * 3.0
            surface_weights[15:] = surface_weights[15:] * 2.0
            loss = loss + self.generated_surface_feature_match_weight * self._weighted_feature_moment_loss(
                gen_scaled.to(dtype=gen.dtype),
                real_scaled.to(dtype=gen.dtype),
                surface_weights,
            )
        return loss.to(dtype=shape.dtype)

    def _raw_flow_generated_shape(self, cond: torch.Tensor, temperature: float) -> torch.Tensor:
        if self.generator_type == "joint_realnvp":
            latent_dim = self.shape_dim - 3
            latent = torch.randn(cond.shape[0], latent_dim, device=cond.device, dtype=cond.dtype) * temperature
            source = torch.cat([cond[:, 2:5], latent], dim=-1)
            return self.flow_space_to_shape(self.flow.inverse(source, self.encode_flow_condition(cond)))
        if self.generator_type == "joint_flow_diffusion":
            latent = torch.randn(cond.shape[0], self.flow.latent_dim, device=cond.device, dtype=cond.dtype) * float(temperature)
            if self.latent_prior_clip > 0:
                latent = latent.clamp(-self.latent_prior_clip, self.latent_prior_clip)
            source = self.flow.source_from_aero(cond, latent=latent)
            flow_shape = self.flow.integrate(
                source,
                self.encode_flow_condition(cond),
                steps=self.flow_matching_steps_train if self.training else self.flow_matching_steps_eval,
                reverse=False,
                solver=self.flow_matching_solver,
            )
            return self.flow_space_to_shape(flow_shape)
        z = torch.randn(cond.shape[0], self.shape_dim, device=cond.device, dtype=cond.dtype) * temperature
        return self.inverse_flow(z, cond)

    def _clip_joint_latent(self, z: torch.Tensor) -> torch.Tensor:
        if self.latent_prior_clip <= 0 or self.generator_type != "joint_flow_diffusion":
            return z
        if z.shape[-1] == self.shape_dim:
            z = z.clone()
            z[:, -self.flow.latent_dim :] = z[:, -self.flow.latent_dim :].clamp(
                -self.latent_prior_clip, self.latent_prior_clip
            )
            return z
        if z.shape[-1] == self.flow.latent_dim:
            return z.clamp(-self.latent_prior_clip, self.latent_prior_clip)
        return z

    def _latent_prior_mmd_loss(self, latent: torch.Tensor, max_samples: int = 128) -> torch.Tensor:
        if latent.numel() == 0:
            return latent.new_tensor(0.0)
        if latent.shape[0] > max_samples:
            index = torch.randperm(latent.shape[0], device=latent.device)[:max_samples]
            latent = latent.index_select(0, index)
        prior = torch.randn_like(latent)
        if self.latent_prior_clip > 0:
            prior = prior.clamp(-self.latent_prior_clip, self.latent_prior_clip)
        x = latent.float()
        y = prior.float()
        dim = max(1, x.shape[-1])
        d_xx = torch.cdist(x, x).square() / float(dim)
        d_yy = torch.cdist(y, y).square() / float(dim)
        d_xy = torch.cdist(x, y).square() / float(dim)
        loss = x.new_tensor(0.0)
        for sigma in (0.25, 0.50, 1.0, 2.0):
            denom = 2.0 * sigma * sigma
            loss = loss + torch.exp(-d_xx / denom).mean() + torch.exp(-d_yy / denom).mean() - 2.0 * torch.exp(-d_xy / denom).mean()
        return torch.nan_to_num(loss / 4.0, nan=0.0, posinf=10.0, neginf=0.0).to(dtype=latent.dtype)

    def generate_shape(self, aero: torch.Tensor, temperature: float = 1.0, n: Optional[int] = None) -> torch.Tensor:
        batch = aero.shape[0] if n is None else n
        cond = aero if n is None else aero.expand(batch, -1)
        return self._raw_flow_generated_shape(cond, temperature)

    def encode_flow_condition(self, aero: torch.Tensor) -> torch.Tensor:
        if self.generator_type in {"joint_flow_diffusion", "joint_realnvp"}:
            # Mach and angle of attack condition both integration directions.
            # Target coefficients enter through the source state during generation.
            op_only = torch.zeros_like(aero)
            op_only[:, :2] = aero[:, :2]
            return self.condition_encoder(op_only)
        return self.condition_encoder(aero)

    def inverse_flow(self, z: torch.Tensor, aero: torch.Tensor) -> torch.Tensor:
        """Generate normalized shape coefficients from target performance and latent noise."""
        cond = self.encode_flow_condition(aero)
        if self.generator_type == "joint_realnvp":
            latent_dim = self.shape_dim - 3
            if z.shape[-1] == self.shape_dim:
                latent = z[:, -latent_dim:]
            elif z.shape[-1] == latent_dim:
                latent = z
            else:
                raise ValueError(f"joint_realnvp expects latent dim {latent_dim} or source dim {self.shape_dim}")
            source = torch.cat([aero[:, 2:5], latent], dim=-1)
            return self.flow_space_to_shape(self.flow.inverse(source, cond))
        if self.generator_type == "realnvp":
            return self.flow_space_to_shape(self.flow.inverse(z, cond))
        if self.generator_type == "joint_flow_diffusion":
            if z.shape[-1] == self.flow.shape_dim:
                latent = z[:, -self.flow.latent_dim :]
            elif z.shape[-1] == self.flow.latent_dim:
                latent = z
            else:
                raise ValueError(f"joint_flow_diffusion expects latent dim {self.flow.latent_dim} or source dim {self.flow.shape_dim}")
            if self.latent_prior_clip > 0:
                latent = latent.clamp(-self.latent_prior_clip, self.latent_prior_clip)
            source = self.flow.source_from_aero(aero, latent=latent)
            steps = self.flow_matching_steps_train if self.training else self.flow_matching_steps_eval
            return self.flow_space_to_shape(self.flow.integrate(source, cond, steps=steps, reverse=False, solver=self.flow_matching_solver))
        steps = self.flow_matching_steps_train if self.training else self.flow_matching_steps_eval
        return self.flow_space_to_shape(self.flow.sample(z, cond, steps=steps, solver=self.flow_matching_solver))

    def forward_flow(self, shape: torch.Tensor, aero: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flow_shape = self.shape_to_flow_space(shape)
        if self.generator_type == "joint_flow_diffusion":
            steps = self.flow_matching_steps_train if self.training else self.flow_matching_steps_eval
            pred, latent = self.flow.encode(flow_shape, self.encode_flow_condition(aero), steps=steps, solver=self.flow_matching_solver)
            return torch.cat([pred, latent], dim=-1), shape.new_zeros(shape.shape[0])
        if self.generator_type == "joint_realnvp":
            return self.flow.forward(flow_shape, self.encode_flow_condition(aero))
        if self.generator_type != "realnvp":
            raise NotImplementedError("forward_flow is only defined for RealNVP and joint_flow_diffusion generators")
        return self.flow.forward(flow_shape, self.encode_flow_condition(aero))

    def _joint_source_latent_from_shape(self, flow_shape: torch.Tensor) -> Optional[torch.Tensor]:
        if self.generator_type != "joint_flow_diffusion" or self.joint_source_latent_mode == "random":
            return None
        latent = flow_shape[:, : self.flow.latent_dim]
        if self.latent_prior_clip > 0:
            latent = latent.clamp(-self.latent_prior_clip, self.latent_prior_clip)
        return latent

    def _flow_condition(self, aero: torch.Tensor) -> torch.Tensor:
        if self.training and self.condition_dropout > 0:
            keep = (torch.rand(aero.shape[0], 1, device=aero.device) >= self.condition_dropout).to(aero.dtype)
            return self.encode_flow_condition(aero * keep)
        return self.encode_flow_condition(aero)

    def _tail_weights(self, aero: torch.Tensor) -> torch.Tensor | None:
        if self.tail_risk_weight <= 0:
            return None
        risk = torch.amax(torch.abs(aero[:, :5]), dim=-1)
        tail = torch.sigmoid((risk - self.tail_risk_center) / self.tail_risk_sharpness)
        weights = 1.0 + self.tail_risk_weight * tail
        return weights / weights.mean().clamp_min(1e-6)

    def _tail_cvar_reduce(self, per_condition_loss: torch.Tensor, aero: torch.Tensor) -> torch.Tensor:
        weights = self._tail_weights(aero)
        if weights is not None:
            base = (per_condition_loss * weights).mean()
        else:
            base = per_condition_loss.mean()
        if self.cycle_cvar_weight <= 0 or per_condition_loss.numel() <= 1:
            return base
        tail_count = max(1, int(math.ceil((1.0 - self.cycle_cvar_quantile) * per_condition_loss.numel())))
        cvar = torch.topk(per_condition_loss, k=tail_count, largest=True).values.mean()
        return base + self.cycle_cvar_weight * cvar

    def _cycle_match_loss(
        self,
        aero: torch.Tensor,
        target: torch.Tensor,
        n_samples: int,
        temperature: Optional[float] = None,
    ) -> torch.Tensor:
        sample_temperature = self.cycle_temperature if temperature is None else max(0.0, float(temperature))
        if n_samples <= 1:
            z = torch.randn(aero.shape[0], self.shape_dim, device=aero.device, dtype=aero.dtype) * sample_temperature
            z = self._clip_joint_latent(z)
            gen_shape = self.inverse_flow(z, aero)
            gen_pred, _ = self.predict_aero(gen_shape, aero)
            per_condition = self.aero_regression_loss(gen_pred, target, reduction="none")
            return self._tail_cvar_reduce(per_condition, aero)

        batch = aero.shape[0]
        aero_rep = aero.repeat_interleave(n_samples, dim=0)
        target_rep = target.repeat_interleave(n_samples, dim=0)
        z = torch.randn(batch * n_samples, self.shape_dim, device=aero.device, dtype=aero.dtype) * sample_temperature
        z = self._clip_joint_latent(z)
        gen_shape = self.inverse_flow(z, aero_rep)
        gen_pred, _ = self.predict_aero(gen_shape, aero_rep)
        per_sample = self.aero_regression_loss(gen_pred, target_rep, reduction="none").view(batch, n_samples)
        beta = self.cycle_softmin_beta
        if beta > 0:
            per_condition = -(torch.logsumexp(-beta * per_sample, dim=1) - math.log(float(n_samples))) / beta
        else:
            per_condition = per_sample.mean(dim=1)
        return self._tail_cvar_reduce(per_condition, aero)

    def _central_cycle_match_loss(self, aero: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.generator_type == "joint_flow_diffusion":
            latent_dim = self.flow.latent_dim
        elif self.generator_type == "joint_realnvp":
            latent_dim = self.shape_dim - 3
        else:
            latent_dim = self.shape_dim
        z = torch.zeros(aero.shape[0], latent_dim, device=aero.device, dtype=aero.dtype)
        gen_shape = self.inverse_flow(z, aero)
        gen_pred, _ = self.predict_aero(gen_shape, aero)
        per_condition = self.aero_regression_loss(gen_pred, target, reduction="none")
        loss = self._tail_cvar_reduce(per_condition, aero)
        if self.internal_consistency_r2_weight > 0:
            loss = loss + self.internal_consistency_r2_weight * self._batch_r2_gap_loss(gen_pred, target)
        return loss

    def _batch_r2_gap_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self._weighted_batch_r2_gap_loss(pred, target, self.internal_consistency_r2_weights)

    def _weighted_batch_r2_gap_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight_buffer: torch.Tensor,
    ) -> torch.Tensor:
        if pred.shape[0] <= 1:
            return pred.new_tensor(0.0)
        mse = (pred - target).square().mean(dim=0)
        var = (target - target.mean(dim=0, keepdim=True)).square().mean(dim=0).clamp_min(1e-6)
        gap = mse / var
        weights = weight_buffer.to(device=pred.device, dtype=pred.dtype)
        weights = weights / weights.mean().clamp_min(1e-6)
        return (gap * weights).mean()

    def set_aero_teacher(
        self,
        teacher: nn.Module | Sequence[nn.Module],
        weight: float,
        temperature: float = 0.30,
        samples: int = 1,
        component_weights: Optional[Sequence[float]] = None,
        r2_weight: float = 0.0,
        physical_cd_weight: float = 0.0,
        disagreement_weight: float = 0.0,
    ) -> None:
        teachers = list(teacher) if isinstance(teacher, (list, tuple)) else [teacher]
        if not teachers:
            raise ValueError("at least one aerodynamic teacher is required")
        for item in teachers:
            item.eval()
            for parameter in item.parameters():
                parameter.requires_grad_(False)
        object.__setattr__(self, "_aero_teacher", tuple(teachers))
        self.aero_teacher_weight = max(0.0, float(weight))
        self.aero_teacher_temperature = max(0.0, float(temperature))
        self.aero_teacher_samples = max(1, int(samples))
        self.aero_teacher_r2_weight = max(0.0, float(r2_weight))
        self.aero_teacher_physical_cd_weight = max(0.0, float(physical_cd_weight))
        self.aero_teacher_disagreement_weight = max(0.0, float(disagreement_weight))
        weights = component_weights if component_weights is not None else [1.0, 1.0, 1.0]
        self.aero_teacher_weights.copy_(torch.as_tensor(weights, dtype=self.aero_teacher_weights.dtype))

    def _aero_teacher_consistency_loss(self, aero: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        teachers = getattr(self, "_aero_teacher", None)
        if teachers is None or self.aero_teacher_weight <= 0:
            return target.new_tensor(0.0)
        losses = []
        predictions = []
        for _ in range(self.aero_teacher_samples):
            generated_shape = self.generate_shape(aero, temperature=self.aero_teacher_temperature)
            teacher_input = torch.cat([generated_shape, aero[:, :2]], dim=-1)
            teacher_predictions = torch.stack(
                [item(teacher_input.float()).to(dtype=target.dtype) for item in teachers],
                dim=0,
            )
            prediction = teacher_predictions.mean(dim=0)
            weights = self.aero_teacher_weights.to(device=target.device, dtype=target.dtype)
            weights = weights / weights.mean().clamp_min(1e-6)
            losses.append(((prediction - target).square() * weights[None, :]).mean())
            if self.aero_teacher_physical_cd_weight > 0:
                logcd_mean = self.aero_logcd_mean.to(device=target.device, dtype=target.dtype)
                logcd_std = self.aero_logcd_std.to(device=target.device, dtype=target.dtype)
                predicted_cd = torch.exp(teacher_predictions[..., 1] * logcd_std + logcd_mean)
                target_cd = torch.exp(target[:, 1] * logcd_std + logcd_mean)
                relative_cd = predicted_cd / target_cd[None, :]
                losses[-1] = losses[-1] + self.aero_teacher_physical_cd_weight * F.smooth_l1_loss(
                    relative_cd,
                    torch.ones_like(relative_cd),
                    beta=0.05,
                )
            if self.aero_teacher_disagreement_weight > 0 and len(teachers) > 1:
                disagreement = teacher_predictions.var(dim=0, unbiased=False)
                losses[-1] = losses[-1] + self.aero_teacher_disagreement_weight * (
                    disagreement * weights[None, :]
                ).mean()
            predictions.append(prediction)
        loss = torch.stack(losses).mean()
        if self.aero_teacher_r2_weight > 0:
            mean_prediction = torch.stack(predictions).mean(dim=0)
            loss = loss + self.aero_teacher_r2_weight * self._weighted_batch_r2_gap_loss(
                mean_prediction,
                target,
                self.aero_teacher_weights,
            )
        return loss

    def _condition_swap_cycle_loss(self, shape: torch.Tensor, aero: torch.Tensor) -> torch.Tensor:
        batch = shape.shape[0]
        if batch <= 1:
            return shape.new_tensor(0.0)
        perm = torch.randperm(batch, device=shape.device)
        if bool(torch.all(perm == torch.arange(batch, device=shape.device)).item()):
            perm = torch.roll(perm, shifts=1)
        z, _ = self.forward_flow(shape, aero)
        if self.swap_latent_detach:
            z = z.detach()
        swapped_aero = aero[perm]
        swapped_target = swapped_aero[:, 2:5]
        if self.generator_type in {"joint_flow_diffusion", "joint_realnvp"}:
            swapped_shape = self.inverse_flow(z[:, 3:], swapped_aero)
        else:
            swapped_shape = self.inverse_flow(z, swapped_aero)
        swapped_pred, _ = self.predict_aero(swapped_shape, swapped_aero)
        return self.aero_regression_loss(swapped_pred, swapped_target)

    def _condition_response_loss(self, aero: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.condition_response_delta_std <= 0:
            return aero.new_tensor(0.0)
        delta = torch.randn_like(target) * self.condition_response_delta_std
        perturbed_aero = aero.clone()
        perturbed_aero[:, 2:5] = perturbed_aero[:, 2:5] + delta
        z = torch.randn(aero.shape[0], self.shape_dim, device=aero.device, dtype=aero.dtype) * self.condition_response_temperature
        z = self._clip_joint_latent(z)
        base_shape = self.inverse_flow(z, aero)
        perturbed_shape = self.inverse_flow(z, perturbed_aero)
        base_pred, _ = self.predict_aero(base_shape, aero)
        perturbed_pred, _ = self.predict_aero(perturbed_shape, perturbed_aero)
        per_condition = self.aero_regression_loss(perturbed_pred - base_pred, delta, reduction="none")
        return self._tail_cvar_reduce(per_condition, aero)

    def forward(
        self,
        shape: torch.Tensor,
        aero: torch.Tensor,
        cycle: bool = True,
        coords: Optional[torch.Tensor] = None,
    ) -> ModelOutput:
        target = aero[:, 2:5]
        pred, moe_loss = self.predict_aero(shape, aero)
        forward_per_sample = self.aero_regression_loss(pred, target, reduction="none")
        forward_loss = self._tail_cvar_reduce(forward_per_sample, aero)
        if self.forward_r2_weight > 0:
            forward_loss = forward_loss + self.forward_r2_weight * self._weighted_batch_r2_gap_loss(
                pred,
                target,
                self.forward_r2_weights,
            )
        flow_nll = shape.new_tensor(0.0)
        # The joint flow stores its velocity regression loss in the shared flow_nll field.
        if self.flow_weight != 0:
            flow_shape = self.shape_to_flow_space(shape)
            if self.training and self.shape_noise_std > 0:
                flow_shape = flow_shape + torch.randn_like(flow_shape) * self.shape_noise_std
            flow_cond = self._flow_condition(aero)
            if self.generator_type == "realnvp":
                flow_nll = self._tail_cvar_reduce(self.flow.nll(flow_shape, flow_cond), aero)
            elif self.generator_type == "joint_realnvp":
                source, log_det = self.flow.forward(flow_shape, flow_cond)
                latent = source[:, 3:]
                latent_nll = 0.5 * (latent.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1) - log_det
                flow_nll = self._tail_cvar_reduce(latent_nll, aero)
            elif self.generator_type == "joint_flow_diffusion":
                source_latent = self._joint_source_latent_from_shape(flow_shape)
                flow_nll = self._tail_cvar_reduce(
                    self.flow.flow_matching_loss(flow_shape, aero, flow_cond, source_latent=source_latent),
                    aero,
                )
            else:
                flow_nll = self._tail_cvar_reduce(self.flow.flow_matching_loss(flow_shape, flow_cond), aero)
        cycle_loss = shape.new_tensor(0.0)
        if cycle and self.cycle_weight > 0:
            cycle_loss = self._cycle_match_loss(aero, target, self.cycle_samples)
        anchor_cycle_loss = shape.new_tensor(0.0)
        if cycle and self.anchor_cycle_weight > 0:
            anchor_z = torch.zeros_like(shape)
            anchor_shape = self.inverse_flow(anchor_z, aero)
            anchor_pred, _ = self.predict_aero(anchor_shape, aero)
            anchor_cycle_loss = self.aero_regression_loss(anchor_pred, target)
        swap_cycle_loss = shape.new_tensor(0.0)
        if cycle and self.swap_cycle_weight > 0:
            swap_cycle_loss = self._condition_swap_cycle_loss(shape, aero)
        condition_response_loss = shape.new_tensor(0.0)
        if cycle and self.condition_response_weight > 0:
            condition_response_loss = self._condition_response_loss(aero, target)
        internal_consistency_loss = shape.new_tensor(0.0)
        if cycle and self.internal_consistency_weight > 0:
            internal_consistency_loss = self._cycle_match_loss(
                aero,
                target,
                self.internal_consistency_samples,
                temperature=self.internal_consistency_temperature,
            )
            if self.internal_consistency_anchor_weight > 0:
                internal_consistency_loss = internal_consistency_loss + self.internal_consistency_anchor_weight * self._central_cycle_match_loss(
                    aero,
                    target,
                )
        geometry_loss = shape.new_tensor(0.0)
        if cycle and self.generated_geometry_weight > 0:
            geometry_loss = self.generated_geometry_loss(aero)
        distribution_loss = shape.new_tensor(0.0)
        if cycle and self.generated_distribution_weight > 0:
            distribution_loss = self.generated_distribution_loss(shape, aero)
        latent_compact_loss = shape.new_tensor(0.0)
        latent_mmd_loss = shape.new_tensor(0.0)
        if cycle and (self.latent_compact_weight > 0 or self.latent_mmd_weight > 0) and self.generator_type == "joint_flow_diffusion":
            source_hat, _ = self.forward_flow(shape, aero)
            latent_hat = source_hat[:, 3:]
            if self.latent_compact_weight > 0:
                bound = self.latent_prior_clip if self.latent_prior_clip > 0 else 1.0
                latent_compact_loss = (
                    torch.relu(latent_hat.abs() - bound).square().mean()
                    + 0.01 * latent_hat.square().mean()
                )
            if self.latent_mmd_weight > 0:
                latent_mmd_loss = self._latent_prior_mmd_loss(latent_hat)
        direct_shape_loss = shape.new_tensor(0.0)
        direct_coord_loss = shape.new_tensor(0.0)
        if cycle and self.shape_direct_weight > 0:
            if self.generator_type == "joint_flow_diffusion":
                latent_dim = self.flow.latent_dim
            elif self.generator_type == "joint_realnvp":
                latent_dim = self.shape_dim - 3
            else:
                latent_dim = self.shape_dim
            anchor_z = shape.new_zeros(shape.shape[0], latent_dim)
            anchor_shape = self.inverse_flow(anchor_z, aero)
            weights = self.generated_distribution_feature_weights.to(device=shape.device, dtype=shape.dtype)
            weights = weights / weights.mean().clamp_min(1e-8)
            per_feature = F.smooth_l1_loss(anchor_shape, shape.detach(), reduction="none")
            direct_shape_loss = (per_feature * weights[None, :]).mean()
            if self.shape_direct_mse_weight > 0:
                direct_shape_loss = direct_shape_loss + self.shape_direct_mse_weight * (
                    (anchor_shape - shape.detach()).square().clamp_max(25.0) * weights[None, :]
                ).mean()
            if self.shape_direct_geometry_weight > 0:
                direct_shape_loss = direct_shape_loss + self.shape_direct_geometry_weight * self.parsec_geometry_loss(anchor_shape)
        aero_teacher_loss = shape.new_tensor(0.0)
        if cycle and self.aero_teacher_weight > 0:
            aero_teacher_loss = self._aero_teacher_consistency_loss(aero, target)
        loss = (
            self.forward_loss_weight * forward_loss
            + self.flow_weight * flow_nll
            + self.cycle_weight * cycle_loss
            + self.anchor_cycle_weight * anchor_cycle_loss
            + self.swap_cycle_weight * swap_cycle_loss
            + self.condition_response_weight * condition_response_loss
            + self.internal_consistency_weight * internal_consistency_loss
            + self.generated_geometry_weight * geometry_loss
            + self.generated_distribution_weight * distribution_loss
            + self.shape_direct_weight * direct_shape_loss
            + self.aero_teacher_weight * aero_teacher_loss
            + self.latent_compact_weight * latent_compact_loss
            + self.latent_mmd_weight * latent_mmd_loss
            + self.moe_weight * moe_loss
        )
        return ModelOutput(
            loss,
            forward_loss,
            flow_nll,
            cycle_loss,
            anchor_cycle_loss,
            swap_cycle_loss,
            condition_response_loss,
            internal_consistency_loss,
            geometry_loss,
            distribution_loss + latent_compact_loss + latent_mmd_loss,
            direct_shape_loss,
            direct_coord_loss,
            aero_teacher_loss,
            moe_loss,
            pred,
        )
