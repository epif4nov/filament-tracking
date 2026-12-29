#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Компактная U-Net с временной памятью на bottleneck (Temporal Memory Attention).

Модель обрабатывает клип кадров последовательно. Для каждого кадра:
    encoder → bottleneck-токены → cross-attention к токенам прошлых кадров
            → decoder → маска + центральная линия

Память хранит последние memory_slots кадров (токены отсоединены от графа),
а выход внимания добавляется через гейт с нулевой инициализацией.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Позиционное кодирование и память
# ---------------------------------------------------------------------------

def make_sine_pos_2d(
    height: int, width: int, dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """2D синусоидальное позиционное кодирование формы (1, H*W, dim)."""
    if dim % 4 != 0:
        raise ValueError(f"dim должен быть кратен 4, получено {dim}")
    half = dim // 2
    quarter = half // 2
    freq = torch.arange(quarter, device=device, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (freq / max(1, quarter)))

    ys = torch.arange(height, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    xs = torch.arange(width, device=device, dtype=torch.float32)[:, None] * omega[None, :]

    emb_y = torch.cat([torch.sin(ys), torch.cos(ys)], dim=-1)  # (H, half)
    emb_x = torch.cat([torch.sin(xs), torch.cos(xs)], dim=-1)  # (W, half)

    emb_y = emb_y[:, None, :].expand(height, width, half)
    emb_x = emb_x[None, :, :].expand(height, width, half)
    emb = torch.cat([emb_y, emb_x], dim=-1).reshape(1, height * width, dim)
    return emb.to(dtype=dtype)


class MemoryAttention(nn.Module):
    """Cross-attention текущих bottleneck-токенов к токенам прошлых кадров."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} должен делиться на heads={heads}")
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.proj = nn.Linear(dim, dim)
        self.out_norm = nn.LayerNorm(dim)
        self.gate = nn.Parameter(torch.zeros(1))

        # Важно: нулевая инициализация И gate, И proj одновременно делает
        # градиенты по обоим параметрам тождественно нулевыми
        # (dL/dgate ~ proj = 0, dL/dproj ~ tanh(gate) = 0), и память
        # навсегда остаётся отключённой. Поэтому proj оставляем со
        # стандартной инициализацией, а gate начинаем с нуля: сначала
        # обучение идёт без памяти, но градиент по gate ненулевой и
        # вентиль постепенно открывается.

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor | None,
        need_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if memory is None or memory.size(1) == 0:
            return x, None
        query = self.q_norm(x)
        key_value = self.kv_norm(memory)
        attn_out, weights = self.attn(
            query, key_value, key_value, need_weights=need_weights
        )
        delta = self.proj(attn_out)
        out = self.out_norm(x + torch.tanh(self.gate) * delta)
        return out, weights


class ConvGRUCell(nn.Module):
    """Свёрточная GRU-ячейка: пространственная память на карте признаков.

    В отличие от attention-банка из отдельных кадров, состояние хранит
    карту признаков на сетке /8, поэтому положение и ориентация филаментов
    сохраняются пространственно, а не усредняются по токенам bottleneck.
    """

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv_zr = nn.Conv2d(
            in_channels + hidden_channels, 2 * hidden_channels,
            kernel_size=kernel_size, padding=pad,
        )
        self.conv_n = nn.Conv2d(
            in_channels + hidden_channels, hidden_channels,
            kernel_size=kernel_size, padding=pad,
        )
        # Смещение update-гейта в минус: в начале состояние сохраняется,
        # а не перезаписывается случайными признаками текущего кадра.
        with torch.no_grad():
            self.conv_zr.bias[:hidden_channels].fill_(-1.0)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        zr = self.conv_zr(torch.cat([x, h], dim=1))
        z, r = zr.chunk(2, dim=1)
        z = torch.sigmoid(z)
        r = torch.sigmoid(r)
        n = torch.tanh(self.conv_n(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * n


# ---------------------------------------------------------------------------
# U-Net с памятью
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = math.gcd(8, out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FilamentUNetMemory(nn.Module):
    """U-Net с 5 понижениями разрешения и временной памятью.

    Поддерживаемые режимы памяти:
      * ``attention`` — cross-attention к токенам прошлых кадров на bottleneck;
      * ``gru`` — ConvGRU на карте /8 (пространственная память);
      * ``bigru`` — прямой и обратный ConvGRU на /8;
      * ``none`` — без памяти.

    Дополнительные опции (по умолчанию выключены, старые checkpoint
    загружаются без изменений):
      * ``multiscale_memory`` — дополнительный ConvGRU на /16;
      * ``deep_supervision`` — вспомогательные головы на /2 и /4;
      * ``extra_heads`` — головы orientation (2 канала cos2θ/sin2θ),
        dist (расстояние до центральной линии), boundary, crossing.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        base_channels: int = 32,
        heads: int = 4,
        memory_slots: int = 3,
        dropout: float = 0.0,
        memory_type: str = "attention",
        gru_channels: int = 32,
        multiscale_memory: bool = False,
        deep_supervision: bool = False,
        extra_heads: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        if memory_slots < 0:
            raise ValueError("memory_slots должен быть >= 0")
        if memory_type not in ("attention", "gru", "bigru", "none"):
            raise ValueError(f"Неизвестный memory_type: {memory_type}")
        c = int(base_channels)
        self.base_channels = c
        self.memory_slots = int(memory_slots)
        self.memory_type = memory_type
        self.gru_channels = 0
        self.multiscale_memory = bool(multiscale_memory)
        self.deep_supervision = bool(deep_supervision)
        allowed_heads = ("orientation", "dist", "boundary", "crossing")
        heads_cfg = tuple(extra_heads or ())
        for name in heads_cfg:
            if name not in allowed_heads:
                raise ValueError(f"Неизвестная дополнительная голова: {name}")
        self.extra_heads = heads_cfg
        dim = 8 * c

        self.enc0 = ConvBlock(in_channels, c)
        self.enc1 = ConvBlock(c, 2 * c)
        self.enc2 = ConvBlock(2 * c, 4 * c)
        self.enc3 = ConvBlock(4 * c, 8 * c)
        self.enc4 = ConvBlock(8 * c, 8 * c)
        self.bottleneck = ConvBlock(8 * c, 8 * c)

        self.memory = (
            MemoryAttention(dim, heads=heads, dropout=dropout)
            if self.memory_slots > 0 and memory_type == "attention"
            else None
        )

        # --- ConvGRU-память (gru / bigru) ---
        self.mem_cell: ConvGRUCell | None = None
        self.enc_mem: nn.Conv2d | None = None
        self.mem_fuse: nn.Conv2d | None = None
        self.mem_head: nn.Sequential | None = None
        self.mem_cell_b: ConvGRUCell | None = None
        self.mem_fuse_b: nn.Conv2d | None = None
        # Память на /16 (опционально)
        self.enc_mem16: nn.Conv2d | None = None
        self.mem_cell16: ConvGRUCell | None = None
        self.mem_fuse16: nn.Conv2d | None = None
        self.mem_cell16_b: ConvGRUCell | None = None
        self.mem_fuse16_b: nn.Conv2d | None = None

        self.has_mem_aux = memory_type in ("gru", "bigru")
        if memory_type in ("gru", "bigru"):
            if gru_channels < 1:
                raise ValueError("gru_channels должен быть >= 1")
            self.gru_channels = int(gru_channels)
            self.enc_mem = nn.Conv2d(8 * c, self.gru_channels, kernel_size=1)
            self.mem_cell = ConvGRUCell(self.gru_channels, self.gru_channels)
            # Нулевая инициализация вклада памяти: модель стартует как
            # покадровая, но градиент по памяти ненулевой и она постепенно
            # подключается (в отличие от нулевых gate и proj одновременно).
            self.mem_fuse = nn.Conv2d(self.gru_channels, 4 * c, kernel_size=1)
            nn.init.zeros_(self.mem_fuse.weight)
            nn.init.zeros_(self.mem_fuse.bias)
            # Вспомогательная голова: из состояния памяти до обновления
            # текущим кадром предсказывает маску/центр предыдущего кадра (/8).
            self.mem_head = nn.Sequential(
                nn.Conv2d(self.gru_channels, self.gru_channels, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(self.gru_channels, out_channels, kernel_size=1),
            )
            if memory_type == "bigru":
                self.mem_cell_b = ConvGRUCell(self.gru_channels, self.gru_channels)
                self.mem_fuse_b = nn.Conv2d(self.gru_channels, 4 * c, kernel_size=1)
                nn.init.zeros_(self.mem_fuse_b.weight)
                nn.init.zeros_(self.mem_fuse_b.bias)
            if self.multiscale_memory:
                self.enc_mem16 = nn.Conv2d(8 * c, self.gru_channels, kernel_size=1)
                self.mem_cell16 = ConvGRUCell(self.gru_channels, self.gru_channels)
                self.mem_fuse16 = nn.Conv2d(self.gru_channels, 8 * c, kernel_size=1)
                nn.init.zeros_(self.mem_fuse16.weight)
                nn.init.zeros_(self.mem_fuse16.bias)
                if memory_type == "bigru":
                    self.mem_cell16_b = ConvGRUCell(self.gru_channels, self.gru_channels)
                    self.mem_fuse16_b = nn.Conv2d(self.gru_channels, 8 * c, kernel_size=1)
                    nn.init.zeros_(self.mem_fuse16_b.weight)
                    nn.init.zeros_(self.mem_fuse16_b.bias)

        self.dec4 = ConvBlock(8 * c + 8 * c, 8 * c)
        self.dec3 = ConvBlock(8 * c + 8 * c, 4 * c)
        self.dec2 = ConvBlock(4 * c + 4 * c, 2 * c)
        self.dec1 = ConvBlock(2 * c + 2 * c, c)
        self.dec0 = ConvBlock(c + c, c)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(2)

        # --- дополнительные головы (опционально) ---
        self.ds_head2: nn.Conv2d | None = None
        self.ds_head1: nn.Conv2d | None = None
        if self.deep_supervision:
            self.ds_head2 = nn.Conv2d(2 * c, out_channels, kernel_size=1)
            self.ds_head1 = nn.Conv2d(c, out_channels, kernel_size=1)

        head_out = {
            "orientation": 2,
            "dist": 1,
            "boundary": 1,
            "crossing": 1,
        }
        self.extra_head_modules = nn.ModuleDict()
        if self.extra_heads:
            for name in self.extra_heads:
                self.extra_head_modules[name] = nn.Sequential(
                    nn.Conv2d(c, c // 2, kernel_size=3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(c // 2, head_out[name], kernel_size=1),
                )
        self.has_aux_outputs = bool(self.extra_heads or self.deep_supervision)

    def _up(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def _encode(self, x: torch.Tensor):
        h0 = self.enc0(x)
        h1 = self.enc1(self.pool(h0))
        h2 = self.enc2(self.pool(h1))
        h3 = self.enc3(self.pool(h2))
        h4 = self.enc4(self.pool(h3))
        b = self.bottleneck(self.pool(h4))
        return (h0, h1, h2, h3, h4), b

    def _decode(
        self,
        b: torch.Tensor,
        skips,
        mem_feat: torch.Tensor | None = None,
        mem_feat16: torch.Tensor | None = None,
        return_features: bool = False,
    ):
        h0, h1, h2, h3, h4 = skips
        d4 = self.dec4(torch.cat([self._up(b), h4], dim=1))
        if mem_feat16 is not None:
            d4 = d4 + mem_feat16  # память на /16
        d3 = self.dec3(torch.cat([self._up(d4), h3], dim=1))
        if mem_feat is not None:
            d3 = d3 + mem_feat  # память на /8: положение и форма филаментов
        d2 = self.dec2(torch.cat([self._up(d3), h2], dim=1))
        d1 = self.dec1(torch.cat([self._up(d2), h1], dim=1))
        d0 = self.dec0(torch.cat([self._up(d1), h0], dim=1))
        logits = self.head(d0)
        if return_features:
            return logits, (d0, d1, d2)
        return logits

    def _extra_outputs(self, features) -> dict[str, torch.Tensor]:
        d0, d1, d2 = features
        out: dict[str, torch.Tensor] = {}
        if self.deep_supervision and self.ds_head1 is not None and self.ds_head2 is not None:
            out["deep"] = [self.ds_head1(d1), self.ds_head2(d2)]
        for name, module in self.extra_head_modules.items():
            out[name] = module(d0)
        return out

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        return_aux: bool = False,
    ):
        """x: (B, T, 1, H, W) или (B, 1, H, W). Возвращает logits (B, T, 2, H, W).

        Для memory_type="gru"/"bigru" при ``return_aux=True``:
          * если включены extra_heads/deep_supervision — возвращает
            ``(logits, aux_dict)``, где aux_dict содержит ``mem_aux`` и
            дополнительные карты (``orientation``, ``dist``, ...);
          * иначе — ``(logits, mem_aux)`` как в старых версиях.
        """
        if x.dim() == 4:
            x = x.unsqueeze(1)
        if x.dim() != 5:
            raise ValueError(f"Ожидается 4D/5D тензор, получено {tuple(x.shape)}")
        batch, steps, _, height, width = x.shape
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError("Высота и ширина должны быть кратны 32")

        need_features = bool(self.has_aux_outputs)
        aux_extra: list[dict[str, torch.Tensor]] = []

        if self.memory_type == "bigru" and self.mem_cell is not None and self.enc_mem is not None:
            # Сначала кодируем весь клип, затем два прохода ConvGRU
            # (вперёд и назад) и декодирование с суммарной памятью.
            encoded = [self._encode(x[:, t]) for t in range(steps)]
            x_mem = [self.enc_mem(sk[3]) for sk, _ in encoded]
            x_mem16 = (
                [self.enc_mem16(sk[4]) for sk, _ in encoded]
                if self.enc_mem16 is not None else None
            )
            state_f: list[torch.Tensor] = []
            state_b: list[torch.Tensor] = []
            aux_prev: list[torch.Tensor] = []

            st = torch.zeros_like(x_mem[0])
            for t in range(steps):
                if t > 0 and self.mem_head is not None:
                    aux_prev.append(self.mem_head(st))
                st = self.mem_cell(x_mem[t], st)
                state_f.append(st)
            st = torch.zeros_like(x_mem[0])
            for t in range(steps - 1, -1, -1):
                st = self.mem_cell_b(x_mem[t], st)
                state_b.append(st)
            state_b = list(reversed(state_b))

            sf16: list[torch.Tensor] = []
            sb16: list[torch.Tensor] = []
            if x_mem16 is not None and self.mem_cell16 is not None:
                st = torch.zeros_like(x_mem16[0])
                for t in range(steps):
                    st = self.mem_cell16(x_mem16[t], st)
                    sf16.append(st)
                if self.mem_cell16_b is not None:
                    st = torch.zeros_like(x_mem16[0])
                    for t in range(steps - 1, -1, -1):
                        st = self.mem_cell16_b(x_mem16[t], st)
                        sb16.append(st)
                    sb16 = list(reversed(sb16))

            outputs: list[torch.Tensor] = []
            for t in range(steps):
                skips, b = encoded[t]
                mem_feat = self.mem_fuse(state_f[t]) + self.mem_fuse_b(state_b[t])
                mem16 = None
                if sf16:
                    mem16 = self.mem_fuse16(sf16[t])
                    if sb16 and self.mem_fuse16_b is not None:
                        mem16 = mem16 + self.mem_fuse16_b(sb16[t])
                if need_features:
                    logits_t, feat = self._decode(
                        b, skips, mem_feat=mem_feat, mem_feat16=mem16,
                        return_features=True,
                    )
                    aux_extra.append(self._extra_outputs(feat))
                else:
                    logits_t = self._decode(b, skips, mem_feat=mem_feat, mem_feat16=mem16)
                outputs.append(logits_t)
            logits = torch.stack(outputs, dim=1)
            if return_aux:
                aux: dict[str, object] = {
                    "mem_aux": torch.stack(aux_prev, dim=1) if aux_prev else None
                }
                if need_features:
                    for key in aux_extra[0].keys():
                        vals = [a[key] for a in aux_extra]
                        if key == "deep":
                            aux[key] = [
                                torch.stack([v[i] for v in vals], dim=1)
                                for i in range(len(vals[0]))
                            ]
                        else:
                            aux[key] = torch.stack(vals, dim=1)
                    return logits, aux
                return logits, aux["mem_aux"]
            if return_attention:
                return logits, []
            return logits

        bank: list[torch.Tensor] = []
        outputs: list[torch.Tensor] = []
        attentions: list[torch.Tensor] = []
        aux_prev: list[torch.Tensor] = []
        state: torch.Tensor | None = None
        state16: torch.Tensor | None = None

        for t in range(steps):
            skips, b = self._encode(x[:, t])
            mem_feat = None
            mem_feat16 = None

            if self.memory is not None and self.memory_slots > 0:
                dim = b.shape[1]
                hb, wb = b.shape[-2], b.shape[-1]
                tokens = b.flatten(2).transpose(1, 2)  # (B, N, D)
                pos = make_sine_pos_2d(hb, wb, dim, tokens.device, tokens.dtype)
                tokens = tokens + pos

                memory = torch.cat(bank, dim=1) if bank else None
                tokens, weights = self.memory(
                    tokens, memory, need_weights=return_attention
                )
                if return_attention:
                    attentions.append(weights)
                b = tokens.transpose(1, 2).reshape(batch, dim, hb, wb)

                bank.append(tokens.detach())
                if len(bank) > self.memory_slots:
                    bank.pop(0)
            elif self.mem_cell is not None and self.enc_mem is not None:
                h3 = skips[3]  # (B, 8c, H/8, W/8)
                x_mem = self.enc_mem(h3)
                if state is None or state.shape[0] != x_mem.shape[0] or state.shape[-2:] != x_mem.shape[-2:]:
                    state = torch.zeros_like(x_mem)
                # До обновления память обязана уметь восстановить прошлый кадр.
                if t > 0 and self.mem_head is not None:
                    aux_prev.append(self.mem_head(state))
                state = self.mem_cell(x_mem, state)
                if self.mem_fuse is not None:
                    mem_feat = self.mem_fuse(state)
                if self.mem_cell16 is not None and self.enc_mem16 is not None:
                    x_mem16 = self.enc_mem16(skips[4])
                    if state16 is None or state16.shape[0] != x_mem16.shape[0] or state16.shape[-2:] != x_mem16.shape[-2:]:
                        state16 = torch.zeros_like(x_mem16)
                    state16 = self.mem_cell16(x_mem16, state16)
                    mem_feat16 = self.mem_fuse16(state16)

            if need_features:
                logits_t, feat = self._decode(
                    b, skips, mem_feat=mem_feat, mem_feat16=mem_feat16,
                    return_features=True,
                )
                aux_extra.append(self._extra_outputs(feat))
            else:
                logits_t = self._decode(b, skips, mem_feat=mem_feat, mem_feat16=mem_feat16)
            outputs.append(logits_t)

        logits = torch.stack(outputs, dim=1)  # (B, T, C, H, W)
        if return_aux:
            aux = {"mem_aux": torch.stack(aux_prev, dim=1) if aux_prev else None}
            if need_features:
                for key in aux_extra[0].keys():
                    vals = [a[key] for a in aux_extra]
                    if key == "deep":
                        aux[key] = [
                            torch.stack([v[i] for v in vals], dim=1)
                            for i in range(len(vals[0]))
                        ]
                    else:
                        aux[key] = torch.stack(vals, dim=1)
                return logits, aux
            return logits, aux["mem_aux"]
        if return_attention:
            return logits, attentions
        return logits


class SMPFilamentModel(nn.Module):
    """Адаптер предобученных сегментационных моделей из smp.

    Обрабатывает кадры независимо (без временной памяти), сохраняя тот же
    интерфейс, что и FilamentUNetMemory. Поддерживает архитектуры Unet,
    UnetPlusPlus, FPN, MAnet и энкодеры timm (efficientnet, convnext, ...).
    """

    def __init__(
        self,
        arch: str = "smp_unet",
        in_channels: int = 1,
        out_channels: int = 2,
        encoder_name: str = "efficientnet-b3",
        encoder_weights: str | None = "imagenet",
        deep_supervision: bool = False,
        extra_heads: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Для arch=smp_* установите segmentation-models-pytorch и timm"
            ) from exc
        self.arch = arch
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.memory_type = "none"
        self.has_mem_aux = False
        self.extra_heads = tuple(extra_heads or ())
        self.deep_supervision = bool(deep_supervision)
        self.has_aux_outputs = bool(self.extra_heads or self.deep_supervision)

        arch_map = {
            "smp_unet": smp.Unet,
            "smp_unetpp": smp.UnetPlusPlus,
            "smp_fpn": smp.FPN,
            "smp_manet": smp.MAnet,
        }
        cls = arch_map.get(arch)
        if cls is None:
            raise ValueError(f"Неизвестная smp-архитектура: {arch}")
        kwargs = dict(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=out_channels,
        )
        self.net = cls(**kwargs)
        try:
            c = int(self.net.segmentation_head[0].in_channels)
        except Exception:  # noqa: BLE001
            c = int(getattr(self.net.decoder, "out_channels", 64) or 64)
        self.extra_head_modules = nn.ModuleDict()
        head_out = {"orientation": 2, "dist": 1, "boundary": 1, "crossing": 1}
        if self.extra_heads:
            for name in self.extra_heads:
                self.extra_head_modules[name] = nn.Sequential(
                    nn.Conv2d(c, max(8, c // 2), kernel_size=3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(max(8, c // 2), head_out[name], kernel_size=1),
                )
        self.ds_head1 = None
        self.ds_head2 = None
        if self.deep_supervision:
            hidden = max(8, c // 2)
            self.ds_head1 = nn.Sequential(
                nn.Conv2d(c, hidden, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, out_channels, kernel_size=1),
            )
            self.ds_head2 = nn.Sequential(
                nn.Conv2d(c, hidden, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, out_channels, kernel_size=1),
            )

    def forward(self, x, return_attention=False, return_aux=False):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        if x.dim() != 5:
            raise ValueError(f"Ожидается 4D/5D тензор, получено {tuple(x.shape)}")
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t, c, h, w)
        features = self.net.encoder(flat)
        dec = self.net.decoder(features)
        raw_logits = self.net.segmentation_head(dec)
        if isinstance(raw_logits, (list, tuple)):
            raw_logits = raw_logits[0]
        logits = raw_logits.reshape(b, t, self.out_channels, h, w)
        if return_aux:
            if not self.has_aux_outputs:
                return logits, None
            aux: dict[str, object] = {"mem_aux": None}
            if self.extra_heads:
                for name, module in self.extra_head_modules.items():
                    aux[name] = module(dec).reshape(b, t, -1, h, w)
            if self.ds_head1 is not None and self.ds_head2 is not None:
                deep = []
                ds1 = self.ds_head1(dec)
                h2, w2 = max(1, h // 2), max(1, w // 2)
                ds1 = F.interpolate(ds1, size=(h2, w2), mode="area")
                deep.append(ds1.reshape(b, t, self.out_channels, h2, w2))
                ds2 = self.ds_head2(dec)
                h4, w4 = max(1, h // 4), max(1, w // 4)
                ds2 = F.interpolate(ds2, size=(h4, w4), mode="area")
                deep.append(ds2.reshape(b, t, self.out_channels, h4, w4))
                aux["deep"] = deep
            return logits, aux
        return logits


def build_model(model_config: dict) -> nn.Module:
    """Создаёт модель по model_config (обратная совместимость со старыми ckpt)."""
    cfg = dict(model_config or {})
    arch = cfg.pop("arch", "unet")
    if arch == "unet":
        return FilamentUNetMemory(**cfg)
    if arch.startswith("smp_"):
        allowed = {
            "arch", "in_channels", "out_channels", "encoder_name",
            "encoder_weights", "deep_supervision", "extra_heads",
        }
        kwargs = {k: v for k, v in cfg.items() if k in allowed}
        kwargs["arch"] = arch
        return SMPFilamentModel(**kwargs)
    raise ValueError(f"Неизвестная архитектура: {arch}")


# ---------------------------------------------------------------------------
# Функции потерь
# ---------------------------------------------------------------------------


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    numerator = 2.0 * (probs * target).sum()
    denominator = probs.sum() + target.sum()
    return 1.0 - (numerator + eps) / (denominator + eps)


def soft_cldice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    iters: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Дифференцируемая аппроксимация clDice (мягкий скелет через open)."""
    probs = torch.sigmoid(logits)
    target = target.float()

    def soft_erode(x: torch.Tensor) -> torch.Tensor:
        return -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)

    def soft_dilate(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)

    def soft_skel(x: torch.Tensor) -> torch.Tensor:
        cur = x
        skel = F.relu(cur - soft_dilate(soft_erode(cur)))
        for _ in range(max(1, iters - 1)):
            cur = soft_erode(cur)
            delta = F.relu(cur - soft_dilate(soft_erode(cur)))
            skel = skel + delta * (1.0 - skel)
        return skel

    skel_pred = soft_skel(probs)
    skel_true = soft_skel(target)
    tprec = (skel_pred * target).sum() / (skel_pred.sum() + eps)
    tsens = (skel_true * probs).sum() / (skel_true.sum() + eps)
    cldice = 2.0 * tprec * tsens / (tprec + tsens + eps)
    return 1.0 - cldice


def focal_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 0.75,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Focal Tversky loss для тонких структур (штрафует FN сильнее FP)."""
    probs = torch.sigmoid(logits)
    target = target.float()
    tp = (probs * target).sum()
    fp = ((1.0 - target) * probs).sum()
    fn = (target * (1.0 - probs)).sum()
    tversky = (tp + smooth) / (tp + smooth + alpha * fp + beta * fn)
    return torch.pow(1.0 - tversky, gamma)


def _orientation_target(center: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Целевое поле ориентации (cos2θ, sin2θ) из маски центральной линии.

    Градиент сглаженной линии перпендикулярен линии, поэтому касательная
    получается поворотом градиента на 90 градусов.
    """
    c = center.float()
    smooth = F.avg_pool2d(c, kernel_size=5, stride=1, padding=2)
    gx = torch.zeros_like(smooth)
    gy = torch.zeros_like(smooth)
    gx[:, :, :, 1:-1] = smooth[:, :, :, 2:] - smooth[:, :, :, :-2]
    gy[:, :, 1:-1, :] = smooth[:, :, 2:, :] - smooth[:, :, :-2, :]
    # Нормаль (gx, gy) -> касательная (-gy, gx)
    tx = -gy
    ty = gx
    norm = torch.sqrt(tx * tx + ty * ty + 1e-8)
    tx = tx / norm
    ty = ty / norm
    cos2 = tx * tx - ty * ty
    sin2 = 2.0 * tx * ty
    return cos2, sin2


def _distance_to_center(center: torch.Tensor, max_dist: int = 12) -> torch.Tensor:
    """Приближённое расстояние (в пикселях) до центральной линии."""
    cur = center > 0.5
    dist = torch.zeros(cur.shape, device=cur.device, dtype=torch.float32)
    assigned = cur.clone()
    for step in range(1, max_dist + 1):
        dil = F.max_pool2d(cur.float(), kernel_size=3, stride=1, padding=1) > 0.5
        ring = dil & (~assigned)
        dist[ring] = float(step)
        assigned = assigned | ring
        cur = dil
    dist[~assigned] = float(max_dist)
    return dist / float(max_dist)


def _crossing_target(center: torch.Tensor, kernel: int = 7) -> torch.Tensor:
    """Карта пересечений/контактов: центр, рядом с которым много пикселей центра."""
    c = center.float()
    density = F.avg_pool2d(c, kernel_size=kernel, stride=1, padding=kernel // 2)
    dense = (density * float(kernel * kernel) >= 3.0).float()
    return dense * (c > 0.5).float()


def temporal_consistency_loss(
    logits: torch.Tensor,
    target: torch.Tensor | None = None,
) -> torch.Tensor:
    """Согласованность прогнозов соседних кадров после сдвига по центроиду.

    Оценивает глобальный сдвиг между кадрами по мягкому центроиду
    предсказанного центра и сравнивает маски/центры после выравнивания.
    """
    probs = torch.sigmoid(logits.float())
    if probs.shape[1] < 2:
        return probs.new_tensor(0.0)
    b, t, _, h, w = probs.shape
    ys = torch.linspace(-1.0, 1.0, h, device=probs.device, dtype=probs.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=probs.device, dtype=probs.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    losses: list[torch.Tensor] = []
    for k in range(t - 1):
        p0 = probs[:, k]
        p1 = probs[:, k + 1]
        w0 = p0[:, 1]
        w1 = p1[:, 1]
        s0 = w0.sum(dim=(1, 2), keepdim=True) + 1e-6
        s1 = w1.sum(dim=(1, 2), keepdim=True) + 1e-6
        cx0 = (w0 * xx[None]).sum(dim=(1, 2), keepdim=True) / s0
        cy0 = (w0 * yy[None]).sum(dim=(1, 2), keepdim=True) / s0
        cx1 = (w1 * xx[None]).sum(dim=(1, 2), keepdim=True) / s1
        cy1 = (w1 * yy[None]).sum(dim=(1, 2), keepdim=True) / s1
        # Сдвиг в нормированных координатах (примерно соответствует пикселям).
        dx = (cx1 - cx0).reshape(b)
        dy = (cy1 - cy0).reshape(b)
        theta = torch.zeros((b, 2, 3), device=probs.device, dtype=probs.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = -dx
        theta[:, 1, 2] = -dy
        grid = F.affine_grid(theta, p0.size(), align_corners=False)
        warped = F.grid_sample(
            p0, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        losses.append((warped - p1).abs().mean())
    if not losses:
        return probs.new_tensor(0.0)
    return torch.stack(losses).mean()


class SegmentationLoss(nn.Module):
    """BCE+Dice для маски, центр (Dice/Tversky/clDice) и вспомогательные потери."""

    def __init__(
        self,
        aux_weight: float = 0.5,
        pos_weight_mask: float = 5.0,
        pos_weight_center: float = 20.0,
        mem_aux_weight: float = 0.25,
        center_loss: str = "bce_dice",
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        tversky_gamma: float = 0.75,
        cldice_weight: float = 0.0,
        deep_weight: float = 0.25,
        head_weights: dict[str, float] | None = None,
        temporal_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if center_loss not in ("bce_dice", "tversky", "focal_tversky"):
            raise ValueError(f"Неизвестный center_loss: {center_loss}")
        self.center_loss_name = center_loss
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)
        self.aux_weight = float(aux_weight)
        self.mem_aux_weight = float(mem_aux_weight)
        self.cldice_weight = float(cldice_weight)
        self.deep_weight = float(deep_weight)
        self.temporal_weight = float(temporal_weight)
        default_heads = {
            "orientation": 0.20,
            "dist": 0.10,
            "boundary": 0.20,
            "crossing": 0.20,
        }
        if head_weights:
            default_heads.update({k: float(v) for k, v in head_weights.items()})
        self.head_weights = default_heads
        self.register_buffer("pos_weight_mask", torch.tensor(float(pos_weight_mask)))
        self.register_buffer("pos_weight_center", torch.tensor(float(pos_weight_center)))

    def _center_loss(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bce = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight_center
        )
        dice = soft_dice_loss(logits, target)
        if self.center_loss_name == "bce_dice":
            loss = bce + dice
        elif self.center_loss_name == "tversky":
            loss = focal_tversky_loss(
                logits, target,
                alpha=self.tversky_alpha, beta=self.tversky_beta,
                gamma=self.tversky_gamma,
            )
        else:
            loss = 0.5 * (bce + dice) + focal_tversky_loss(
                logits, target,
                alpha=self.tversky_alpha, beta=self.tversky_beta,
                gamma=self.tversky_gamma,
            )
        if self.cldice_weight > 0.0:
            loss = loss + self.cldice_weight * soft_cldice_loss(logits, target)
        return loss, dice

    def _heads_loss(
        self, target: torch.Tensor, aux: dict
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        total = target.new_tensor(0.0)
        parts: dict[str, torch.Tensor] = {}
        mask_target = target[:, :, 0]
        center_target = target[:, :, 1]

        if aux.get("deep"):
            ds_total = target.new_tensor(0.0)
            count = 0
            for level, ds_logits in enumerate(aux["deep"]):
                h, w = ds_logits.shape[-2:]
                bt_, tt_, ht_, wt_ = mask_target.shape
                m_t = F.interpolate(
                    mask_target.reshape(bt_ * tt_, 1, ht_, wt_),
                    size=(h, w), mode="area",
                ).reshape(bt_, tt_, h, w)
                c_t = F.interpolate(
                    center_target.reshape(bt_ * tt_, 1, ht_, wt_),
                    size=(h, w), mode="area",
                ).reshape(bt_, tt_, h, w)
                l_mask = F.binary_cross_entropy_with_logits(
                    ds_logits[:, :, 0], m_t, pos_weight=self.pos_weight_mask
                ) + soft_dice_loss(ds_logits[:, :, 0], m_t)
                l_center = F.binary_cross_entropy_with_logits(
                    ds_logits[:, :, 1], c_t, pos_weight=self.pos_weight_center
                ) + soft_dice_loss(ds_logits[:, :, 1], c_t)
                ds_total = ds_total + l_mask + self.aux_weight * l_center
                count += 1
            if count:
                ds_total = ds_total / float(count)
                total = total + self.deep_weight * ds_total
                parts["deep"] = ds_total.detach()

        if "orientation" in aux and self.head_weights.get("orientation", 0.0) > 0.0:
            pred = aux["orientation"]
            cos_t, sin_t = _orientation_target(center_target)
            norm = torch.sqrt((pred * pred).sum(dim=2, keepdim=True) + 1e-6)
            unit = pred / norm
            tgt = torch.stack([cos_t, sin_t], dim=2)
            weight_map = (center_target > 0.5).float()
            weight_map = F.max_pool2d(weight_map, 3, 1, 1)
            wsum = weight_map.sum() + 1e-6
            cos_loss = ((1.0 - (unit * tgt).sum(dim=2)) * weight_map).sum() / wsum
            total = total + self.head_weights["orientation"] * cos_loss
            parts["orientation"] = cos_loss.detach()

        if "dist" in aux and self.head_weights.get("dist", 0.0) > 0.0:
            pred_dist = torch.sigmoid(aux["dist"].squeeze(2))
            tgt_dist = _distance_to_center(center_target, max_dist=12)
            weight_map = ((mask_target > 0.5) | (tgt_dist < 0.999)).float()
            l_dist = (((pred_dist - tgt_dist).abs() * weight_map).sum()
                      / (weight_map.sum() + 1e-6))
            total = total + self.head_weights["dist"] * l_dist
            parts["dist"] = l_dist.detach()

        if "boundary" in aux and self.head_weights.get("boundary", 0.0) > 0.0:
            bd_logits = aux["boundary"].squeeze(2)
            eroded = -F.max_pool2d(-mask_target, 3, 1, 1)
            boundary = torch.clamp(mask_target - eroded, 0.0, 1.0)
            l_bd = F.binary_cross_entropy_with_logits(
                bd_logits, boundary, pos_weight=mask_target.new_tensor(3.0)
            ) + soft_dice_loss(bd_logits, boundary)
            total = total + self.head_weights["boundary"] * l_bd
            parts["boundary"] = l_bd.detach()

        if "crossing" in aux and self.head_weights.get("crossing", 0.0) > 0.0:
            cr_logits = aux["crossing"].squeeze(2)
            crossing = _crossing_target(center_target)
            l_cr = F.binary_cross_entropy_with_logits(
                cr_logits, crossing, pos_weight=mask_target.new_tensor(5.0)
            ) + soft_dice_loss(cr_logits, crossing)
            total = total + self.head_weights["crossing"] * l_cr
            parts["crossing"] = l_cr.detach()
        return total, parts

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mem_aux: torch.Tensor | None = None,
        aux: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        # logits/target: (B, T, 2, H, W)
        mask_logits = logits[:, :, 0]
        mask_target = target[:, :, 0]
        center_logits = logits[:, :, 1]
        center_target = target[:, :, 1]

        bce_mask = F.binary_cross_entropy_with_logits(
            mask_logits, mask_target, pos_weight=self.pos_weight_mask
        )
        dice_mask = soft_dice_loss(mask_logits, mask_target)
        loss_mask = bce_mask + dice_mask

        loss_center, dice_center = self._center_loss(center_logits, center_target)

        loss = loss_mask + self.aux_weight * loss_center
        out = {
            "loss": loss,
            "mask": loss_mask.detach(),
            "center": loss_center.detach(),
            "dice_mask": dice_mask.detach(),
            "dice_center": dice_center.detach(),
        }

        # Вспомогательная потеря памяти (ConvGRU): состояние ДО текущего кадра
        # должно предсказывать маску и центральную линию предыдущего кадра.
        if mem_aux is not None and self.mem_aux_weight > 0.0 and mem_aux.size(1) > 0:
            if target.size(1) >= 2:
                bt = int(mem_aux.shape[0] * mem_aux.shape[1])
                hb, wb = int(mem_aux.shape[-2]), int(mem_aux.shape[-1])
                prev = target[:, :-1].reshape(
                    bt, 2, target.shape[-2], target.shape[-1]
                )
                prev_mask = F.adaptive_avg_pool2d(prev[:, 0:1], (hb, wb))
                prev_center = F.adaptive_max_pool2d(prev[:, 1:2], (hb, wb))
                pred = mem_aux.reshape(bt, 2, hb, wb)
                pm = pred[:, 0:1]
                pc = pred[:, 1:2]

                bce_pm = F.binary_cross_entropy_with_logits(
                    pm, prev_mask, pos_weight=self.pos_weight_mask
                )
                dice_pm = soft_dice_loss(pm, prev_mask)
                bce_pc = F.binary_cross_entropy_with_logits(
                    pc, prev_center, pos_weight=self.pos_weight_center
                )
                dice_pc = soft_dice_loss(pc, prev_center)
                mem_loss = (bce_pm + dice_pm) + self.aux_weight * (bce_pc + dice_pc)
                loss = loss + self.mem_aux_weight * mem_loss
                out["loss"] = loss
                out["mem_aux"] = mem_loss.detach()

        if aux:
            heads_loss, parts = self._heads_loss(target, aux)
            loss = loss + heads_loss
            out["loss"] = loss
            for k, v in parts.items():
                out[f"aux_{k}"] = v

        if self.temporal_weight > 0.0:
            t_loss = temporal_consistency_loss(logits)
            loss = loss + self.temporal_weight * t_loss
            out["loss"] = loss
            out["temporal"] = t_loss.detach()
        return out
