"""A small Swin Transformer for image classification, written from scratch.

Follows Liu et al. (2021), "Swin Transformer: Hierarchical Vision Transformer using
Shifted Windows". Reading order:
  1. PatchEmbed        image -> grid of patch tokens
  2. window_partition  grid -> non-overlapping windows of tokens
  3. WindowAttention   self-attention inside each window (+ relative position bias)
  4. SwinBlock         attention in windows, every 2nd block with windows shifted
  5. PatchMerging      halve the grid, double the channels (the "hierarchy")
  6. SwinClassifier    stack stages, average-pool tokens, linear head

Shapes use B = batch, H, W = token grid size, C = channels, w = window size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Patch embedding ---------------------------------------------------------
class PatchEmbed(nn.Module):
    """Cut the image into p x p patches and linearly project each to C channels.

    A conv with kernel = stride = p is exactly "flatten each patch, multiply by a matrix".
    (B, 1, 28, 28) with p=2 -> (B, 14, 14, C)
    """

    def __init__(self, in_ch, dim, patch):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)                 # (B, C, H, W)
        x = x.permute(0, 2, 3, 1)        # (B, H, W, C): channels-last for LayerNorm/attention
        return self.norm(x)


# 2. Windows ----------------------------------------------------------------
def window_partition(x, w):
    """(B, H, W, C) -> (B * nWindows, w*w, C): each window becomes its own short sequence."""
    B, H, W, C = x.shape
    x = x.view(B, H // w, w, W // w, w, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, w * w, C)


def window_reverse(win, w, H, W):
    """Inverse of window_partition."""
    B = win.shape[0] // ((H // w) * (W // w))
    x = win.view(B, H // w, W // w, w, w, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


# 3. Attention inside a window -----------------------------------------------
class WindowAttention(nn.Module):
    """Multi-head self-attention over the w*w tokens of one window.

    Attention(Q,K,V) = softmax(Q K^T / sqrt(d) + B_rel + mask) V
    B_rel is a learned bias that depends only on the relative offset (dy, dx) between
    two tokens, so the model knows spatial layout without absolute position embeddings.
    """

    def __init__(self, dim, w, heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.heads, self.w = heads, w
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        # One learnable bias per head for each possible offset: dy, dx in [-(w-1), w-1]
        self.rel_bias = nn.Parameter(torch.zeros((2 * w - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(w), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (w - 1)  # (w², w², 2), >= 0
        self.register_buffer("rel_index", rel[..., 0] * (2 * w - 1) + rel[..., 1], persistent=False)

    def forward(self, x, mask=None):
        Bw, N, C = x.shape                                    # Bw = B * nWindows, N = w*w
        q, k, v = self.qkv(x).view(Bw, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)         # (Bw, heads, N, N)
        bias = self.rel_bias[self.rel_index.view(-1)].view(N, N, -1).permute(2, 0, 1)
        attn = attn + bias[None]
        if mask is not None:                                  # block attention across shift seams
            nW = mask.shape[0]
            attn = attn.view(Bw // nW, nW, self.heads, N, N) + mask[None, :, None]
            attn = attn.view(Bw, self.heads, N, N)
        attn = self.attn_drop(attn.softmax(-1))
        out = (attn @ v).transpose(1, 2).reshape(Bw, N, C)
        return self.proj_drop(self.proj(out))


# 4. Swin block --------------------------------------------------------------
class SwinBlock(nn.Module):
    """x -> x + Attn(LN(x)) -> x + MLP(LN(x)), with attention restricted to windows.

    shift > 0: roll the grid by (shift, shift) before partitioning, so new windows straddle
    the old window borders and information flows between neighbouring windows. Tokens that
    wrap around the image edge are not real neighbours, so a mask (-100 -> ~0 after softmax)
    stops them attending to each other.
    """

    def __init__(self, dim, H, W, heads, w, shift, mlp_ratio=4.0, drop=0.0, attn_drop=0.0):
        super().__init__()
        if min(H, W) <= w:            # grid fits in one window: no shifting needed
            w, shift = min(H, W), 0
        self.w, self.shift, self.H, self.W = w, shift, H, W
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, w, heads, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))
        self.register_buffer("mask", self._make_mask() if shift else None, persistent=False)

    def _make_mask(self):
        # Label each token by which of the 3x3 "regions" it came from after the roll;
        # tokens in the same window but from different regions must not attend.
        img = torch.zeros(1, self.H, self.W, 1)
        cnt = 0
        for hs in (slice(0, -self.w), slice(-self.w, -self.shift), slice(-self.shift, None)):
            for ws in (slice(0, -self.w), slice(-self.w, -self.shift), slice(-self.shift, None)):
                img[:, hs, ws, :] = cnt
                cnt += 1
        win = window_partition(img, self.w).squeeze(-1)           # (nW, w*w)
        diff = win[:, None, :] - win[:, :, None]
        return diff.ne(0).float() * -100.0                        # (nW, w*w, w*w)

    def forward(self, x):                                         # x: (B, H, W, C)
        B, H, W, C = x.shape
        h = self.norm1(x)
        if self.shift:
            h = torch.roll(h, (-self.shift, -self.shift), dims=(1, 2))
        h = window_reverse(self.attn(window_partition(h, self.w), self.mask), self.w, H, W)
        if self.shift:
            h = torch.roll(h, (self.shift, self.shift), dims=(1, 2))
        x = x + h
        return x + self.mlp(self.norm2(x))


# 5. Patch merging -----------------------------------------------------------
class PatchMerging(nn.Module):
    """Concatenate each 2x2 group of tokens (4C) and project to 2C: (H, W, C) -> (H/2, W/2, 2C).

    Like a stride-2 pooling in a CNN: coarser grid, richer features. This is what makes Swin
    hierarchical (and why Swin UNETR can use it as a U-Net encoder).
    """

    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduce = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduce(self.norm(x))


# 6. Full classifier ---------------------------------------------------------
class SwinClassifier(nn.Module):
    def __init__(self, img_size=28, in_ch=1, num_classes=11, patch=2, dim=48,
                 depths=(2, 2), heads=(3, 6), window=7, drop=0.1, attn_drop=0.1, head_drop=0.2):
        super().__init__()
        self.patch_embed = PatchEmbed(in_ch, dim, patch)
        H = W = img_size // patch
        stages = []
        for i, (d, h) in enumerate(zip(depths, heads)):
            blocks = [SwinBlock(dim, H, W, h, window, shift=0 if j % 2 == 0 else window // 2,
                                drop=drop, attn_drop=attn_drop) for j in range(d)]
            stages += blocks
            if i < len(depths) - 1:            # merge between stages, not after the last
                stages.append(PatchMerging(dim))
                dim, H, W = dim * 2, H // 2, W // 2
        self.stages = nn.Sequential(*stages)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(head_drop), nn.Linear(dim, num_classes))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stages(self.patch_embed(x))   # (B, H', W', C')
        x = self.norm(x).mean(dim=(1, 2))      # average over all tokens -> (B, C')
        return self.head(x)                    # logits (B, num_classes)
