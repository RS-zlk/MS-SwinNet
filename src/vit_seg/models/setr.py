
from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import Tensor, nn

__all__ = [
    "SETR",
    "ViT",
    "Transformer",
    "PUPHead",
]


def pair(value: Iterable[int] | int) -> Tuple[int, int]:
    return value if isinstance(value, tuple) else (value, value)


class PreNorm(nn.Module):

    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: Tensor, **kwargs) -> Tensor:  # type: ignore[override]
        return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        return self.net(x)


class Attention(nn.Module):

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads

        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)


        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]

        qkv = self.to_qkv(x).chunk(3, dim=-1)

        q, k, v = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads),
            qkv,
        )


        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale


        attn = self.dropout(self.attend(dots))

        out = torch.matmul(attn, v)

        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        out_indices: Tuple[int, ...] = (5, 10, 15, 20, 23),
    ) -> None:
        super().__init__()
        if out_indices[-1] != depth - 1:
            raise ValueError("The last value in `out_indices` must be `depth - 1` to emit final-layer features.")

        self.out_indices = out_indices

        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        PreNorm(dim, Attention(dim, heads, dim_head, dropout)),
                        PreNorm(dim, FeedForward(dim, mlp_dim, dropout)),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: Tensor) -> list[Tensor]:  # type: ignore[override]
        outputs: list[Tensor] = []

        for index, (attn, ff) in enumerate(self.layers):

            x = attn(x) + x

            x = ff(x) + x


            if index in self.out_indices:
                outputs.append(x)

        return outputs


class ViT(nn.Module):

    def __init__(
        self,
        *,
        image_size: int | Tuple[int, int],
        patch_size: int | Tuple[int, int],
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        channels: int = 3,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        out_indices: Tuple[int, ...] = (9, 14, 19, 23),
    ) -> None:
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        if image_height % patch_height != 0 or image_width % patch_width != 0:
            raise ValueError("Input spatial dimensions must be divisible by the patch size.")

        num_patches = (image_height // patch_height) * \
            (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange(
                "b c (h p1) (w p2) -> b (h w) (p1 p2 c)",
                p1=patch_height,
                p2=patch_width,
            ),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(
            dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            out_indices=out_indices,
        )

        self.rearrange_to_feature = Rearrange(
            "b (h w) c -> b c h w",
            h=image_height // patch_height,
            w=image_width // patch_width,
        )

    def forward(self, img: Tensor) -> list[Tensor]:  # type: ignore[override]

        x = self.to_patch_embedding(img)
        batch_size, num_tokens, _ = x.shape


        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=batch_size)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embedding[:, : num_tokens + 1]
        x = self.dropout(x)


        outputs = self.transformer(x)

        for index, transformer_out in enumerate(outputs):

            outputs[index] = self.rearrange_to_feature(
                transformer_out[:, 1:, :])
        return outputs


class PUPHead(nn.Module):

    def __init__(self, num_classes: int) -> None:
        super().__init__()


        self.up_stage_1 = nn.Sequential(
            nn.Conv2d(1024, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

        self.up_stage_2 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

        self.up_stage_3 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

        self.up_stage_4 = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )


        self.cls_seg = nn.Conv2d(256, num_classes, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        x = self.up_stage_1(x)  # (B, 256, H'/2, W'/2)
        x = self.up_stage_2(x)  # (B, 256, H'/4, W'/4)
        x = self.up_stage_3(x)  # (B, 256, H'/8, W'/8)
        x = self.up_stage_4(x)  # (B, 256, H'/16, W'/16) = (B, 256, H, W)
        return self.cls_seg(x)  # (B, num_classes, H, W)


class SETR(nn.Module):

    def __init__(
        self,
        num_classes: int,
        image_size: int,
        patch_size: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        channels: int = 3,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        out_indices: Tuple[int, ...] = (9, 14, 19, 23),
    ) -> None:
        super().__init__()
        self.out_indices = out_indices

        self.vit = ViT(
            image_size=image_size,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            channels=channels,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
            out_indices=out_indices,
        )


        self.heads = nn.ModuleDict(
            {
                f"head{index}": PUPHead(num_classes)
                for index in self.out_indices
            }
        )

    def forward(self, x: Tensor) -> list[Tensor]:  # type: ignore[override]

        vit_outputs = self.vit(x)

        outputs: list[Tensor] = []
        for pos, index in enumerate(self.out_indices):
            pred = self.heads[f"head{index}"](vit_outputs[pos])
            if pred.shape[-2:] != x.shape[-2:]:
                pred = F.interpolate(pred, size=x.shape[-2:], mode="bilinear", align_corners=False)
            outputs.append(pred)
        return outputs


if __name__ == "__main__":
    setr = SETR(
        num_classes=3,
        image_size=256,
        patch_size=256 // 16,  # patch_size = 16
        dim=1024,
        depth=24,
        heads=16,
        mlp_dim=2048,
        out_indices=(9, 14, 19, 23),
    ).cpu()

    dummy_img = torch.randn(1, 3, 256, 256).cpu()
    predictions = setr(dummy_img)
    for output in predictions:
        print("output: ", output.size())
