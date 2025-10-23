import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from .arch_util import to_2tuple, trunc_normal_
import torch.nn.functional as F



class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class dwconv(nn.Module):
    def __init__(self, hidden_features):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2, dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()

        self.dwconv = dwconv(hidden_features=hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size, window_size_w=0):
    if window_size_w <= 0:
        b, h, w, c = x.shape
        x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
        return windows
    else:
        window_size_h = window_size
        if window_size_w <= 0:
            window_size_w = window_size

        B, H, W, C = x.shape
        x = x.view(B, H // window_size_h, window_size_h, W // window_size_w, window_size_w, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size_h, window_size_w, C)
        return windows


def window_reverse(windows, window_size, h, w, window_size_w=0):
    if window_size_w <= 0:
        b = int(windows.shape[0] / (h * w / window_size / window_size))
        x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
        return x
    else:
        H = h
        W = w
        window_size_h = window_size
        if window_size_w <= 0:
            window_size_w = window_size
        B = int(windows.shape[0] / (H * W / window_size_h / window_size_w))
        x = windows.view(B, H // window_size_h, W // window_size_w, window_size_h, window_size_w, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x


class offsetDConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        conv_offset_dim = dim
        self.conv_offset = nn.Sequential(
            nn.Conv2d(conv_offset_dim, conv_offset_dim, 5, 1, 2, groups=conv_offset_dim),
            LayerNormProxy(conv_offset_dim),
            nn.GELU(),
            nn.Conv2d(conv_offset_dim, 3, 1, 1, 0, bias=False),
            nn.GELU(),
        )

    def forward(self, x):
        x = self.conv_offset(x)
        return x


class LayerNormProxy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class MergeChannel(nn.Module):
    def __init__(self, dim):
        super(MergeChannel, self).__init__()

        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.GELU(),
        )
        self.cattn = ChannelAttention(dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        shortcut = x
        x = self.conv(x) + shortcut
        x = self.cattn(x)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, num_feat, reduction=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // reduction, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // reduction, num_feat, 1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = self.attention(x)
        return x * y


class TwoDepthConv(nn.Module):
    def __init__(self, dim):
        super(TwoDepthConv, self).__init__()

        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 5, 1, 2, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, 1, 0),
            nn.GELU(),
        )
        self.cattn = ChannelAttention(dim)

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        x = self.norm(x)
        x = x.view(B, H, W, C)
        x = x.permute(0, 3, 1, 2).contiguous()
        shortcut = x
        x = self.conv(x) + shortcut
        x = self.cattn(x)
        x = x.permute(0, 2, 3, 1).contiguous().view(B, L, C)
        return x


class DattnBlock(nn.Module):
    def __init__(self, dim, num_heads, b_window_size, shift_size, anchor_down_factor=4,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, stripe_type=0, shift_window=False):
        super().__init__()
        self.stripe_type = stripe_type
        self.shift_window = shift_window
        self.window_size = b_window_size
        self.shift_size = shift_size
        self.dim = dim
        self.num_heads = 5
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5
        self.weight_activateFunc = nn.Sigmoid()
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        conv_offset_dim = dim // self.num_heads
        ks = anchor_down_factor + 1
        st = anchor_down_factor
        pa = ks // 2

        self.conv_offset = offsetDConv(conv_offset_dim)
        self.reduceC = nn.Conv2d(conv_offset_dim, conv_offset_dim // 4, 1, 1, 0)
        self.mergeC = MergeChannel(conv_offset_dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.constant_(m.weight, 0)

    @torch.no_grad()
    def _get_ref_points(self, H_key, W_key, B, dtype, device):

        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_key - 0.5, H_key, dtype=dtype, device=device),
            torch.linspace(0.5, W_key - 0.5, W_key, dtype=dtype, device=device),
            indexing='ij'
        )
        ref = torch.stack((ref_y, ref_x), -1)
        ref[..., 1].div_(W_key - 1.0).mul_(2.0).sub_(1.0)
        ref[..., 0].div_(H_key - 1.0).mul_(2.0).sub_(1.0)
        ref = ref[None, ...].expand(B, -1, -1, -1)  # B * g H W 2

        return ref

    @torch.no_grad()
    def _get_q_grid(self, H, W, B, dtype, device):

        ref_y, ref_x = torch.meshgrid(
            torch.arange(0, H, dtype=dtype, device=device),
            torch.arange(0, W, dtype=dtype, device=device),
            indexing='ij'
        )
        ref = torch.stack((ref_y, ref_x), -1)
        ref[..., 1].div_(W - 1.0).mul_(2.0).sub_(1.0)
        ref[..., 0].div_(H - 1.0).mul_(2.0).sub_(1.0)
        ref = ref[None, ...].expand(B * self.num_heads, -1, -1, -1)  # B * g H W 2

        return ref

    def _get_stripe_info(self, H, W, type):
        stripe_size, shift_size = [], []
        fix = 24
        if type == 0:
            stripe_size.append(fix)
            shift_size.append(fix // 2)
            stripe_size.append(W // 4)
            shift_size.append(W // (4 * 2))
        elif type == 1:
            stripe_size.append(H // 4)
            shift_size.append(H // (4 * 2))
            stripe_size.append(fix)
            shift_size.append(fix // 2)
        return stripe_size, shift_size

    def _cosine_similarity_masked(self, features, pos, distance_threshold=0.98):
        B, C, height, width = features.size(0), features.size(1), features.size(2), features.size(3)
        features = F.normalize(features, dim=1)
        features = features.reshape(B, C, height // 2, 2, width // 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(B, C, (
                    height // 2) * (width // 2), 4).permute(0, 2, 3, 1)

        similarity = (features @ features.transpose(-2, -1)) * self.scale
        similarity = (similarity) / 2
        mask = similarity <= distance_threshold
        similarity = torch.abs(similarity) * mask
        return torch.sum(similarity) / (B * height * width * C)

    def forward(self, x, x_size):
        dtype, device = x.dtype, x.device
        H, W = x_size
        B, L, C = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        stripe_size, shift_size = self._get_stripe_info(H, W, self.stripe_type)
        self.window_size = stripe_size
        self.shift_size = shift_size

        if self.shift_window:
            x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1]), dims=(1, 2))
        else:
            pass

        x_windows = window_partition(x, self.window_size[0], self.window_size[1])
        x_windows = x_windows.view(-1, self.window_size[0] * self.window_size[1], C)

        B_, N_, C_ = x_windows.shape
        qkv = self.qkv(x).reshape(B_, N_, 3, self.num_heads, C_ // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q_off = x.reshape(B, H, W, self.num_heads, C // self.num_heads).permute(0, 3, 4, 1, 2).reshape(-1,
                                                                                                       C // self.num_heads,

                                                                                      H, W)

        offsetAndWeight = self.conv_offset(q_off).contiguous()
        offset = offsetAndWeight[:, :2, :, :]
        offset_weight = offsetAndWeight[:, 2:, :, :] + 0.1
        offset_weight = self.weight_activateFunc(offset_weight)
        Bk, Hk, Wk = offset.size(0), offset.size(2), offset.size(3)
        offset = offset.permute(0, 2, 3, 1)
        reference = self._get_ref_points(Hk, Wk, Bk, dtype, device)
        pos = (offset + reference).clamp(-1., +1.)
        x_sampled = F.grid_sample(
            input=q_off,
            grid=pos[..., (1, 0)],
            mode='bilinear', align_corners=True)
        x_sampled = x_sampled * offset_weight
        similarity = self._cosine_similarity_masked(x_sampled, pos)
        x_sampled = self.reduceC(x_sampled).reshape(B, self.num_heads, C // self.num_heads // 4, Hk, Wk).reshape(B,
                                                                                                                 C // 4,
                                                                                                                 Hk,
                                                                                                                 Wk).permute(
            0, 2, 3, 1)
        x_sampled = window_partition(x_sampled, self.window_size[0],
                                     self.window_size[1])

        x_sampled = x_sampled.permute(0, 3, 1, 2).reshape(B_, self.num_heads, C // self.num_heads // 4, self.window_size[0] // 2, 2,
                                                          self.window_size[1] // 2, 2).permute(0, 1, 3, 5, 2, 4, 6).reshape(
            B_ * self.num_heads, self.window_size[0] // 2, self.window_size[1] // 2, C // self.num_heads).permute(0, 3,
                                                                                                                  1, 2)
        x_sampled = self.mergeC(x_sampled)


        Bk = B_ * self.num_heads
        anchor = x_sampled.reshape(Bk, C // self.num_heads, -1).permute(0, 2, 1)
        anchor = F.normalize(anchor, dim=-1)
        q = F.normalize(q.reshape(Bk, -1, C_ // self.num_heads), dim=-1)
        k = F.normalize(k.reshape(Bk, -1, C_ // self.num_heads), dim=-1)
        v = v.reshape(Bk, -1, C_ // self.num_heads)

        anchor_attn = (anchor @ k.transpose(-2, -1))
        anchor_attn = anchor_attn * self.scale

        anchor_attn = anchor_attn
        anchor_attn = F.softmax(anchor_attn, dim=2)
        anchor_attn = self.attn_drop(anchor_attn)
        anchor_out = (anchor_attn @ v)

        q_anchor_attn = (q @ anchor.transpose(-2, -1))
        q_anchor_attn = q_anchor_attn
        q_anchor_attn = F.softmax(q_anchor_attn, dim=2)
        q_anchor_attn = self.attn_drop(q_anchor_attn)
        final_out = (q_anchor_attn @ anchor_out)

        final_out = final_out.permute(0, 2, 1)
        final_out = final_out.reshape(B_, self.num_heads, C_ // self.num_heads, N_).reshape(B_, C_, N_)
        final_out = final_out.permute(0, 2, 1).view(B_, self.window_size[0], self.window_size[1], C_)

        final_out = window_reverse(final_out, self.window_size[0], H, W, self.window_size[1])

        if self.shift_window:
            final_out = torch.roll(final_out, shifts=(self.shift_size[0], self.shift_size[1]), dims=(1, 2))
        else:
            pass

        final_out = final_out.view(B, L, C)

        x = shortcut + self.drop_path(final_out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, similarity


class SAB(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.permuted_window_size = (window_size[0] // 2, window_size[1] // 2)
        unfold_window_size = 8
        self.permuted_window_size_unfold = (
            (window_size[0] + unfold_window_size) // 2, (window_size[1] + unfold_window_size) // 2)

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.permuted_window_size_unfold[0] - 1) * (2 * self.permuted_window_size_unfold[1] - 1),
                        num_heads))

        aligned_relative_position_index = self.calculate_rpi_oca()
        aligned_relative_position_index = aligned_relative_position_index.reshape \
            (self.permuted_window_size[0], self.permuted_window_size[1], 1, 1,
             self.permuted_window_size_unfold[0] * self.permuted_window_size_unfold[1]).repeat(1, 1, 2, 2, 1) \
            .permute(0, 2, 1, 3, 4).reshape(4 * self.permuted_window_size[0] * self.permuted_window_size[1],
                                            self.permuted_window_size_unfold[0] * self.permuted_window_size_unfold[
                                                1])
        self.register_buffer('aligned_relative_position_index', aligned_relative_position_index)
        self.kv = nn.Linear(dim, dim // 2, bias=qkv_bias)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def calculate_rpi_oca(self):
        window_size_ori = self.permuted_window_size[0]
        window_size_ext = self.permuted_window_size_unfold[0]

        coords_h = torch.arange(window_size_ori)
        coords_w = torch.arange(window_size_ori)
        coords_ori = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_ori_flatten = torch.flatten(coords_ori, 1)

        coords_h = torch.arange(window_size_ext)
        coords_w = torch.arange(window_size_ext)
        coords_ext = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_ext_flatten = torch.flatten(coords_ext, 1)

        relative_coords = coords_ext_flatten[:, None, :] - coords_ori_flatten[:, :, None]

        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size_ori - window_size_ext + 1
        relative_coords[:, :, 1] += window_size_ori - window_size_ext + 1

        relative_coords[:, :, 0] *= window_size_ori + window_size_ext - 1
        relative_position_index = relative_coords.sum(-1)
        return relative_position_index

    def forward(self, x, mask=None, shifted_x=None, unfold=None):
        b_, n, c = x.shape
        b_x, h_x, w_x, c_x = shifted_x.shape
        kv = self.kv(shifted_x).permute(0, 3, 1, 2)
        kv_windows = unfold(kv)
        kv_windows = kv_windows.contiguous().view(b_x, 2, c_x // 4, self.permuted_window_size_unfold[0] * 2,
                                                  self.permuted_window_size_unfold[1] * 2, -1).permute(0, 5, 3, 4, 1, 2)
        kv = kv_windows.contiguous().view(b_, self.permuted_window_size_unfold[0], 2,
                                          self.permuted_window_size_unfold[1], 2, 2, c // 4).permute(0, 1, 3, 5, 2, 4,
                                                                                                     6).reshape(b_, (
                self.permuted_window_size_unfold[0] * self.permuted_window_size_unfold[1]), 2, self.num_heads,
                                                                                                                c // self.num_heads).permute(
            2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        q = self.q(x).reshape(b_, n, 1, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)[0]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.aligned_relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.permuted_window_size_unfold[0] * self.permuted_window_size_unfold[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n // 4) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n // 4)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.permuted_window_size}, num_heads={self.num_heads}'

    def flops(self, n):
        # calculate flops for 1 window with token length of n
        flops = 0
        # qkv = self.qkv(x)
        flops += n * self.dim * 1.5 * self.dim
        # attn = (q @ k.transpose(-2, -1))
        flops += self.num_heads * n * (self.dim // self.num_heads) * n / 4
        #  x = (attn @ v)
        flops += self.num_heads * n * n / 4 * (self.dim // self.num_heads)
        # x = self.proj(x)
        flops += n * self.dim * self.dim
        return flops


class FE_Block(nn.Module):
    def __init__(self,
                 dim,
                 input_resolution,
                 num_heads,
                 window_size=7,
                 shift_size=0,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size

        unfold_window_size = 8
        self.permuted_window_size = (window_size + unfold_window_size) // 2

        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, 'shift_size must in 0-window_size'
        self.norm1 = norm_layer(dim)

        self.unfold = nn.Unfold(kernel_size=(window_size + unfold_window_size, window_size + unfold_window_size),
                                stride=window_size, padding=(unfold_window_size) // 2)

        self.attn = SAB(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = ConvFFN(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        attn_mask = None
        self.register_buffer('attn_mask', attn_mask)

        self.Dconv = TwoDepthConv(dim)

    def forward(self, x, x_size):
        h, w = x_size
        b, _, c = x.shape

        shortcut = x
        x = self.norm1(x)
        x2 = x
        x = x.view(b, h, w, c)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

        if self.input_resolution == x_size:
            attn_windows = self.attn(x_windows, mask=None, shifted_x=shifted_x,
                                     unfold=self.unfold)
        else:
            attn_windows = self.attn(x_windows, mask=None, shifted_x=shifted_x, unfold=self.unfold)

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(b, h * w, c)
        x2 = self.Dconv(x2, x_size).view(b, c, -1).permute(0, 2, 1)
        x = shortcut + self.drop_path(x) + self.drop_path(x2)

        x = x + self.drop_path(self.mlp(self.norm2(x), x_size))
        return x

    def extra_repr(self) -> str:
        return (f'dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, '
                f'window_size={self.window_size}, shift_size={self.shift_size}, mlp_ratio={self.mlp_ratio}')

    def flops(self):
        flops = 0
        h, w = self.input_resolution
        # norm1
        flops += self.dim * h * w
        # W-MSA/SW-MSA
        nw = h * w / self.window_size / self.window_size
        flops += nw * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * h * w * self.dim * self.dim * self.mlp_ratio
        flops += h * w * self.dim * 25
        # norm2
        flops += self.dim * h * w
        return flops


class PatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        h, w = self.input_resolution
        b, seq_len, c = x.shape
        assert seq_len == h * w, 'input feature has wrong size'
        assert h % 2 == 0 and w % 2 == 0, f'x size ({h}*{w}) are not even.'

        x = x.view(b, h, w, c)

        x0 = x[:, 0::2, 0::2, :]  # b h/2 w/2 c
        x1 = x[:, 1::2, 0::2, :]  # b h/2 w/2 c
        x2 = x[:, 0::2, 1::2, :]  # b h/2 w/2 c
        x3 = x[:, 1::2, 1::2, :]  # b h/2 w/2 c
        x = torch.cat([x0, x1, x2, x3], -1)  # b h/2 w/2 4*c
        x = x.view(b, -1, 4 * c)  # b h/2*w/2 4*c

        x = self.norm(x)
        x = self.reduction(x)

        return x

    def extra_repr(self) -> str:
        return f'input_resolution={self.input_resolution}, dim={self.dim}'

    def flops(self):
        h, w = self.input_resolution
        flops = h * w * self.dim
        flops += (h // 2) * (w // 2) * 4 * self.dim * 2 * self.dim
        return flops


class BasicLayer(nn.Module):
    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False
                 , rstb_idx=0):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            FE_Block(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer) for i in range(depth)
        ])
        h_dim = dim
        B_win_size = 32
        block_depth = 2
        self.Depthconvs = nn.ModuleList([
            TwoDepthConv(h_dim)
            for i in range(block_depth * 2)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(dim)
            for i in range(block_depth)
        ])

        if self.depth < 6:
            self.blocks2 = nn.ModuleList([
                DattnBlock(h_dim, num_heads, B_win_size,
                           shift_size=0 if i % 2 == 0 else B_win_size // 2,
                           anchor_down_factor=2,
                           mlp_ratio=mlp_ratio,
                           qkv_bias=qkv_bias, qk_scale=qk_scale,
                           drop=drop, attn_drop=attn_drop,
                           drop_path=drop_path[0] if isinstance(drop_path, list) else drop_path,
                           norm_layer=nn.LayerNorm,
                           stripe_type=1 if i % 2 == 1 else 0,
                           shift_window=True if rstb_idx % 2 == 1 else False,
                           )
                for i in range(block_depth)])

            drop_path_param = drop_path[0] if isinstance(drop_path, list) else drop_path
            self.drop_path = DropPath(drop_path_param) if drop_path_param > 0. else nn.Identity()

    def forward(self, x, x_size):
        depth_idx = 0
        total_similarity = 0
        if self.depth < 6:
            for blk in self.blocks:
                if depth_idx % 2 == 0:
                    x_shortcut = x
                    B, L, C = x.shape
                    blk1 = self.blocks[depth_idx]
                    depthconv = self.Depthconvs[depth_idx]
                    newB = self.blocks2[depth_idx // 2]
                    con_norm = self.norms[depth_idx // 2]
                    depth_idx = depth_idx + 1
                    blk2 = self.blocks[depth_idx]
                    depthconv2 = self.Depthconvs[depth_idx]
                    x_conv = depthconv(x, x_size)
                    x = blk1(x, x_size)
                    x = blk2(x, x_size)
                    x, similarity = newB(x, x_size)
                    total_similarity = total_similarity + similarity
                    x = x + x_conv
                    x = x_shortcut + self.drop_path(depthconv2(con_norm(x), x_size))
        else:
            for blk in self.blocks:
                if self.use_checkpoint:
                    x = checkpoint.checkpoint(blk, x)
                else:
                    x = blk(x, x_size)
        return x, total_similarity

    def extra_repr(self) -> str:
        return f'dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}'

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


class FE_Group(nn.Module):
    def __init__(self,
                 dim,
                 input_resolution,
                 num_heads,
                 window_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 depth=4,
                 img_size=224,
                 patch_size=4,
                 resi_connection='1conv'):
        super(FE_Group, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size):
        out, similarity = self.residual_group(x, x_size)
        return self.patch_embed(self.conv(self.patch_unembed(out, x_size))) + x, similarity


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, window_size=22, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        if img_size % window_size != 0:
            img_size = img_size + (window_size - img_size % window_size)
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        flops = 0
        h, w = self.img_size
        if self.norm is not None:
            flops += h * w * self.embed_dim
        return flops


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=224, window_size=24, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        if img_size % window_size != 0:
            img_size = img_size + (window_size - img_size % window_size)
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])
        return x

    def flops(self):
        flops = 0
        return flops


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        h, w = self.input_resolution
        flops = h * w * self.num_feat * 3 * 9
        return flops



class NetModel(nn.Module):
    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=96,
                 depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6),
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=2,
                 img_range=1.,
                 upsampler='',
                 resi_connection='1conv',
                 **kwargs):
        super(NetModel, self).__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            window_size=window_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            window_size=window_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = FE_Group(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection)
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)

        if self.upsampler == 'pixelshuffle':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        else:
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        total_similarity = 0
        for layer in self.layers:
            x, similarity = layer(x, x_size)
            total_similarity = total_similarity + similarity

        x = self.norm(x)
        x = self.patch_unembed(x, x_size)

        return x, total_similarity

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        total_similarity = 0
        if self.upsampler == 'pixelshuffle':
            x = self.conv_first(x)
            fout, total_similarity = self.forward_features(x)
            x = self.conv_after_body(fout) + x
            x = self.conv_before_upsample(x)
            x = self.conv_last(self.upsample(x))
        else:
            x_first = self.conv_first(x)
            res = self.conv_after_body(self.forward_features(x_first)) + x_first
            x = x + self.conv_last(res)

        x = x / self.img_range + self.mean

        return x[:, :, :H * self.upscale, :W * self.upscale], total_similarity

    def flops(self):
        flops = 0
        h, w = self.patches_resolution
        flops += h * w * 3 * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for layer in self.layers:
            flops += layer.flops()
        flops += h * w * 9 * self.embed_dim * self.embed_dim
        flops += self.upsample.flops()
        return flops



