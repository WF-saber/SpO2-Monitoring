import torch
import torch.nn as nn
import torch.nn.functional as F
import math

"""
Collection of regression models for dual-channel PPG time-series data
Application scenario: Regression task based on dual-channel PPG (Photoplethysmography) time-series signals (seq_len=200)
Included models:
1. CBHFF: Convolution + Multiview Attention + Multi-scale BiLSTM + High-order Feature Fusion
2. Conformer_Transformer: Conformer Block (MHSA + Convolution) + Positional Encoding
3. SETE: Convolution + SE Channel Attention + Transformer Encoder + Positional Encoding
4. Swin1D_Transformer: 1D Window Attention + Hierarchical Downsampling (adapter logic retained)
"""


# ===================== Universal Basic Modules =====================
class Flatten(nn.Module):
    """Feature flatten layer: Convert multi-dimensional features to 2D (batch, feature)"""

    def forward(self, x):
        return x.view(x.size(0), -1)


# ===================== CBHFF Model-Specific Modules =====================
class ChannelGate(nn.Module):
    """
    Channel attention gate: Focus on effective feature channels
    Parameters:
        gate_channel (int): Number of input channels
        reduction_ratio (int): Channel compression ratio (default: 16)
        num_layers (int): Number of fully connected layers (default: 1)
    """

    def __init__(self, gate_channel, reduction_ratio=16, num_layers=1):
        super(ChannelGate, self).__init__()
        self.gate_c = nn.Sequential()
        self.gate_c.add_module('flatten', Flatten())
        # Build channel dimension list for fully connected layers
        gate_channels = [gate_channel] + [gate_channel // reduction_ratio] * num_layers + [gate_channel]
        # Stack fully connected layers (compress → activate → restore)
        for i in range(len(gate_channels) - 2):
            self.gate_c.add_module(f'gate_c_fc_{i}', nn.Linear(gate_channels[i], gate_channels[i + 1]))
            self.gate_c.add_module(f'gate_c_bn_{i + 1}', nn.BatchNorm1d(gate_channels[i + 1]))
            self.gate_c.add_module(f'gate_c_relu_{i + 1}', nn.ReLU())
        self.gate_c.add_module('gate_c_fc_final', nn.Linear(gate_channels[-2], gate_channels[-1]))

    def forward(self, in_tensor):
        # Global average pooling: (batch, c, seq) → (batch, c)
        avg_pool = F.avg_pool1d(in_tensor, in_tensor.size(2), stride=in_tensor.size(2)).squeeze(-1)
        # Channel attention weight: (batch, c) → (batch, c, 1)
        channel_attention = self.gate_c(avg_pool).unsqueeze(2)
        return channel_attention


class SpatialGate(nn.Module):
    """
    Spatial attention gate: Focus on key temporal positions
    Parameters:
        gate_channel (int): Number of input channels
        reduction_ratio (int): Channel compression ratio (default: 16)
        dilation_conv_num (int): Number of dilated convolution layers (default: 2)
        dilation_val (int): Dilation rate (default: 4)
    """

    def __init__(self, gate_channel, reduction_ratio=16, dilation_conv_num=2, dilation_val=4):
        super(SpatialGate, self).__init__()
        self.gate_s = nn.Sequential()
        # Dilated convolution for multi-scale spatial feature extraction
        self.gate_s.add_module('gate_s_conv_reduce1',
                               nn.Conv1d(gate_channel, gate_channel // reduction_ratio, kernel_size=1))
        self.gate_s.add_module('gate_s_bn_reduce1', nn.BatchNorm1d(gate_channel // reduction_ratio))
        self.gate_s.add_module('gate_s_relu_reduce1', nn.ReLU())

        # Stack dilated convolution layers
        for i in range(dilation_conv_num):
            self.gate_s.add_module(f'gate_s_conv_dilation_{i}', nn.Conv1d(
                gate_channel // reduction_ratio, gate_channel // reduction_ratio,
                kernel_size=3, padding=dilation_val, dilation=dilation_val
            ))
            self.gate_s.add_module(f'gate_s_bn_dilation_{i}', nn.BatchNorm1d(gate_channel // reduction_ratio))
            self.gate_s.add_module(f'gate_s_relu_dilation_{i}', nn.ReLU())

        # Final convolution to generate spatial attention map
        self.gate_s.add_module('gate_s_conv_final', nn.Conv1d(gate_channel // reduction_ratio, 1, kernel_size=1))

    def forward(self, in_tensor):
        # Spatial attention map: (batch, c, seq) → (batch, 1, seq)
        spatial_attention = self.gate_s(in_tensor)
        return spatial_attention


class Multiview_Attention(nn.Module):
    """
    Multiview attention module: Fuse channel and spatial attention
    Parameters:
        gate_channel (int): Number of input channels
    """

    def __init__(self, gate_channel):
        super(Multiview_Attention, self).__init__()
        self.channel_att = ChannelGate(gate_channel)
        self.spatial_att = SpatialGate(gate_channel)

    def forward(self, in_tensor):
        # Channel attention: (batch, c, seq) * (batch, c, 1)
        channel_att = torch.sigmoid(self.channel_att(in_tensor))
        channel_out = in_tensor * channel_att

        # Spatial attention: (batch, c, seq) * (batch, 1, seq)
        spatial_att = torch.sigmoid(self.spatial_att(in_tensor))
        spatial_out = in_tensor * spatial_att

        # Fuse dual attention + residual connection
        out = channel_out + spatial_out + in_tensor
        return out


# ===================== Core Model Definitions =====================
class CBHFF(nn.Module):
    """
    CBHFF Model: Convolution + Multiview Attention + Multi-scale BiLSTM + Feature Fusion
    Parameters:
        in_channels (int): Number of input channels (default: 2 for IR/Red PPG)
        seq_len (int): Length of input time series (default: 200)
    """

    def __init__(self, in_channels=2, seq_len=200):
        super(CBHFF, self).__init__()
        self.seq_len = seq_len

        # Stage 1: Convolution + Multiview Attention (Local feature extraction)
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)  # seq_len: 200 → 100
        )
        self.att1 = Multiview_Attention(16)

        # Stage 2: Convolution + Multiview Attention
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)  # seq_len: 100 → 50
        )
        self.att2 = Multiview_Attention(32)

        # Stage 3: Convolution + Multiview Attention
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)  # seq_len: 50 → 25
        )
        self.att3 = Multiview_Attention(64)

        # Stage 4: Convolution + Multiview Attention
        self.conv4 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2)  # seq_len: 25 → 12 (floor division)
        )
        self.att4 = Multiview_Attention(128)

        # Stage 5: Multi-scale BiLSTM (Temporal dependency modeling)
        self.lstm1 = nn.LSTM(128, 64, bidirectional=True, batch_first=True)  # (batch, 12, 128) → (batch, 12, 128)
        self.lstm2 = nn.LSTM(128, 32, bidirectional=True, batch_first=True)  # (batch, 12, 128) → (batch, 12, 64)

        # Stage 6: High-order feature fusion + Regression head
        self.fc1 = nn.Linear(12 * 64, 256)  # Flattened LSTM output: 12*64 = 768 → 256
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)  # Final regression output (SpO₂ value)

        # Activation and regularization
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # Input shape: (batch, in_channels, seq_len) → (batch, 2, 200)
        x1 = self.att1(self.conv1(x))  # (batch, 16, 100)
        x2 = self.att2(self.conv2(x1))  # (batch, 32, 50)
        x3 = self.att3(self.conv3(x2))  # (batch, 64, 25)
        x4 = self.att4(self.conv4(x3))  # (batch, 128, 12)

        # Reshape for LSTM: (batch, channels, seq) → (batch, seq, channels)
        x_lstm = x4.permute(0, 2, 1)  # (batch, 12, 128)

        # Multi-scale LSTM forward pass
        lstm_out1, _ = self.lstm1(x_lstm)  # (batch, 12, 128)
        lstm_out2, _ = self.lstm2(lstm_out1)  # (batch, 12, 64)

        # Flatten + Feature fusion + Regression
        flatten = lstm_out2.reshape(lstm_out2.size(0), -1)  # (batch, 768)
        fc_out1 = self.dropout(self.relu(self.fc1(flatten)))  # (batch, 256)
        fc_out2 = self.dropout(self.relu(self.fc2(fc_out1)))  # (batch, 128)
        output = self.fc3(fc_out2)  # (batch, 1) → SpO₂ prediction

        return output


class Conformer_Transformer(nn.Module):
    """
    Conformer_Transformer Model: Convolutional Embedding + Conformer Block + Positional Encoding
    Parameters:
        in_channels (int): Number of input channels (default: 2)
        seq_len (int): Length of input time series (default: 200)
        d_model (int): Dimension of model hidden layer (default: 128)
        n_heads (int): Number of attention heads (default: 8)
        num_layers (int): Number of Conformer blocks (default: 4)
    """

    def __init__(self, in_channels=2, seq_len=200, d_model=128, n_heads=8, num_layers=4):
        super(Conformer_Transformer, self).__init__()
        # Convolutional embedding: (batch, 2, 200) → (batch, 128, 200)
        self.embedding = nn.Conv1d(in_channels, d_model, kernel_size=3, padding=1)
        # Positional encoding for temporal sequence
        self.pos_encoding = self._generate_positional_encoding(seq_len, d_model)

        # Conformer block definition (MHSA + Convolution + FFN)
        class ConformerBlock(nn.Module):
            def __init__(self, d_model, n_heads):
                super().__init__()
                # Multi-Head Self-Attention (MHSA)
                self.mhsa = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
                # Pointwise convolution (1x1)
                self.conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
                # Depthwise convolution (3x3)
                self.conv2 = nn.Conv1d(d_model * 2, d_model, kernel_size=3, padding=1, groups=d_model * 2)
                # Feed Forward Network (FFN)
                self.ffn = nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.ReLU(),
                    nn.Linear(d_model * 4, d_model)
                )
                # Layer normalization
                self.ln1 = nn.LayerNorm(d_model)
                self.ln2 = nn.LayerNorm(d_model)
                self.ln3 = nn.LayerNorm(d_model)
                self.dropout = nn.Dropout(0.1)

            def forward(self, x):
                # MHSA with residual connection: (batch, seq, d_model)
                attn_out, _ = self.mhsa(x, x, x)
                x = self.ln1(x + self.dropout(attn_out))

                # Convolution with residual connection: (batch, seq, d_model) → (batch, d_model, seq) → (batch, seq, d_model)
                conv_x = x.permute(0, 2, 1)
                conv_out = self.conv2(F.relu(self.conv1(conv_x))).permute(0, 2, 1)
                x = self.ln2(x + self.dropout(conv_out))

                # FFN with residual connection
                ffn_out = self.ffn(x)
                x = self.ln3(x + self.dropout(ffn_out))
                return x

        # Stack Conformer blocks
        self.conformer_layers = nn.Sequential(*[ConformerBlock(d_model, n_heads) for _ in range(num_layers)])

        # Regression head: Adaptive average pooling + Linear layer
        self.pool = nn.AdaptiveAvgPool1d(1)  # (batch, d_model, seq) → (batch, d_model, 1)
        self.fc = nn.Linear(d_model, 1)  # (batch, d_model) → (batch, 1)

    def _generate_positional_encoding(self, seq_len, d_model):
        """Generate sinusoidal positional encoding for time series"""
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_enc = torch.zeros(seq_len, d_model)
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)
        pos_enc = pos_enc.unsqueeze(0).permute(0, 2, 1)  # (1, d_model, seq_len)
        return pos_enc

    def forward(self, x):
        # Input shape: (batch, 2, 200)
        x = self.embedding(x) + self.pos_encoding.to(x.device)  # (batch, 128, 200)
        x = x.permute(0, 2, 1)  # (batch, 200, 128) for MHSA

        # Conformer blocks forward pass
        x = self.conformer_layers(x)  # (batch, 200, 128)
        x = x.permute(0, 2, 1)  # (batch, 128, 200)

        # Pooling + Regression
        x = self.pool(x).squeeze(-1)  # (batch, 128)
        output = self.fc(x)  # (batch, 1)

        return output


class SETE(nn.Module):
    """
    SETE Model: Convolution + SE Channel Attention + Transformer Encoder
    Parameters:
        in_channels (int): Number of input channels (default: 2)
        seq_len (int): Length of input time series (default: 200)
        d_model (int): Dimension of model hidden layer (default: 64)
        n_heads (int): Number of attention heads (default: 4)
    """

    def __init__(self, in_channels=2, seq_len=200, d_model=64, n_heads=4):
        super(SETE, self).__init__()

        # SE Channel Attention Block
        class SE_Block(nn.Module):
            def __init__(self, channel, reduction=16):
                super().__init__()
                self.avg_pool = nn.AdaptiveAvgPool1d(1)
                self.fc = nn.Sequential(
                    nn.Linear(channel, channel // reduction),
                    nn.ReLU(),
                    nn.Linear(channel // reduction, channel),
                    nn.Sigmoid()
                )

            def forward(self, x):
                b, c, _ = x.size()
                y = self.avg_pool(x).view(b, c)
                y = self.fc(y).view(b, c, 1)
                return x * y.expand_as(x)

        # Feature extraction: Convolution + SE Attention
        self.feat_extract = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            SE_Block(32),
            nn.MaxPool1d(2, 2),  # seq_len: 200 → 100

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            SE_Block(64),
            nn.MaxPool1d(2, 2)  # seq_len: 100 → 50
        )

        # Positional encoding
        self.pos_encoding = self._generate_positional_encoding(50, d_model)
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # Regression head
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, 1)

    def _generate_positional_encoding(self, seq_len, d_model):
        """Sinusoidal positional encoding for temporal sequence"""
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_enc = torch.zeros(seq_len, d_model)
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)
        pos_enc = pos_enc.unsqueeze(0).permute(0, 2, 1)  # (1, d_model, seq_len)
        return pos_enc

    def forward(self, x):
        # Input shape: (batch, 2, 200)
        x = self.feat_extract(x)  # (batch, 64, 50)
        x = x + self.pos_encoding.to(x.device)  # Add positional encoding
        x = x.permute(0, 2, 1)  # (batch, 50, 64) for Transformer

        # Transformer encoder forward pass
        x = self.transformer_encoder(x)  # (batch, 50, 64)
        x = x.permute(0, 2, 1)  # (batch, 64, 50)

        # Pooling + Regression
        x = self.pool(x).squeeze(-1)  # (batch, 64)
        output = self.fc(x)  # (batch, 1)

        return output


class Swin1D_Transformer(nn.Module):
    """
    Swin1D_Transformer Model: 1D Window Attention + Hierarchical Downsampling
    Parameters:
        in_channels (int): Number of input channels (default: 2)
        seq_len (int): Length of input time series (default: 200)
        embed_dim (int): Embedding dimension (default: 64)
        window_size (int): 1D window size (default: 8)
    """

    def __init__(self, in_channels=2, seq_len=200, embed_dim=64, window_size=8):
        super(Swin1D_Transformer, self).__init__()

        # 1D Window Multi-Head Attention (W-MSA)
        class WindowAttention1D(nn.Module):
            def __init__(self, dim, window_size, num_heads):
                super().__init__()
                self.dim = dim
                self.window_size = window_size
                self.num_heads = num_heads
                head_dim = dim // num_heads
                self.scale = head_dim ** -0.5

                # Relative position bias
                self.relative_position_bias_table = nn.Parameter(
                    torch.zeros((2 * window_size - 1), num_heads)
                )
                coords = torch.arange(window_size)
                relative_coords = coords[:, None] - coords[None, :]
                relative_coords += window_size - 1
                self.register_buffer("relative_coords", relative_coords)

                self.qkv = nn.Linear(dim, dim * 3)
                self.proj = nn.Linear(dim, dim)

            def forward(self, x):
                B, N, C = x.shape
                qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]

                q = q * self.scale
                attn = (q @ k.transpose(-2, -1))

                # Add relative position bias
                relative_position_bias = self.relative_position_bias_table[self.relative_coords.view(-1)].view(
                    self.window_size, self.window_size, -1
                )
                relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
                attn = attn + relative_position_bias.unsqueeze(0)

                attn = F.softmax(attn, dim=-1)
                x = (attn @ v).transpose(1, 2).reshape(B, N, C)
                x = self.proj(x)
                return x

        # Swin1D Block
        class Swin1DBlock(nn.Module):
            def __init__(self, dim, window_size, num_heads):
                super().__init__()
                self.ln1 = nn.LayerNorm(dim)
                self.attn = WindowAttention1D(dim, window_size, num_heads)
                self.ln2 = nn.LayerNorm(dim)
                self.ffn = nn.Sequential(
                    nn.Linear(dim, dim * 4),
                    nn.ReLU(),
                    nn.Linear(dim * 4, dim)
                )

            def forward(self, x):
                # Window attention with residual
                x = x + self.attn(self.ln1(x))
                # FFN with residual
                x = x + self.ffn(self.ln2(x))
                return x

        # Embedding layer: (batch, 2, 200) → (batch, 64, 200)
        self.embed = nn.Conv1d(in_channels, embed_dim, kernel_size=3, padding=1)
        self.window_size = window_size

        # Stage 1: Swin1D Block (seq_len: 200 → 200)
        self.swin_block1 = Swin1DBlock(embed_dim, window_size, num_heads=4)
        # Stage 2: Downsampling + Swin1D Block (seq_len: 200 → 100, dim: 64 → 128)
        self.down1 = nn.Conv1d(embed_dim, embed_dim * 2, kernel_size=2, stride=2)
        self.swin_block2 = Swin1DBlock(embed_dim * 2, window_size // 2, num_heads=8)

        # Regression head
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(embed_dim * 2, 1)

    def forward(self, x):
        # Input shape: (batch, 2, 200)
        x = self.embed(x)  # (batch, 64, 200)
        x = x.permute(0, 2, 1)  # (batch, 200, 64)

        # Swin1D Block 1
        x = self.swin_block1(x)  # (batch, 200, 64)
        x = x.permute(0, 2, 1)  # (batch, 64, 200)

        # Downsampling + Swin1D Block 2
        x = self.down1(x)  # (batch, 128, 100)
        x = x.permute(0, 2, 1)  # (batch, 100, 128)
        x = self.swin_block2(x)  # (batch, 100, 128)
        x = x.permute(0, 2, 1)  # (batch, 128, 100)

        # Pooling + Regression
        x = self.pool(x).squeeze(-1)  # (batch, 128)
        output = self.fc(x)  # (batch, 1)

        return output