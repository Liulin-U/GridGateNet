##  GridGateNet  
##  网格特征提取块GridBlock+门控融合模块GatedFusionBlock+残差连接块ResidualBlock+空洞空间金字塔池化ASPPModule

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """通道注意力机制 (修复版: 确保最小通道数)"""
    def __init__(self, in_planes, ratio=4):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 确保中间层至少有1个通道
        mid_planes = max(1, in_planes // ratio)
        
        self.fc1 = nn.Conv2d(in_planes, mid_planes, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(mid_planes, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力机制 (新增)"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(concat))
        return out


class GridBlock(nn.Module):
    """网格特征提取块 (来自 GridNet)"""
    def __init__(self, in_channels, out_channels, long_kernel=5):
        super(GridBlock, self).__init__()
        
        mid_channels = out_channels // 2
        
        self.branch_h = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, (1, long_kernel), padding=(0, long_kernel//2)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        self.branch_v = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, (long_kernel, 1), padding=(long_kernel//2, 0)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        self.branch_node = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(mid_channels * 3, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()
    
    def forward(self, x):
        h = self.branch_h(x)
        v = self.branch_v(x)
        n = self.branch_node(x)
        
        combined = torch.cat([h, v, n], dim=1)
        out = self.fusion(combined)
        
        # 通道 + 空间注意力
        out = out * self.ca(out) * self.sa(out)
        return out


class DilatedConv(nn.Module):
    """空洞卷积块 (来自 GridNet/GatedGridUNet)"""
    def __init__(self, inchannel, outchannel):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, 3, padding=2, dilation=2),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.conv(x)


class GatedFusionBlock(nn.Module):
    """门控融合块 (简单版: 1x1卷积对齐 + 门控融合)"""
    def __init__(self, channels):
        super(GatedFusionBlock, self).__init__()
        
        # 先用1x1卷积将两个输入调整到相同通道数
        self.conv1 = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 门控: 输出两个权重图
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, feat1, feat2):
        # 拼接并调整通道
        cat_feat = torch.cat([feat1, feat2], dim=1)
        fused = self.relu(self.bn1(self.conv1(cat_feat)))
        
        # 计算门控权重
        alpha = self.gate_conv(fused)
        
        # 简单融合
        return fused * alpha


class SimpleFusionBlock(nn.Module):
    """简单融合块 (参考 GridNet: 拼接后卷积)"""
    def __init__(self, in_channels, out_channels):
        super(SimpleFusionBlock, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, feat1, feat2):
        cat_feat = torch.cat([feat1, feat2], dim=1)
        return self.conv(cat_feat)


class ResidualBlock(nn.Module):
    """残差连接块 (新增)"""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
        self.ca = ChannelAttention(channels)
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = out * self.ca(out)
        out = out + residual
        out = self.relu(out)
        
        return out


class ASPPModule(nn.Module):
    """空洞空间金字塔池化 (新增)"""
    def __init__(self, in_channels, out_channels):
        super(ASPPModule, self).__init__()
        
        dilations = [1, 6, 12, 18]
        
        self.convs = nn.ModuleList()
        for d in dilations:
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=d, dilation=d),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * (len(dilations) + 1), out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
    
    def forward(self, x):
        size = x.shape[2:]
        
        feats = [conv(x) for conv in self.convs]
        global_feat = F.interpolate(
            self.global_pool(x), size=size, mode='bilinear', align_corners=True
        )
        
        feats.append(global_feat)
        out = torch.cat(feats, dim=1)
        out = self.fusion(out)
        
        return out


class GridGateNet(nn.Module):
    """
    GridGateNet: 融合网格特征 + 门控融合 + 残差连接 + ASPP的新网络
    
    特点:
    1. GridBlock: 水平+垂直+中心三个分支捕获多方向特征
    2. GatedFusion: 门控融合多尺度特征
    3. Residual: 残差连接缓解梯度消失
    4. ASPP: 空洞空间金字塔池化捕获多尺度信息
    5. CA+SA: 通道+空间双重注意力
    """
    
    def __init__(self, in_channels=3, out_channels=1, base_channels=32):
        super().__init__()
        
        # ============ Encoder ============
        
        # Stage 0: Initial
        self.inc = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            GridBlock(base_channels, base_channels),
            ResidualBlock(base_channels)
        )
        
        # Stage 1: 32 -> 64
        self.down1 = nn.MaxPool2d(2)
        self.layer1 = nn.Sequential(
            GridBlock(base_channels, base_channels*2),
            DilatedConv(base_channels*2, base_channels*2),
            ResidualBlock(base_channels*2)
        )
        
        # Stage 2: 64 -> 128
        self.down2 = nn.MaxPool2d(2)
        self.layer2 = nn.Sequential(
            GridBlock(base_channels*2, base_channels*4),
            DilatedConv(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4)
        )
        
        # Stage 3: 128 -> 256
        self.down3 = nn.MaxPool2d(2)
        self.layer3 = nn.Sequential(
            GridBlock(base_channels*4, base_channels*8),
            DilatedConv(base_channels*8, base_channels*8),
            ResidualBlock(base_channels*8)
        )
        
        # Stage 4: 256 -> 512 (Bottleneck)
        self.down4 = nn.MaxPool2d(2)
        self.layer4 = nn.Sequential(
            GridBlock(base_channels*8, base_channels*16),
            DilatedConv(base_channels*16, base_channels*16),
            ASPPModule(base_channels*16, base_channels*16),
            ResidualBlock(base_channels*16)
        )
        
        # ============ Decoder with Simple Fusion ============
        
        # Up 1: 512 -> 256
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = nn.Sequential(
            nn.Conv2d(base_channels*16 + base_channels*8, base_channels*8, 3, padding=1),
            nn.BatchNorm2d(base_channels*8),
            nn.ReLU(inplace=True),
            GridBlock(base_channels*8, base_channels*8),
            ResidualBlock(base_channels*8)
        )
        
        # Up 2: 256 -> 128
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = nn.Sequential(
            nn.Conv2d(base_channels*8 + base_channels*4, base_channels*4, 3, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True),
            GridBlock(base_channels*4, base_channels*4),
            ResidualBlock(base_channels*4)
        )
        
        # Up 3: 128 -> 64
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up3 = nn.Sequential(
            nn.Conv2d(base_channels*4 + base_channels*2, base_channels*2, 3, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            GridBlock(base_channels*2, base_channels*2),
            ResidualBlock(base_channels*2)
        )
        
        # Up 4: 64 -> 32
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up4 = nn.Sequential(
            nn.Conv2d(base_channels*2 + base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            GridBlock(base_channels, base_channels),
            ResidualBlock(base_channels)
        )
        
        # Final Output
        self.tail = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, out_channels, 1)
        )
        
        # 输出层注意力
        self.ca_final = ChannelAttention(out_channels)
    
    def forward(self, x):
        # ============ Encoder ============
        
        x0 = self.inc(x)           # [B, 32, H, W]
        x1 = self.down1(x0)        # [B, 32, H/2, W/2]
        x1 = self.layer1(x1)       # [B, 64, H/2, W/2]
        
        x2 = self.down2(x1)        # [B, 64, H/4, W/4]
        x2 = self.layer2(x2)       # [B, 128, H/4, W/4]
        
        x3 = self.down3(x2)        # [B, 128, H/8, W/8]
        x3 = self.layer3(x3)       # [B, 256, H/8, W/8]
        
        x4 = self.down4(x3)        # [B, 256, H/16, W/16]
        x4 = self.layer4(x4)       # [B, 512, H/16, W/16]
        
        # ============ Decoder ============
        
        # Stage 1
        d4 = self.up1(x4)
        if d4.size() != x3.size():
            d4 = F.interpolate(d4, size=x3.shape[2:], mode='bilinear', align_corners=True)
        d4 = torch.cat([d4, x3], dim=1)  # Skip Connection
        d4 = self.conv_up1(d4)           # [B, 256, H/8, W/8]
        
        # Stage 2
        d3 = self.up2(d4)
        if d3.size() != x2.size():
            d3 = F.interpolate(d3, size=x2.shape[2:], mode='bilinear', align_corners=True)
        d3 = torch.cat([d3, x2], dim=1)
        d3 = self.conv_up2(d3)           # [B, 128, H/4, W/4]
        
        # Stage 3
        d2 = self.up3(d3)
        if d2.size() != x1.size():
            d2 = F.interpolate(d2, size=x1.shape[2:], mode='bilinear', align_corners=True)
        d2 = torch.cat([d2, x1], dim=1)
        d2 = self.conv_up3(d2)           # [B, 64, H/2, W/2]
        
        # Stage 4
        d1 = self.up4(d2)
        if d1.size() != x0.size():
            d1 = F.interpolate(d1, size=x0.shape[2:], mode='bilinear', align_corners=True)
        d1 = torch.cat([d1, x0], dim=1)
        d1 = self.conv_up4(d1)           # [B, 32, H, W]
        
        # ============ Output ============
        out = self.tail(d1)
        out = out * self.ca_final(out)
        
        return out


# ============ 损失函数 ============

class DiceBCELoss(nn.Module):
    """Dice + BCE 联合损失"""
    def __init__(self, smooth=1):
        super(DiceBCELoss, self).__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, inputs, targets):
        bce = self.bce(inputs, targets)
        inputs_sigmoid = torch.sigmoid(inputs)
        inputs_flat = inputs_sigmoid.view(-1)
        targets_flat = targets.view(-1)
        intersection = (inputs_flat * targets_flat).sum()
        dice = 1 - (2.*intersection + self.smooth)/(inputs_flat.sum() + targets_flat.sum() + self.smooth)
        return 0.5 * bce + 0.5 * dice


class SoftSkeletonize(nn.Module):
    """软骨架提取 (来自 GridNet)"""
    def __init__(self, num_iter=5):
        super(SoftSkeletonize, self).__init__()
        self.num_iter = num_iter
    
    def soft_erode(self, img):
        p1 = -F.max_pool2d(-img, (3,1), (1,1), (1,0))
        p2 = -F.max_pool2d(-img, (1,3), (1,1), (0,1))
        return torch.min(p1, p2)
    
    def soft_dilate(self, img):
        return F.max_pool2d(img, (3,3), (1,1), (1,1))
    
    def soft_open(self, img):
        return self.soft_dilate(self.soft_erode(img))
    
    def forward(self, img):
        skel = torch.zeros_like(img)
        temp = img.clone()
        for i in range(self.num_iter):
            eroded = self.soft_erode(temp)
            opened = self.soft_dilate(self.soft_erode(temp))
            skel = skel + (temp - opened)
            temp = eroded
        return torch.sigmoid(skel * 5.0)


def soft_cldice_loss(pred, target, skel_extractor):
    """clDice 拓扑损失"""
    skel_pred = skel_extractor(pred)
    skel_true = skel_extractor(target)
    
    tprec = (skel_pred * target).sum(dtype=torch.float32) / (skel_pred.sum(dtype=torch.float32) + 1e-5)
    tsens = (skel_true * pred).sum(dtype=torch.float32) / (skel_true.sum(dtype=torch.float32) + 1e-5)
    cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-5)
    
    return 1.0 - cl_dice


class TopoLoss(nn.Module):
    """拓扑感知损失 (BCE + Dice + clDice)"""
    def __init__(self, alpha=0.5, beta=0.5, weight_cldice=0.2):
        super(TopoLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.skel_extractor = SoftSkeletonize(num_iter=5)
        self.alpha = alpha
        self.beta = beta
        self.weight_cldice = weight_cldice
    
    def forward(self, pred_logits, target):
        loss_bce = self.bce(pred_logits, target)
        pred_probs = torch.sigmoid(pred_logits)
        
        smooth = 1.0
        intersection = (pred_probs * target).sum(dtype=torch.float32)
        union = pred_probs.sum(dtype=torch.float32) + target.sum(dtype=torch.float32)
        dice_score = (2. * intersection + smooth) / (union + smooth)
        loss_dice = 1.0 - dice_score
        
        loss_cldice = soft_cldice_loss(pred_probs, target, self.skel_extractor)
        
        total_loss = (self.alpha * loss_bce) + \
                     (self.beta * loss_dice) + \
                     (self.weight_cldice * loss_cldice)
        
        return total_loss

