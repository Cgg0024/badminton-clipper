import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


class ConvBnRelu(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DownBlock(nn.Module):
    def __init__(self, in_c, out_c, num_convs):
        super().__init__()
        for i in range(num_convs):
            cin = in_c if i == 0 else out_c
            setattr(self, f'conv_{i+1}', ConvBnRelu(cin, out_c))
        self.num_convs = num_convs
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        for i in range(self.num_convs):
            x = getattr(self, f'conv_{i+1}')(x)
        return x, self.pool(x)


class UpBlock(nn.Module):
    def __init__(self, in_c, out_c, num_convs):
        super().__init__()
        for i in range(num_convs):
            cin = in_c if i == 0 else out_c
            setattr(self, f'conv_{i+1}', ConvBnRelu(cin, out_c))
        self.num_convs = num_convs
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        for i in range(self.num_convs):
            x = getattr(self, f'conv_{i+1}')(x)
        return x


class BottleneckBlock(nn.Module):
    def __init__(self, in_c, out_c, num_convs):
        super().__init__()
        for i in range(num_convs):
            cin = in_c if i == 0 else out_c
            setattr(self, f'conv_{i+1}', ConvBnRelu(cin, out_c))
        self.num_convs = num_convs

    def forward(self, x):
        for i in range(self.num_convs):
            x = getattr(self, f'conv_{i+1}')(x)
        return x


class TrackNetV3(nn.Module):
    def __init__(self, in_channels=27):
        super().__init__()

        self.down_block_1 = DownBlock(in_channels, 64, 2)
        self.down_block_2 = DownBlock(64, 128, 2)
        self.down_block_3 = DownBlock(128, 256, 3)

        self.bottleneck = BottleneckBlock(256, 512, 3)

        self.up_block_1 = UpBlock(512 + 256, 256, 3)
        self.up_block_2 = UpBlock(256 + 128, 128, 2)
        self.up_block_3 = UpBlock(128 + 64, 64, 2)

        self.predictor = nn.Conv2d(64, 8, 1)

    def forward(self, x):
        s1, p1 = self.down_block_1(x)
        s2, p2 = self.down_block_2(p1)
        s3, p3 = self.down_block_3(p2)

        b = self.bottleneck(p3)

        u1 = self.up_block_1(b, s3)
        u2 = self.up_block_2(u1, s2)
        u3 = self.up_block_3(u2, s1)

        out = self.predictor(u3)
        return out


class TrackNetWrapper:
    def __init__(self, model_path, input_size=288, device="cpu", predict_every=1):
        self.device = device
        self.input_size = input_size
        self.predict_every = predict_every
        self.model = TrackNetV3(in_channels=27)
        self._load(model_path)
        self.model.to(device)
        self.model.eval()
        self.frame_buffer = []
        self.last_position = None
        self._frame_count = 0

    def _load(self, path):
        state = torch.load(path, map_location=self.device)
        if isinstance(state, dict):
            if "model_state_dict" in state:
                state = state["model_state_dict"]
            elif "model" in state:
                state = state["model"]
            elif "state_dict" in state:
                state = state["state_dict"]

        model_dict = self.model.state_dict()
        filtered_state = {}
        skipped = []
        for k, v in state.items():
            if k in model_dict:
                if model_dict[k].shape == v.shape:
                    filtered_state[k] = v
                else:
                    skipped.append(f"{k}: model{list(model_dict[k].shape)} vs weight{list(v.shape)}")
        if skipped:
            print(f"  [TrackNet] 跳过的键 ({len(skipped)}):")
            for s in skipped[:5]:
                print(f"    {s}")
            if len(skipped) > 5:
                print(f"    ... 共 {len(skipped)} 个")

        self.model.load_state_dict(filtered_state, strict=False)

        loaded = len(filtered_state)
        total = len(model_dict)
        print(f"  [TrackNet] 加载权重: {loaded}/{total} 个键")

    def _preprocess(self, frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_size, self.input_size))
        img = img.astype(np.float32) / 255.0
        return img

    def predict(self, frame):
        img = self._preprocess(frame)
        self.frame_buffer.append(img)

        if len(self.frame_buffer) < 9:
            return self.last_position

        if len(self.frame_buffer) > 9:
            self.frame_buffer.pop(0)

        self._frame_count += 1
        if self._frame_count % self.predict_every != 0:
            return self.last_position

        stacked = np.concatenate(self.frame_buffer, axis=2)
        tensor = torch.from_numpy(stacked).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)
            prob = torch.sigmoid(output[0]).max(dim=0)[0].cpu().numpy()

        cy, cx = np.unravel_index(prob.argmax(), prob.shape)
        peak = prob[cy, cx]

        if peak < 0.3:
            return None

        norm_x = cx / self.input_size
        norm_y = cy / self.input_size
        self.last_position = (norm_x, norm_y)
        return self.last_position
