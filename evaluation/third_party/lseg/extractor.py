# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""IGGT4D feature extraction using the LSeg visual head."""

from PIL import Image


def lseg_extractor(checkpoint):
    import torch
    from torch.nn import functional as F

    from .lseg_net import LSegNet

    net = LSegNet(
        labels=["object"],
        backbone="clip_vitl16_384",
        features=256,
        crop_size=480,
        arch_option=0,
        block_depth=0,
        activation="lrelu",
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
    net.cuda().eval()
    # Capture the visual head before the class projection and output resize.
    visual = []
    net.scratch.head1.register_forward_hook(lambda module, inputs, output: visual.append(output))

    @torch.inference_mode()
    def extract(path):
        from torchvision.transforms.functional import normalize, to_tensor

        with Image.open(path) as im:
            x = normalize(to_tensor(im.convert("RGB")), [0.5] * 3, [0.5] * 3)[None].cuda()
        size = tuple(round(n * 480 / max(x.shape[-2:])) for n in x.shape[-2:])
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)

        def encode(image):
            net(image)
            feature = visual.pop().permute(0, 2, 3, 1)
            return feature / feature.norm(dim=-1, keepdim=True)

        # Undo the flip in feature space before combining the two views.
        return (encode(x) + encode(x.flip([3])).flip([2]))[0].float().cpu().numpy()

    return extract
