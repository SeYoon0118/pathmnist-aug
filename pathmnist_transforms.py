import torch
from torchvision import transforms
from medmnist import PathMNIST
from skimage.color import hed_from_rgb, rgb_from_hed

# 정규화 값: 학습셋으로만 계산한 RGB 평균·표준편차 (윤소정 분석, 팀 합의로 고정)
MEAN = [0.7405, 0.5330, 0.7058]
STD  = [0.1237, 0.1768, 0.1244]



# H&E 색 분해 행렬 (scikit-image 기본값, Ruifrok & Johnston 2001)
_HED_FROM_RGB = torch.tensor(hed_from_rgb, dtype=torch.float32)
_RGB_FROM_HED = torch.tensor(rgb_from_hed, dtype=torch.float32)


class RandomHEDPerturb:
    """Tellez et al. 2019 방식 H&E 염색 증강.
    RGB(0~1 텐서) → 광학 밀도(OD) → H·E·D 잉크 양 s
    → s' = alpha*s + beta  (alpha~U(1-σ,1+σ), beta~U(-σ,σ), 채널마다 따로)
    → 다시 RGB.  ToTensor 뒤, Normalize 앞에 넣는다.
    """

    def __init__(self, sigma=0.2):
        self.sigma = sigma

    def __call__(self, img):                      # img: (3, H, W), 0~1
        c, h, w = img.shape
        rgb = img.permute(1, 2, 0).reshape(-1, 3).clamp(min=1e-6)
        od = -torch.log(rgb)                      # 광학 밀도 = 잉크가 빛을 흡수한 정도
        stains = od @ _HED_FROM_RGB               # (픽셀, 3) = H, E, D 잉크 양
        s = self.sigma
        alpha = 1 + (torch.rand(3) * 2 - 1) * s   # torch 난수 → 기존 시드 체계 그대로 따름
        beta = (torch.rand(3) * 2 - 1) * s
        stains = stains * alpha + beta
        rgb_new = torch.exp(-(stains @ _RGB_FROM_HED)).clamp(0, 1)
        return rgb_new.reshape(h, w, 3).permute(2, 0, 1).contiguous()

    def __repr__(self):
        return f"RandomHEDPerturb(sigma={self.sigma})"


def get_transform(experiment="A"):
    # A: 원본
    if experiment == "A":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])

    # B, C 공통: 방향 증강
    elif experiment in ["B", "C", "D"]:
        operations = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomChoice([
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270))
            ])
        ]

        # C: 방향 증강 + 색상 증강
        if experiment == "C":
            operations.append(
                transforms.RandomApply([
                    transforms.ColorJitter(
                        brightness=0.1,
                        contrast=0.1,
                        saturation=0.1,
                        hue=0.01
                    )
                ], p=0.8)
            )

        operations.append(transforms.ToTensor())

        # D: 방향 증강 + H&E 염색 증강 (Tellez 2019 HED-strong, σ=0.2, C와 같은 p=0.8)
        # 텐서(0~1 RGB)에서 동작하므로 ToTensor 뒤, Normalize 앞
        if experiment == "D":
            operations.append(
                transforms.RandomApply([RandomHEDPerturb(sigma=0.2)], p=0.8)
            )

        operations.append(transforms.Normalize(MEAN, STD))
        return transforms.Compose(operations)

    else:
        raise ValueError("A, B, C, D 중 선택하세요.")


def get_datasets(experiment="A"):
    train = PathMNIST(
        split="train",
        download=True,
        transform=get_transform(experiment)
    )

    # 검증·테스트에는 증강 적용 안 함
    val = PathMNIST(
        split="val",
        download=True,
        transform=get_transform("A")
    )

    test = PathMNIST(
        split="test",
        download=True,
        transform=get_transform("A")
    )

    return train, val, test
