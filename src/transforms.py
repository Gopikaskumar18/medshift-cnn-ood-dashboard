# src/transforms.py
"""
Single source of truth for all image preprocessing.

Why this file exists
--------------------
Previously `extract_features.py` and `add_predictions.py` each defined their own
transforms. They drifted: feature extraction applied the OOD shift, but
prediction did not. That meant every OOD row had an ood_score computed from a
SHIFTED image and a pred_conf computed from a CLEAN image -- so the
"confidence vs OOD score" analysis was comparing two different images.

Defining the transforms once, here, makes that class of bug impossible.
"""

from torchvision import transforms
from torchvision.transforms import functional as F

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_SIZE = (224, 224)


def _normalize_stack():
    return [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]


class DeterministicShift:
    """
    Simulates a fixed acquisition change (e.g. a different scanner).

    Deterministic on purpose. torchvision's ColorJitter and GaussianBlur sample
    their strength randomly per image, which meant the OOD features -- and
    therefore every reported OOD score -- changed on every rerun. A scanner
    change is a *fixed* systematic difference, so modelling it with a fixed
    transform is both more faithful and reproducible.
    """

    def __init__(self, brightness=1.4, contrast=1.4, blur_kernel=5, blur_sigma=2.0):
        self.brightness = brightness
        self.contrast = contrast
        self.blur_kernel = blur_kernel
        self.blur_sigma = blur_sigma

    def __call__(self, img):
        img = F.adjust_brightness(img, self.brightness)
        img = F.adjust_contrast(img, self.contrast)
        img = F.gaussian_blur(img, kernel_size=self.blur_kernel, sigma=self.blur_sigma)
        return img

    def __repr__(self):
        return (
            f"DeterministicShift(brightness={self.brightness}, "
            f"contrast={self.contrast}, blur_sigma={self.blur_sigma})"
        )


def get_train_transform():
    """Training augmentation. Random by design."""
    return transforms.Compose(
        [
            transforms.Resize(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            *_normalize_stack(),
        ]
    )


def get_eval_transform():
    """Clean evaluation preprocessing. Used for train-time validation and the ID split."""
    return transforms.Compose(
        [
            transforms.Resize(IMG_SIZE),
            *_normalize_stack(),
        ]
    )


def get_ood_transform(brightness=1.4, contrast=1.4, blur_sigma=2.0):
    """Evaluation preprocessing PLUS the simulated acquisition shift."""
    return transforms.Compose(
        [
            transforms.Resize(IMG_SIZE),
            DeterministicShift(
                brightness=brightness, contrast=contrast, blur_sigma=blur_sigma
            ),
            *_normalize_stack(),
        ]
    )


def get_transform_for_split(split, **shift_kwargs):
    """
    Map a split name to its transform.

    Every script should route through this so the ID/OOD distinction is decided
    in one place rather than re-implemented per script.
    """
    if split == "id":
        return get_eval_transform()
    if split == "ood_shifted":
        return get_ood_transform(**shift_kwargs)
    raise ValueError(f"Unknown split: {split!r}. Expected 'id' or 'ood_shifted'.")
