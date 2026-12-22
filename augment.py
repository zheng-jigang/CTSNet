"""Input pipeline shared by every model in this repository.

The pipeline has three stages and is identical for CTSNet and for all
re-implemented baselines, so that the network architecture is the only
variable between two runs:

1. single-channel 8-bit greyscale, bilinearly resized to 128 x 128
   (done by :class:`PalmprintDataset`, which reads images with OpenCV);
2. per-image normalisation to ``[-1, 1]``;
3. training-time augmentation: random horizontal flip, mild colour jitter,
   affine jitter (rotation +-7 deg, translation 3 %, scale 0.95-1.05) and
   random erasing.

Evaluation applies stages 1-2 only.
"""

from torchvision import transforms as T

# Recipe identifiers accepted by ``build_train_transform``.
AUG_PAPER = "paper"   # the recipe used for every number reported in the paper
AUG_BASIC = "basic"   # flip + colour jitter only (internal diagnostics)
AUG_NONE = "none"     # no augmentation at all (internal diagnostics)
AUG_CHOICES = (AUG_PAPER, AUG_BASIC, AUG_NONE)


def build_train_transform(img_size=(128, 128), aug=AUG_PAPER):
    """Return the training transform.

    Args:
        img_size: spatial size of the network input.
        aug: one of ``AUG_CHOICES``; defaults to the recipe of the paper.
    """
    aug = (aug or AUG_PAPER).lower()
    if aug not in AUG_CHOICES:
        raise ValueError(f"unknown augmentation recipe: {aug}")

    ops = [T.Resize(tuple(img_size))]
    if aug != AUG_NONE:
        ops += [
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    if aug == AUG_PAPER:
        ops.append(T.RandomAffine(
            degrees=7, translate=(0.03, 0.03), scale=(0.95, 1.05),
            shear=0, fill=0))
    ops += [T.ToTensor(), T.Normalize([0.5], [0.5])]
    if aug == AUG_PAPER:
        ops.append(T.RandomErasing(
            p=0.25, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0))

    return T.Compose(ops)


def build_eval_transform(img_size=(128, 128)):
    """Return the deterministic transform used for validation and testing."""
    return T.Compose([
        T.Resize(tuple(img_size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])