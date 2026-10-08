"""One-level orthonormal Haar on even, aligned image grids."""

import torch


def haar_dwt(image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return LL, LH, HL, HH; letters describe row then column filters.

    L=[1,1]/sqrt(2), H=[1,-1]/sqrt(2). For a block [[a,b],[c,d]],
    LH=(a-b+c-d)/2 and HL=(a+b-c-d)/2. Padding belongs to paired
    image/mask geometry, so odd dimensions are rejected here.
    """
    if image.ndim != 4 or min(image.shape[-2:]) < 2:
        raise ValueError("Haar expects BCHW with spatial dimensions >= 2")
    if image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("Haar requires even working dimensions; pad image and mask together")
    if not image.is_floating_point():
        raise TypeError("Haar expects a floating-point image")
    a, b = image[..., 0::2, 0::2], image[..., 0::2, 1::2]
    c, d = image[..., 1::2, 0::2], image[..., 1::2, 1::2]
    return ((a + b + c + d) / 2, (a - b + c - d) / 2,
            (a + b - c - d) / 2, (a - b - c + d) / 2)


def haar_idwt(bands: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Inverse for numerical checks; segmentation does not use this operation."""
    if len(bands) != 4 or any(x.ndim != 4 or x.shape != bands[0].shape for x in bands):
        raise ValueError("Inverse Haar requires four equal BCHW tensors")
    ll, lh, hl, hh = bands
    output = ll.new_empty((*ll.shape[:2], ll.shape[-2] * 2, ll.shape[-1] * 2))
    output[..., 0::2, 0::2] = (ll + lh + hl + hh) / 2
    output[..., 0::2, 1::2] = (ll - lh + hl - hh) / 2
    output[..., 1::2, 0::2] = (ll + lh - hl - hh) / 2
    output[..., 1::2, 1::2] = (ll - lh - hl + hh) / 2
    return output
