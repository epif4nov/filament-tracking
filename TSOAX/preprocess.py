from pathlib import Path

import numpy as np
import tifffile

from skimage.filters import frangi
from tqdm import tqdm

import sys
source,output=map(Path,sys.argv[1:])
if output.exists(): raise FileExistsError(output)
output.parent.mkdir(parents=True, exist_ok=True)

data = tifffile.imread(source)

print("Shape:", data.shape)
print("Data type:", data.dtype)

processed = []

for frame in tqdm(data, desc="Frangi"):

    image = frame.astype(np.float32)

    low, high = np.percentile(image, [1, 99.8])

    image = np.clip(
        (image - low) / max(high - low, 1e-8),
        0, 1
    )

    result = frangi(
        image,
        sigmas=[1, 2, 3],
        black_ridges=False
    )

    processed.append(result)

processed = np.array(processed)

maximum = processed.max()

if maximum > 0:
    processed = processed / maximum

processed = (processed * 65535).astype(np.uint16)

tifffile.imwrite(
    output,
    processed,
    photometric="minisblack"
)

print("Saved:", output)