"""CheXmask 1.0.0 join for PadChest-GR training images (SPECIFICATION.md 7.3 CheXmask tier, 7.5)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .geometry import rle_decode

COLS = ["ImageID", "Dice RCA (Mean)", "Left Lung", "Right Lung", "Heart", "Height", "Width"]


def extract_subset(csv_path: str | Path, image_ids: set[str], out_path: str | Path, log=None,
                   chunksize: int = 2000) -> pd.DataFrame:
    """Stream the 4.6 GB CSV once and keep only the requested ImageIDs (train images only)."""
    out_path = Path(out_path)
    if out_path.exists():
        return pd.read_parquet(out_path)
    keep = []
    n = 0
    for chunk in pd.read_csv(csv_path, usecols=COLS, dtype={"ImageID": str}, chunksize=chunksize):
        n += len(chunk)
        sel = chunk[chunk["ImageID"].isin(image_ids)]
        if len(sel):
            keep.append(sel)
        if log and n % 40000 < chunksize:
            log.info("CheXmask rows scanned: %d; kept so far: %d", n, sum(len(k) for k in keep))
    df = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=COLS)
    if df["ImageID"].duplicated().any():
        raise RuntimeError("duplicate CheXmask records for one ImageID")
    df = df.rename(columns={"Dice RCA (Mean)": "dice_rca_mean", "Left Lung": "rle_left", "Right Lung": "rle_right",
                            "Heart": "rle_heart", "Height": "height", "Width": "width"})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    if log:
        log.info("CheXmask scan complete: %d rows scanned, %d train records kept", n, len(df))
    return df


class MaskLookup:
    def __init__(self, df: pd.DataFrame):
        self.df = df.set_index("ImageID")

    def __call__(self, image_id: str) -> dict | None:
        if image_id not in self.df.index:
            return None
        r = self.df.loc[image_id]
        h, w = int(r["height"]), int(r["width"])
        return {"dice": float(r["dice_rca_mean"]), "height": h, "width": w,
                "left": rle_decode(r["rle_left"], h, w), "right": rle_decode(r["rle_right"], h, w),
                "heart": rle_decode(r["rle_heart"], h, w)}
