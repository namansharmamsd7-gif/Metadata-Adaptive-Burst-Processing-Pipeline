#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_ma_nafnet_training_data_v1 import demosaic_linear_rgb, packed_to_mosaic, conservative_fullres_mask

PATTERNS = [
    [[2,3],[1,0]],  # BGGR
    [[0,1],[3,2]],  # RGGB
    [[1,2],[0,3]],  # GBRG
    [[3,0],[2,1]],  # GRBG
]

def main():
    for cfa in PATTERNS:
        x=np.zeros((32,40,4),np.float32)
        x[...,0]=0.10; x[...,1]=0.20; x[...,2]=0.20; x[...,3]=0.30
        rgb=demosaic_linear_rgb(x,cfa)
        assert rgb.shape==(64,80,3), (cfa,rgb.shape)
        interior=rgb[8:-8,8:-8].mean((0,1))
        assert np.allclose(interior,[0.10,0.20,0.30],atol=2e-4), (cfa,interior)
    m=np.ones((16,20),np.uint8);m[7,8]=0
    full=conservative_fullres_mask(m)
    assert full.shape==(32,40)
    assert full.dtype==np.uint8
    assert full.mean()<1.0
    print('PASS: four CFA patterns reconstruct RGB channel order')
    print('PASS: output shape is 2x full resolution')
    print('PASS: conservative full-resolution validity mask')

if __name__=='__main__': main()
