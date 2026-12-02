#!/usr/bin/env python3
"""Prepare scene-level MA-NAFNet v1 training data from existing IVP outputs.

Input : metadata-policy fused packed RAW [H,W,4], canonical order
        [R,G_on_R_row,G_on_B_row,B].
Target: exposure-normalized, spatially registered packed RAW [H,W,4].
Target conversion: reconstruct Bayer mosaic from manifest CFA and bilinear
                   demosaic with OpenCV into linear camera-native RGB [2H,2W,3].
Mask : conservative 3x3 erosion in packed coordinates, then 2x repeat.
Metadata: selected-reference frame row from metadata_vector_candidates.csv.
         Imputation and z-score statistics are fitted on TRAIN scenes only.

This script does not access test scenes, does not alter source NPZ files, does
not apply a color matrix/WB/tone curve/gamma, and does not perform SR.
"""
from __future__ import annotations
import argparse, ast, csv, json, math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

CHANNELS = ["R", "G_on_R_row", "G_on_B_row", "B"]
DEFAULT_MANIFEST = Path("outputs/metadata_adaptive_pipeline_v1/evaluation/scene_split_manifest_v1.csv")
DEFAULT_FUSION_ROOT = Path("outputs/metadata_adaptive_pipeline_v1/fusion_confidence_weighted_v1")
DEFAULT_TARGET_ROOT = Path("outputs/metadata_adaptive_pipeline_v1/supervision_targets_radiometric_v1")
DEFAULT_FEATURES = Path("outputs/metadata_adaptive_pipeline_v1/metadata/run_002/metadata_vector_candidates.csv")
DEFAULT_CANONICAL = Path("outputs/metadata_adaptive_pipeline_v1/metadata/canonical_v1/canonical_frame_metadata_v1.csv")
DEFAULT_OUTPUT = Path("outputs/metadata_adaptive_pipeline_v1/training_data_v1")


def resolve(root: Path, p: Path) -> Path:
    return p if p.is_absolute() else root / p


def as_bool(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)): return bool(x)
    return str(x).strip().lower() in {"1", "true", "yes", "y"}


def parse_cfa(value: Any) -> list[list[int]]:
    if isinstance(value, str):
        try: arr = ast.literal_eval(value)
        except Exception: arr = json.loads(value)
    else: arr = value
    a = np.asarray(arr, dtype=np.int64)
    if a.shape != (2, 2): raise ValueError(f"Expected 2x2 CFA pattern, got {a}")
    if not set(a.reshape(-1).tolist()).issubset({0,1,2,3}):
        raise ValueError(f"Unexpected CFA codes: {a.tolist()}")
    if 0 not in a or 2 not in a: raise ValueError(f"CFA must contain R(code 0) and B(code 2): {a.tolist()}")
    return a.tolist()


def packed_to_mosaic(packed: np.ndarray, cfa: list[list[int]]) -> tuple[np.ndarray, str]:
    """Rebuild full-resolution Bayer mosaic from semantic packed planes."""
    h,w,_ = packed.shape
    mosaic = np.empty((2*h,2*w), dtype=np.float32)
    for r in range(2):
        row = cfa[r]
        has_red = 0 in row
        has_blue = 2 in row
        if not (has_red ^ has_blue):
            raise ValueError(f"Invalid Bayer row layout: {cfa}")
        for col, code in enumerate(row):
            if code == 0: plane = 0                 # R
            elif code == 2: plane = 3               # B
            elif code in (1,3): plane = 1 if has_red else 2
            else: raise ValueError(f"Unknown CFA code {code}")
            mosaic[r::2, col::2] = packed[..., plane]
    # OpenCV's Bayer*2BGR conversion aliases produce RGB channel order for
    # these Bayer pattern codes (verified with synthetic constant-color mosaics).
    names = {0:"R", 2:"B"}
    a,b = cfa[0]
    key = names.get(a, "G") + names.get(b, "G")
    if key not in {"BG","GB","RG","GR"}:
        raise ValueError(f"Unsupported Bayer pattern key {key} from {cfa}")
    return mosaic, key


def demosaic_linear_rgb(packed: np.ndarray, cfa: list[list[int]]) -> np.ndarray:
    mosaic, key = packed_to_mosaic(packed, cfa)
    if not np.isfinite(mosaic).all(): raise ValueError("Target mosaic contains non-finite values")
    lo = float(mosaic.min()); hi = float(mosaic.max())
    if not np.isfinite(lo+hi) or hi <= lo: raise ValueError(f"Degenerate target range [{lo}, {hi}]")
    # OpenCV Bayer demosaicing accepts uint8/uint16. Affine scaling is undone
    # exactly after interpolation; no clipping to [0,1] is performed.
    scale = 65535.0 / (hi - lo)
    encoded = np.rint(np.clip((mosaic - lo) * scale, 0, 65535)).astype(np.uint16)
    code = getattr(cv2, f"COLOR_Bayer{key}2BGR")
    rgb = cv2.cvtColor(encoded, code).astype(np.float32) / scale + lo
    if rgb.shape != (packed.shape[0]*2, packed.shape[1]*2, 3):
        raise RuntimeError(f"Unexpected demosaic shape {rgb.shape}")
    return np.ascontiguousarray(rgb, dtype=np.float32)


def conservative_fullres_mask(mask: np.ndarray) -> np.ndarray:
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    # Bayer interpolation uses neighboring packed cells. Erode one packed
    # pixel so interpolated target pixels do not depend on invalid neighbors.
    eroded = cv2.erode(m, np.ones((3,3), np.uint8), iterations=1,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return np.repeat(np.repeat(eroded, 2, axis=0), 2, axis=1).astype(np.uint8)


def load_pair(scene: str, fusion_root: Path, target_root: Path):
    fp = fusion_root / "metadata" / scene / "fused_raw_v1.npz"
    tp = target_root / "metadata" / scene / "target_raw_aligned_v1.npz"
    if not fp.is_file(): raise FileNotFoundError(fp)
    if not tp.is_file(): raise FileNotFoundError(tp)
    with np.load(fp, allow_pickle=False) as z:
        fused = z["fused_raw"].astype(np.float32)
        selected = int(np.asarray(z["selected_reference_index"]).reshape(-1)[0])
        official = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])
    with np.load(tp, allow_pickle=False) as z:
        target = z["target_raw"].astype(np.float32)
        mask = z["valid_mask"].astype(np.uint8)
        t_selected = int(np.asarray(z["metadata_reference_index"]).reshape(-1)[0])
        t_official = int(np.asarray(z["official_reference_index"]).reshape(-1)[0])
        order = [str(v) for v in np.asarray(z["channel_order"]).tolist()]
    if order != CHANNELS: raise ValueError(f"{scene}: target channel order {order} != {CHANNELS}")
    if fused.ndim != 3 or fused.shape[-1] != 4: raise ValueError(f"{scene}: bad fused shape {fused.shape}")
    if target.shape != fused.shape: raise ValueError(f"{scene}: fused/target mismatch {fused.shape} vs {target.shape}")
    if mask.shape != fused.shape[:2]: raise ValueError(f"{scene}: bad mask shape {mask.shape}")
    if selected != t_selected or official != t_official:
        raise ValueError(f"{scene}: reference indices differ between fusion and target")
    finite = np.isfinite(fused).all(-1) & np.isfinite(target).all(-1)
    mask = ((mask > 0) & finite).astype(np.uint8)
    if mask.sum() == 0: raise ValueError(f"{scene}: no valid pixels")
    return fused, target, mask, selected, official, fp, tp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--fusion-root", type=Path, default=DEFAULT_FUSION_ROOT)
    p.add_argument("--target-root", type=Path, default=DEFAULT_TARGET_ROOT)
    p.add_argument("--metadata-features", type=Path, default=DEFAULT_FEATURES)
    p.add_argument("--canonical-metadata", type=Path, default=DEFAULT_CANONICAL)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--splits", nargs="+", choices=("train","validation"), default=("train","validation"))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    root = args.project_root.resolve()
    manifest_path = resolve(root,args.split_manifest); fusion_root=resolve(root,args.fusion_root)
    target_root=resolve(root,args.target_root); features_path=resolve(root,args.metadata_features)
    canonical_path=resolve(root,args.canonical_metadata); out_root=resolve(root,args.output_root)
    for f in [manifest_path,features_path,canonical_path]:
        if not f.is_file(): raise FileNotFoundError(f"Required file not found: {f}")
    manifest=pd.read_csv(manifest_path,dtype={"scene":str})
    required={"scene","split","paired_spatial_loss_ready","crop_mismatch_requires_geometry_review","cfa_pattern"}
    if not required.issubset(manifest.columns): raise ValueError(f"Manifest missing {sorted(required-set(manifest.columns))}")
    eligible=manifest[manifest.split.astype(str).str.lower().isin(args.splits)
        & manifest.paired_spatial_loss_ready.map(as_bool)
        & ~manifest.crop_mismatch_requires_geometry_review.map(as_bool)].copy()
    if eligible.scene.duplicated().any(): raise ValueError("Duplicate scene IDs in manifest")
    if (eligible.split.astype(str).str.lower()=="test").any(): raise RuntimeError("Test leakage guard triggered")
    expected={"train":104,"validation":23}
    counts=eligible.split.astype(str).str.lower().value_counts().to_dict()
    # Do not hard-fail on a deliberately selected subset, but warn in report.

    allowed_scenes=set(eligible.scene.astype(str))
    # Only selected train/validation scene rows are retained for feature lookup.
    feat=pd.read_csv(features_path,dtype={"scene_id":str})
    feat=feat[feat.scene_id.astype(str).isin(allowed_scenes)].copy()
    canonical=pd.read_csv(canonical_path,dtype={"scene_id":str})
    canonical=canonical[canonical.scene_id.astype(str).isin(allowed_scenes)].copy()
    feature_order=[c for c in feat.columns if c not in {"scene_id","frame_index","frame_id"} and not c.startswith("missing__")]
    # Candidate numeric features are explicitly identified by schema-like naming;
    # drop any accidental nonnumeric columns and preserve source order.
    feature_order=[c for c in feature_order if pd.api.types.is_numeric_dtype(feat[c])]
    if not feature_order: raise ValueError("No numeric metadata candidate features found")
    missing_cols=[f"missing__{c}" for c in feature_order if f"missing__{c}" in feat.columns]
    # Fit preprocessing only on the selected-reference rows from TRAIN scenes.
    selected_rows=[]; scene_info=[]
    feat_index=feat.set_index(["scene_id","frame_index"], drop=False)
    canon_index=canonical.set_index(["scene_id","frame_index"], drop=False)
    for row in eligible.itertuples(index=False):
        scene=str(row.scene); split=str(row.split).lower()
        fusion, target, mask, selected, official, fp, tp = load_pair(scene,fusion_root,target_root)
        key=(scene,selected)
        if key not in feat_index.index: raise KeyError(f"No metadata candidate row for {scene} frame {selected}")
        fr=feat_index.loc[key]
        if isinstance(fr,pd.DataFrame): raise ValueError(f"Duplicate metadata candidate rows for {key}")
        if key not in canon_index.index: raise KeyError(f"No canonical metadata row for {key}")
        cr=canon_index.loc[key]
        # Preserve the source missingness indicators in selected_df as well as
        # the numeric feature values. The previous version detected these
        # columns in `feat` but accidentally dropped them while constructing
        # selected_rows, causing KeyError during train-only preprocessing.
        selected_rows.append({
            "scene": scene,
            "split": split,
            "frame_index": selected,
            **{c: fr.get(c, np.nan) for c in feature_order},
            **{c: fr.get(c, np.nan) for c in missing_cols},
            "camera_model": str(cr.get("camera_model", "unknown")),
            "cfa_pattern": str(row.cfa_pattern),
        })
        scene_info.append((scene,split,selected,official,row.cfa_pattern))
    selected_df=pd.DataFrame(selected_rows)
    train_df=selected_df[selected_df.split=="train"]
    if train_df.empty: raise ValueError("No training scenes available to fit metadata normalization")
    medians={}; means={}; stds={}; active_missing=[]
    for c in feature_order:
        vals=pd.to_numeric(train_df[c],errors="coerce")
        med=float(vals.median()) if vals.notna().any() else 0.0
        medians[c]=med
        filled=vals.fillna(med).to_numpy(dtype=np.float64)
        means[c]=float(filled.mean()); s=float(filled.std()); stds[c]=s if s>1e-8 else 1.0
        mc=f"missing__{c}"
        if mc in missing_cols:
            mv=pd.to_numeric(train_df[mc],errors="coerce").fillna(1).to_numpy()
            if np.unique(mv).size>1: active_missing.append(mc)
    numeric_order=feature_order+active_missing
    camera_values=sorted({str(x) for x in train_df.camera_model if str(x) not in {"nan","","unknown"}})
    camera_vocab={name:i+1 for i,name in enumerate(camera_values)}
    cfa_values=sorted({str(x) for x in train_df.cfa_pattern})
    cfa_vocab={name:i+1 for i,name in enumerate(cfa_values)}
    prep={"version":"1.0.0","status":"prepared_train_only_statistics",
          "fit_scope":"selected-reference metadata rows from train scenes only",
          "train_scene_count":int(len(train_df)),"validation_scene_count":int((selected_df.split=="validation").sum()),
          "feature_order_raw":feature_order,"active_missingness_features":active_missing,
          "numeric_feature_order":numeric_order,"medians_train_only":medians,"means_train_only":means,
          "stds_train_only":stds,"camera_vocab_train_only":camera_vocab,"cfa_vocab_train_only":cfa_vocab,
          "unknown_category_id":0,"notes":["No test rows were loaded.","Missingness features are included only when variable in train selected-reference rows.",
          "Camera and CFA vocabularies are fitted on train scenes; unseen categories map to ID 0.",
          "Candidate feature schema remains a research candidate and is not a claim of optimal metadata representation."]}
    out_root.mkdir(parents=True,exist_ok=True)
    (out_root/"metadata_preprocessing_train_only_v1.json").write_text(json.dumps(prep,indent=2),encoding="utf-8")
    records=[]; failures=[]
    for scene,split,selected,official,cfa_value in scene_info:
        try:
            fused,target,mask,sel2,off2,fp,tp=load_pair(scene,fusion_root,target_root)
            cfa=parse_cfa(cfa_value)
            rgb=demosaic_linear_rgb(target,cfa)
            full_mask=conservative_fullres_mask(mask)
            fr=feat_index.loc[(scene,selected)]
            cr=canon_index.loc[(scene,selected)]
            numeric=[]
            for c in feature_order:
                v=pd.to_numeric(pd.Series([fr.get(c,np.nan)]),errors="coerce").iloc[0]
                if not np.isfinite(v): v=medians[c]
                numeric.append((float(v)-means[c])/stds[c])
            for mc in active_missing:
                raw=fr.get(mc,np.nan)
                try: mv=float(raw)
                except Exception: mv=1.0
                if not np.isfinite(mv): mv=1.0
                numeric.append(mv)
            camera=str(cr.get("camera_model","unknown")); camera_id=camera_vocab.get(camera,0)
            cfa_id=cfa_vocab.get(str(cfa_value),0)
            dest=out_root/split/f"{scene}.npz"; dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists() and not args.overwrite:
                records.append({"scene":scene,"split":split,"status":"SKIPPED_EXISTS","path":str(dest)})
                continue
            np.savez_compressed(dest,
                fused_raw=np.ascontiguousarray(fused.astype(np.float16)),
                target_rgb=np.ascontiguousarray(rgb.astype(np.float16)),
                valid_mask=full_mask,
                metadata_numeric=np.asarray(numeric,dtype=np.float32),
                camera_id=np.int64(camera_id),cfa_id=np.int64(cfa_id),
                selected_reference_index=np.int32(selected),official_reference_index=np.int32(official),
                channel_order=np.asarray(CHANNELS),scene_id=np.asarray(scene),
                target_representation=np.asarray("bilinear_demosaiced_linear_camera_rgb"))
            records.append({"scene":scene,"split":split,"status":"SUCCESS","height_packed":fused.shape[0],
                "width_packed":fused.shape[1],"valid_fraction_fullres":float(full_mask.mean()),
                "input_min":float(np.nanmin(fused)),"input_max":float(np.nanmax(fused)),
                "target_rgb_min":float(np.nanmin(rgb)),"target_rgb_max":float(np.nanmax(rgb)),
                "metadata_dim":len(numeric),"camera_id":camera_id,"cfa_id":cfa_id,"path":str(dest)})
        except Exception as e:
            failures.append({"scene":scene,"split":split,"error":repr(e)})
            records.append({"scene":scene,"split":split,"status":"FAILED","error":repr(e)})
    pd.DataFrame(records).to_csv(out_root/"training_data_scene_summary_v1.csv",index=False)
    summary={"version":"1.0.0","expected_scene_counts":expected,"selected_scene_counts":counts,
        "scenes_processed":len(records),"success":sum(r.get("status")=="SUCCESS" for r in records),
        "skipped_existing":sum(r.get("status")=="SKIPPED_EXISTS" for r in records),"failed":len(failures),
        "test_scene_image_npz_files_accessed":0,"metadata_numeric_dim":len(numeric_order),"raw_feature_count":len(feature_order),
        "active_missingness_feature_count":len(active_missing),"target_conversion":"OpenCV bilinear Bayer demosaic to linear camera-native RGB; no WB/color matrix/tone/gamma/SR",
        "mask_policy":"3x3 erosion in packed coordinates then 2x repeat to RGB resolution",
        "output_root":str(out_root),"failures":failures}
    (out_root/"training_data_preparation_summary_v1.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    if failures: raise SystemExit(2)

if __name__=="__main__": main()
