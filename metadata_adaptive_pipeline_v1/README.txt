METADATA-ADAPTIVE HDR+ PIPELINE - MILESTONE 1
RAW metadata extraction and candidate metadata vectors

1. Copy the folder `metadata_adaptive_pipeline_v1` into:
   C:\Users\Naman\Desktop\IVP PROJECT\IVP\

2. Open PowerShell and run:

$python = "C:\Users\Naman\Desktop\IVP PROJECT\IVP\.venv\Scripts\python.exe"
$script = "C:\Users\Naman\Desktop\IVP PROJECT\IVP\metadata_adaptive_pipeline_v1\scripts\extract_metadata_v1.py"
$dataset = "C:\Users\Naman\Documents\hdrplus_curated_subset"
$output = "C:\Users\Naman\Desktop\IVP PROJECT\IVP\outputs\metadata_adaptive_pipeline_v1\metadata\run_001"

New-Item -ItemType Directory -Force -Path $output | Out-Null
& $python $script --dataset-root $dataset --output-dir $output

3. The script is read-only with respect to the source dataset and old pipeline.
   It refuses to overwrite report files in an output directory.

4. Expected outputs:
   - frame_metadata.jsonl
   - frame_metadata.csv
   - metadata_vector_candidates.jsonl
   - metadata_vector_candidates.csv
   - scene_metadata.json
   - metadata_feature_schema.json
   - validation_report.json
   - extraction_errors.csv
   - run_config.json

5. Important:
   - Candidate vectors are unstandardised and are not yet approved training inputs.
   - Missing features are preserved as null/blank plus a missingness indicator.
   - The Google reference index is stored only as a diagnostic field, not as a model feature.
   - The script checks the audited dataset counts (153 scenes, 1,355 RAW frames,
     1,355 lens-shading maps) and key metadata distributions.
   - Do not run the next pipeline stage until the validation report is reviewed.
