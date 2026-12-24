set -eu
ref=outputs/p3/reference
"$VILLA_BIN/python" -u scripts/p3_reference.py --model_path "$PWD/models" --model_type nnunet --input_dir "$PWD/$ref/input.zarr" --output_dir "$PWD/$ref/parts" --device cpu --num_workers 0 --disable_tta --batch_size 1 > "$ref/process.log" 2>&1
"$VILLA_BIN/vesuvius.blend_and_finalize" "$ref/parts" "$ref/final.zarr" --num_workers 1 --mode binary > "$ref/blend.log" 2>&1
