# SPDX-License-Identifier: GPL-3.0-or-later
"""Train a COLMAP dataset with SERV v7 (30k steps: 16k regular + 14k POPSpa).

    python serv/run.py --exe build/LichtFeld-Studio.exe --data <dataset> --out <new folder>
"""
import argparse, json, os, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--exe", required=True)
ap.add_argument("--data", required=True, help="COLMAP dataset folder")
ap.add_argument("--out", required=True, help="output folder; must not exist")
ap.add_argument("--method", choices=["serv", "mrnf"], default="serv", help="mrnf = the MRNF + POPSpa control (20k + 10k steps)")
ap.add_argument("--cap", type=int, default=600_000, help="splat cap during training")
ap.add_argument("--target", type=int, default=180_000, help="splat count after POPSpa")
ap.add_argument("--downscale", type=int, default=4)
ap.add_argument("--mask-mode", default="none", help="none, ignore, ...")
args = ap.parse_args()

out = pathlib.Path(args.out).resolve()
if out.exists():
    sys.exit(f"{out} already exists")
out.mkdir(parents=True)
preset = json.loads((HERE / "serv_v7.json").read_text())
regular, sparsify, refine = preset["regular_iters"], preset["sparsify"], preset["refine"]
if args.method == "mrnf":
    regular, sparsify, refine = 20_000, 5_000, 5_000

cfg = json.loads((HERE / "base_config.json").read_text())
opt = cfg["optimization"]
opt.update(
    gut=False, mip_filter=False, strategy=args.method,
    iterations=regular, max_cap=args.cap, grow_until_iter=regular // 2, stop_refine=round(0.8 * regular),
    refine_every=80, sh_degree_interval=1, opacity_lr=0.012,
    morton_reorder_interval=1000, save_steps=[regular], eval_steps=[regular, regular + sparsify + refine],
    enable_sparsity=True, popspa_thin_scale_weight=0.0, popspa_sparsify_steps=sparsify,
    popspa_refine_steps=refine, popspa_target_count=args.target,
)
if args.method == "serv":
    opt.update(popspa_opacities_lr=preset["pop_op_lr"], popspa_means_lr=preset["pop_means_lr"],
               popspa_scales_lr=preset["pop_scales_lr"], popspa_sh0_lr=preset["pop_sh0_lr"],
               popspa_shn_lr=preset["pop_shn_lr"])
cfg["dataset"].update(data_path=args.data, output_folder=str(out))
(out / "config.json").write_text(json.dumps(cfg, indent=1))

env = {k: v for k, v in os.environ.items() if not k.startswith(("SERV_", "LFS_MRNF", "LFS_MRMC"))}
if args.method == "serv":
    env.update(preset["env"])
cmd = [args.exe, "--headless", "-d", args.data, "-o", str(out), "--config", str(out / "config.json"),
       "--strategy", args.method, "-r", str(args.downscale), "-i", str(regular), "--max-cap", str(args.cap),
       "--bg-mode", "random", "--max-screen-share", "0.3",
       "--mask-mode", args.mask_mode, "--exposure-correction", "--no-ppisp-exif-exposure", "--sh-degree", "1",
       "--morton-reorder-interval", "1000", "--enable-sparsity",
       "--popspa-target-count", str(args.target), "--eval-steps", str(regular), "--no-save-eval-images",
       "--export", "ply", "--output-name", out.name, "--log-file", str(out / "train.log")]
sys.exit(subprocess.run(cmd, env=env).returncode)
