"""Repeat the November 19 Synapse comparison using its original Windows trainer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    if base == output:
        raise ValueError("Choose a new output directory for this repetition")
    output.mkdir(parents=True, exist_ok=True)
    status = output / "STATUS.txt"
    with status.open("x") as stream:
        stream.write("STARTING\n")
    try:
        run(base, output, args.seed, status)
    except BaseException:
        status.write_text("FAILED\n" + traceback.format_exc(), encoding="utf-8")
        raise


def run(base, output, seed, status):
    source_hashes = {
        "run_stage2.py": "43eea5151153052a474461685a112c0631677bf7f6fce4e44e4bb1a785bb03c9",
        "followup.py": "7c47e2b2d06769dc23d19e8e8478b92a38e6b02dd56ec37942805117a8e6cd10",
    }
    for name, expected in source_hashes.items():
        source = (base / name).read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            raise ValueError("Baseline trainer changed: " + name)

    sys.path.insert(0, str(base))
    import followup as f
    import run_stage2 as s

    manifest = base / "development_protocol.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != "0021046f00c03c6817bf3efd17164d7a9a13b8e2be0a667cbd9484d6963415b9":
        raise ValueError("Original development manifest changed")
    protocol = json.loads(manifest.read_text())
    weights = base / "maxvit_imagenet.pth"
    digest = f.file_hash(weights)
    if digest != "6ef0ae4fd97b397b8cc0659bf1249e10412896a02a2e03f8f8f480bc0344935a":
        raise ValueError("ImageNet weight checksum differs from baseline")

    lines, groups, cases = s.case_groups()
    if cases != protocol["holdout"] or sorted(set(groups) - set(cases)) != sorted(protocol["train_cases"]):
        raise ValueError("Patient split differs from baseline")
    if {n.rsplit("_slice", 1)[0] for n in protocol["centers"]} != set(protocol["train_cases"]):
        raise ValueError("Training slices do not match the patient split")
    indices = {name: i for i, name in enumerate(lines)}
    centers = [indices[name] for name in protocol["centers"]]
    if len(centers) != 448 or len(set(centers)) != len(centers):
        raise ValueError("Training slice list differs from baseline")

    cache = base / "dev_resized"
    def validation_volumes():
        for case in cases:
            yield (case, s.np.load(cache / (case + "_images.npy"), mmap_mode="r"),
                   s.np.load(cache / (case + "_labels.npy"), mmap_mode="r"))

    for case, images, labels in validation_volumes():
        if len(images) != len(labels) or images.shape[1:] != (224, 224):
            raise ValueError("Invalid validation cache for " + case)

    f.SEED = s.SEED = seed
    f.OUT = s.OUT = output
    f.val_volumes = validation_volumes
    s.report("development_protocol.json", dict(protocol, seed=seed, source_seed=protocol["seed"]))
    s.report("initialization.json", {"checkpoint_sha256": digest, "frozen_batchnorm": True,
                                     "trainer_sha256_lf": source_hashes, "training_seed": seed,
                                     "gpu": s.torch.cuda.get_device_name(), "torch": str(s.torch.__version__)})
    # The baseline trainer owns the optimizer, data loading, augmentation and best-model rule.
    # Retain the evaluated weights as well so the best and last epochs can be replayed.
    evaluate = f.eval_dev
    for mode in ("original", "fusion3"):
        epochs = iter((2, 4, 6, 8))
        def evaluate_and_save(model, input_mode):
            epoch = next(epochs)
            metrics, predictions = evaluate(model, input_mode)
            path = output / (input_mode + "_epoch_" + str(epoch) + ".pth")
            temporary = path.with_suffix(".tmp")
            s.torch.save({"model": model.state_dict(), "epoch": epoch, "seed": seed}, temporary)
            os.replace(temporary, path)
            return metrics, predictions

        f.eval_dev = evaluate_and_save
        status.write_text("RUNNING " + mode + "\n")
        s.log("START %s seed=%d patients=14/4 centers=%d epochs=8 GPU=%s" %
              (mode, seed, len(centers), s.torch.cuda.get_device_name()))
        f.train(mode, centers, pretrained=weights)
        f.final_hd(mode)

    status.write_text("COMPLETE\n")
    s.log("Paired training and best-model HD95 complete")


if __name__ == "__main__":
    main()
