"""Resume the trusted fusion3 / seed 2026 fork and test a lower CE background weight."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time


LEARNING_RATE = 1.5e-4
SEED = 2026
MODE = "fusion3"


def loss_with_weights(logits, target, weights, F):
    probabilities = logits.softmax(1)
    onehot = F.one_hot(target, 9).permute(0, 3, 1, 2).float()
    intersection = (probabilities * onehot).sum((0, 2, 3))
    denominator = (probabilities + onehot).sum((0, 2, 3))
    foreground_dice = ((2 * intersection + 1e-5) / (denominator + 1e-5))[1:].mean()
    return .4 * F.cross_entropy(logits, target, weight=weights) + .6 * (1 - foreground_dice)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, required=True, help="Code from the completed run's bundle")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Trusted fusion3_seed_2026 run directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    status = args.out / "STATUS.txt"
    with status.open("x", encoding="utf-8") as stream:
        stream.write("VALIDATING INPUTS\n")
    try:
        run(args, status)
    except Exception as error:
        status.write_text(f"FAILED: {error}\n", encoding="utf-8")
        raise


def run(args, status):
    os.environ["LKA_COLAB_DATA"] = str(args.data.resolve())
    sys.path.insert(0, str(args.code.resolve()))
    from export_windows import digest
    import followup as f
    import run_stage2 as s
    from train_colab import write_atomic, write_json
    from torch.utils.data import DataLoader, Subset

    torch, np = s.torch, s.np
    torch.cuda.set_device(0)
    protocol_path = args.code / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads((args.data / "bundle_manifest.json").read_text())
    reference_config = json.loads((args.reference / "run_config.json").read_text())[0]
    if (reference_config["mode"], reference_config["seed"]) != (MODE, SEED):
        raise ValueError("Expected a fusion3 / seed 2026 reference run")
    if digest(protocol_path) != manifest["protocol_sha256"] or any(
        reference_config[key] != manifest[key] for key in ("protocol_sha256", "shared_init_sha256")
    ):
        raise ValueError("The code, dataset and reference run use different training protocols")
    if digest(args.code / "train_colab.py") != reference_config["trainer_sha256"]:
        raise ValueError("Expected the trainer bundle used by the reference run")

    patients = protocol["holdout"]
    names = (s.LISTS / "train.txt").read_text().splitlines()
    indices = {name: i for i, name in enumerate(names)}
    centers = [indices[name] for name in protocol["centers"]]
    if len(set(centers)) != 448 or len(set(patients)) != 4:
        raise ValueError("Expected the same 448 training centers and four validation patients")

    def volumes():
        for case in patients:
            cache = args.data / "dev_resized"
            yield (case, np.load(cache / f"{case}_images.npy", mmap_mode="r"),
                   np.load(cache / f"{case}_labels.npy", mmap_mode="r"))

    f.val_volumes = volumes
    f.SEED = s.SEED = SEED
    s.seed()
    model = f.load_model(MODE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    training = s.train_data(MODE, s.iaa.Affine(
        rotate=(-10, 10), translate_percent={"x": (-.04, .04), "y": (-.04, .04)}))
    shuffle = torch.Generator().manual_seed(SEED)
    loader = DataLoader(Subset(training, centers), batch_size=1,
                        shuffle=True, num_workers=0, generator=shuffle)
    weights = torch.tensor([0.5] + [1.0] * 8, device="cuda")
    fork = args.reference / "shared_resume.pth"
    write_json(args.out / "run_config.json", dict(
        mode=MODE, seed=SEED, learning_rate=LEARNING_RATE, ce_weights=weights.tolist(),
        ce_coefficient=0.4, dice_coefficient=0.6, protocol_sha256=manifest["protocol_sha256"],
        shared_checkpoint=str(fork.resolve()), shared_checkpoint_sha256=digest(fork),
        trainer_sha256=digest(Path(__file__)), gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
    ))

    def evaluate(arm, epoch, loss=None):
        rows, predictions = f.eval_dev(model, MODE)
        for row, (case, _, truth) in zip(rows, volumes()):
            assert row["case"] == case
            prediction = predictions[case]
            table = s.counts(truth, prediction)
            row["organ_as_background"] = float(table[1:, 0].sum() / table[1:, :].sum())
            row["background_as_organ"] = float(table[0, 1:].sum() / table[0, :].sum())
            kidney, predicted_kidney = truth == 4, prediction == 4
            row["right_kidney_recall"] = float(table[4, 4] / table[4, :].sum())
            row["right_kidney_fp_voxels"] = int(table[:, 4].sum() - table[4, 4])
            row["right_kidney_hd95_vox"] = f.hd95(kidney, predicted_kidney)
            row["macro_hd95_vox"] = float(np.mean([
                row["right_kidney_hd95_vox"] if index == 4 else f.hd95(truth == index, prediction == index)
                for index in range(1, 9) if row[s.NAMES[index]] is not None
            ]))
            for index, organ in enumerate(s.NAMES[1:], 1):
                predicted = table[:, index].sum()
                row[f"{organ}_precision"] = float(table[index, index] / predicted) if predicted else None

        def write_csv(path):
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        write_atomic(args.out / f"{arm}_epoch_{epoch}_dev.csv", write_csv)
        keys = ("macro_dice", "macro_hd95_vox", "organ_as_background", "background_as_organ",
                "right_kidney", "right_kidney_recall", "right_kidney_fp_voxels", "right_kidney_hd95_vox")
        result = dict(epoch=epoch, train_loss=loss,
                      **{key: float(np.mean([row[key] for row in rows])) for key in keys})
        print(f"{arm}: {result}", flush=True)
        return result

    status.write_text("REPLAYING REFERENCE EPOCH 8\n", encoding="utf-8")
    # These snapshots are from the completed local run and include serialized RNG and imgaug state.
    state = torch.load(args.reference / "half_resume.pth", map_location="cpu", weights_only=False)
    if state["epoch"] != 8:
        raise ValueError("Expected the completed half-rate checkpoint at epoch 8")
    model.load_state_dict(state["model"])
    expected = state["history"][-1]["macro_dice"]
    del state
    reference = evaluate("reference", 8)
    if abs(reference["macro_dice"] - expected) > 1e-6:
        raise ValueError(f"Reference Dice does not reproduce: {reference['macro_dice']} vs {expected}")

    state = torch.load(fork, map_location="cpu", weights_only=False)
    if state["epoch"] != 6:
        raise ValueError("Expected the shared epoch 6 checkpoint")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = LEARNING_RATE
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    shuffle.set_state(state["shuffle_rng"])
    s.random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    s.ia.random.get_global_rng().state = state["imgaug_rng"]
    training.img_aug = state["augmentation"]
    del state

    comparison = {"reference": [reference], "background_weight_0_5": []}
    write_json(args.out / "comparison.json", comparison)
    for epoch in (7, 8):
        status.write_text(f"TRAINING EPOCH {epoch}\n", encoding="utf-8")
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        started = time.monotonic()
        losses = []
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["image"].float().cuda())
            labels = batch["label"][:, 0].long().cuda()
            loss = loss_with_weights(logits, labels, weights, s.F)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % 128 == 0:
                print(f"epoch {epoch}, step {step}/{len(loader)}, loss {np.mean(losses):.5f}, "
                      f"elapsed {time.monotonic() - started:.1f}s", flush=True)

        result = evaluate("background_weight_0_5", epoch, float(np.mean(losses)))
        write_atomic(args.out / f"background_weight_0_5_epoch_{epoch}.pth",
                     lambda path: torch.save(model.state_dict(), path))
        comparison["background_weight_0_5"].append(result)
        write_json(args.out / "comparison.json", comparison)
    status.write_text("COMPLETE\n", encoding="utf-8")


if __name__ == "__main__":
    main()
